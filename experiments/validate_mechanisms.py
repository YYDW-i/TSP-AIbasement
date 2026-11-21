"""事后追加的机制机会验证，独立保存，不能当作预注册正式组。

python -m experiments.validate_mechanisms --eval-budget 20000 --repeats 10
默认写 results/validation；不读取或追加 results/full 的原始结果。
"""

import argparse
from bisect import bisect_right
from contextlib import contextmanager
import csv
from dataclasses import asdict
import gzip
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback

import numpy as np

from algorithms import population
from core.model import Instance, tour_length, valid_route


ROOT = Path(__file__).resolve().parents[1]
METHODS = [
    ("GA_E", {"elitism": 2}),
    ("GA_EL", {"elitism": 2, "local_search": True}),
    ("AS_L", {"local_search": True}),
    ("MMAS_L", {"variant": "MMAS", "local_search": True}),
]
RATIONALE = ("观察正式组后追加：test100在2000评价预算下，遗传局搜组合未完成初始化，"
             "蚁群局搜组合只有一轮信息素更新，不能据此识别精英或信息素的作用。"
             "本组提高共同评价预算，检查机制是否获得执行和后续使用机会；非预注册。")


def _utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _source_manifest():
    files = {}
    digest = hashlib.sha256()
    for folder in ["core", "algorithms", "improved", "experiments"]:
        for path in sorted((ROOT / folder).glob("*.py")):
            name = path.relative_to(ROOT).as_posix()
            files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            digest.update(name.encode("utf-8") + b"\0" + files[name].encode("ascii") + b"\0")
    return digest.hexdigest(), files


@contextmanager
def _observe_objectives():
    """仅在本验证进程记录已成功完整评价的计数位置，finally恢复原Budget。

    不改随机数、预算扣费或求解器逻辑。记录开销包含在elapsed和wall_seconds中。
    入口串行运行；不要在同一进程的其他线程并行调用群体求解器。
    """
    original = population.Budget
    positions = []

    class ObservedBudget(original):
        def evaluate(self, route):
            value = super().evaluate(route)
            positions.append(self.evaluations)
            return value

    population.Budget = ObservedBudget
    try:
        yield positions
    finally:
        population.Budget = original


def extract_diagnostics(record):
    """用真实完整评价事件和history边界计数；末个不满额世代单列。"""
    base = {key: record.get(key) for key in ["algorithm", "seed", "instance", "status",
                                            "length", "elapsed", "evaluations", "wall_seconds"]}
    if record["status"] != "ok":
        return base
    metadata, history, params = record["metadata"], record["history"], record["params"]
    positions = metadata["validation"]["objective_evaluation_positions"]
    cumulative = [bisect_right(positions, row["evaluations"]) for row in history]
    counts = [b - a for a, b in zip(cumulative, cumulative[1:])]
    ga = record["algorithm"].startswith("GA")
    initial = cumulative[0]
    population_size = params.get("population", metadata.get("population", 30)) if ga else None
    expected = population_size - params.get("elitism", metadata.get("elitism", 2)) if ga else params.get("ants", metadata.get("ants", 20))
    complete = sum(count == expected for count in counts)
    partial = sum(0 < count < expected for count in counts)
    updates = len(history) - 1 if not ga else 0
    used_updates = sum(bool(positions and positions[-1] > row["evaluations"])
                       for row in history[1:]) if not ga else 0
    base.update(initial_objective_evaluations=initial,
                initial_population_size=initial if ga else None,
                initial_population_complete=(initial == population_size) if ga else None,
                generations_recorded=len(history) - 1 if ga else 0,
                complete_generations=complete if ga else 0,
                partial_generations=partial if ga else 0,
                complete_colonies=complete if not ga else 0,
                partial_colonies=partial if not ga else 0,
                pheromone_updates=updates,
                updates_with_subsequent_sampling=used_updates,
                used_after_update=used_updates > 0,
                last_update_used_afterward=(bool(updates) and positions[-1] > history[-1]["evaluations"]),
                objective_evaluations=metadata["objective_evaluations"],
                local_search_evaluations=metadata["local_search_evaluations"],
                last_step=history[-1]["step"],
                diagnostics_overhead_included=True)
    if len(positions) != metadata["objective_evaluations"]:
        raise ValueError("完整评价事件与元数据不一致")
    if metadata["objective_evaluations"] + metadata["local_search_evaluations"] != record["evaluations"]:
        raise ValueError("完整目标与局部搜索计数之和不等于总预算消耗")
    return base


def _summarize(records):
    rows = []
    for algorithm, _ in METHODS:
        all_runs = [row for row in records if row["algorithm"] == algorithm]
        runs = [row for row in all_runs if row["status"] == "ok"]
        lengths = [row["length"] for row in runs]
        rows.append(dict(algorithm=algorithm, instance="test100", n_runs=len(runs),
                         n_failed=len(all_runs) - len(runs),
                         mean_length=statistics.mean(lengths) if lengths else None,
                         std_length=statistics.stdev(lengths) if len(lengths) > 1 else (0. if lengths else None),
                         best_length=min(lengths) if lengths else None,
                         worst_length=max(lengths) if lengths else None,
                         mean_seconds=statistics.mean(row["elapsed"] for row in runs) if runs else None,
                         mean_evaluations=statistics.mean(row["evaluations"] for row in runs) if runs else None,
                         post_hoc=True, preregistered=False))
    return rows


def run_validation(out=None, eval_budget=20000, repeats=10):
    """对固定test100按0..repeats-1配对，四种配置共同固定评价预算，无时间截止。

    out默认results/validation。已有交付文件时拒绝覆盖，原始明文逐次flush，
    最后另存gzip；失败行保留。补充组单独分析，不能替代原始正式组。
    """
    for key, value in [("eval_budget", eval_budget), ("repeats", repeats)]:
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key}必须为正整数")
    eval_budget, repeats = int(eval_budget), int(repeats)
    out = (ROOT / "results" / "validation" if out is None else Path(out)).resolve()
    artifacts = ["raw.jsonl", "raw.jsonl.gz", "summary.csv", "diagnostics.csv", "environment.json", "jobs.json"]
    if any((out / name).exists() for name in artifacts):
        raise FileExistsError(f"保留已有验证结果，请选择空输出目录：{out}")
    generated_path = ROOT / "data" / "generated.json"
    data = json.loads(generated_path.read_text(encoding="utf-8"))["test100"]
    instance = Instance("test100", data["coords"], data["distance_rule"], data.get("known_opt"),
                        source=f"data/generated.json test100; {data.get('seed', '')}")
    if instance.n != 100:
        raise ValueError("固定test100必须包含100个城市")
    instance_data = dict(name=instance.name, coords=instance.coords.tolist(), distance_rule=instance.distance_rule)
    instance_hash = hashlib.sha256(json.dumps(instance_data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    source_hash, source_files = _source_manifest()
    version = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    jobs = [dict(job_id=index, algorithm=algorithm, seed=seed, params=params.copy(),
                 max_evals=eval_budget, seconds=None, instance="test100", group="mechanism_validation")
            for index, (seed, algorithm, params) in enumerate(
                (seed, algorithm, params) for seed in range(repeats) for algorithm, params in METHODS)]
    environment = dict(start_utc=_utc(), python=sys.version, executable=sys.executable,
                       platform=platform.platform(), cpu_count=os.cpu_count(), numpy=np.__version__,
                       git_commit=version, source_hash=source_hash, source_files=source_files,
                       generated_file_sha256=hashlib.sha256(generated_path.read_bytes()).hexdigest(),
                       instance_hash=instance_hash, instance=instance_data,
                       config=dict(eval_budget=eval_budget, repeats=repeats, seeds=list(range(repeats)),
                                   methods=dict(METHODS), seconds=None),
                       post_hoc=True, preregistered=False, rationale=RATIONALE,
                       diagnostics_overhead_included=True,
                       diagnostics="Budget.evaluate成功后的计数位置+history边界；GA末代不满额单列；蚁群不足额末轮仍更新信息素。",
                       diagnostic_definitions={
                           "initial_population_size": "GA在history step=0前实际完整评价的初始个体数；ACO不适用，另报initial_objective_evaluations。",
                           "complete_generations": "新评价子代数等于population-elitism的GA代数；不足额单列partial_generations。",
                           "complete_colonies": "实际评价蚂蚁数等于ants的轮数；不足额但仍更新信息素的轮次单列partial_colonies。",
                           "used_after_update": "至少一次更新后又有成功评价的蚂蚁路径，即信息素至少被后续构路使用一次。",
                           "last_update_used_afterward": "最后记录的更新后是否仍有成功评价的蚂蚁路径；算法在更新后结束时为false。"},
                       timing="独立进程串行执行；诊断记录开销包含于求解器elapsed和外部wall_seconds；不并发正式计时组。",
                       budget_unit="完整目标或一个2-opt增量候选各计1；非FLOP等价",
                       inference="事后固定实例条件下的补充证据；种子不是独立问题样本，不反向声称预注册。")
    out.mkdir(parents=True, exist_ok=True)
    _write_json(out / "environment.json", environment)
    _write_json(out / "jobs.json", jobs)
    records, diagnostics = [], []
    started = time.perf_counter()
    with (out / "raw.jsonl").open("w", encoding="utf-8", buffering=1) as stream:
        for job in jobs:
            record = dict(job, n=100, distance_rule=instance.distance_rule,
                          source_hash=source_hash, instance_hash=instance_hash,
                          post_hoc=True, preregistered=False, start_utc=_utc())
            before = time.perf_counter()
            try:
                solver = population.ga if job["algorithm"].startswith("GA") else population.as_aco
                with _observe_objectives() as positions:
                    result = solver(instance, seed=job["seed"], max_evals=eval_budget, **job["params"])
                if not valid_route(result.route, 100):
                    raise ValueError("非法排列")
                if not np.isfinite(result.length):
                    raise ValueError("非有限目标值")
                if abs(tour_length(instance.dist, result.route) - result.length) > 1e-7:
                    raise ValueError("输出长度不符")
                if not 1 <= result.evaluations <= eval_budget:
                    raise ValueError("评价预算越界")
                result.metadata["validation"] = dict(objective_evaluation_positions=positions,
                                                     diagnostics_overhead_included=True)
                record.update(asdict(result), status="ok")
                extract_diagnostics(record)  # 先审计计数，失败也作为原始失败行保存。
            except Exception:
                record.update(status="failed", error=traceback.format_exc())
            record["wall_seconds"] = time.perf_counter() - before
            record["end_utc"] = _utc()
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            records.append(record)
            diagnostics.append(extract_diagnostics(record))
            print(f'{job["job_id"] + 1}/{len(jobs)} {job["algorithm"]} seed={job["seed"]} {record["status"]}', flush=True)
    with (out / "raw.jsonl").open("rb") as source, gzip.open(out / "raw.jsonl.gz", "wb", compresslevel=6) as target:
        shutil.copyfileobj(source, target)
    _write_csv(out / "diagnostics.csv", diagnostics)
    _write_csv(out / "summary.csv", _summarize(records))
    environment.update(end_utc=_utc(), total_wall_seconds=time.perf_counter() - started,
                       completed_jobs=len(records), failed_jobs=sum(row["status"] != "ok" for row in records))
    _write_json(out / "environment.json", environment)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="事后追加的test100机制机会验证，独立保存原始结果")
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "validation")
    parser.add_argument("--eval-budget", type=int, default=20000)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args(argv)
    run_validation(args.out, args.eval_budget, args.repeats)


if __name__ == "__main__":
    main()
