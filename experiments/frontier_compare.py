"""Independent TSP20 comparison, with certified MILP references.

Run explicitly with ``python -m experiments.frontier_compare --repo ...
--checkpoint ...``. Existing output directories are never reused. This module
does not train a model, tune on test instances, or run on import.
"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import traceback

import numpy as np
from scipy.stats import wilcoxon

from algorithms.baselines import nearest_neighbor, two_opt_route
from algorithms.milp_reference import milp_reference
from algorithms.population import as_aco, ga
from core.model import Budget, Instance, Result, tour_length, valid_route

ROOT = Path(__file__).resolve().parents[1]
MAX_EVALS = 1_000_000
CLASSIC_PARAMS = {
    "GA_E": dict(population=30, generations=1_000_000_000, crossover_rate=.9,
                 mutation_rate=.2, tournament=3, elitism=2, local_search=False),
    "AS": dict(ants=20, iterations=1_000_000_000, alpha=1., beta=2., rho=.5,
               q=1., tau0=1., variant="AS", local_search=False),
}
RUN_FIELDS = [
    "instance", "instance_id", "method", "seed", "steps", "postprocess",
    "length", "optimal_length", "gap_pct", "elapsed", "base_elapsed",
    "postprocess_seconds", "evaluations", "postprocess_evaluations",
    "valid", "closed", "termination", "complete_generations", "complete_colonies",
    "objective_evaluations", "local_search_evaluations", "inference_seconds", "decode_seconds", "input_seconds",
    "candidate_count",
]
INSTANCE_FIELDS = ["instance", "instance_id", "method", "n_seeds", "mean_length",
                   "std_length", "mean_gap_pct", "mean_elapsed", "mean_postprocess_seconds"]
SUMMARY_FIELDS = ["method", "n_instances", "runs", "seeds_per_instance", "mean_length",
                  "std_length", "mean_gap_pct", "std_gap_pct", "mean_elapsed",
                  "std_elapsed", "mean_postprocess_seconds", "mean_within_seed_std_length"]
PAIRED_FIELDS = ["lhs", "rhs", "n_instances", "mean_gap_difference_pct", "ci_low", "ci_high",
                 "standardized_effect", "effect_note", "p_wilcoxon", "p_holm",
                 "difference_direction", "inference_unit", "correction"]


def generate_instances(count=20):
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 20:
        raise ValueError("count must be an integer in [1, 20]")
    return [Instance(f"frontier20_{i:02d}", np.random.default_rng(
        20261141 if i == 0 else 20270000 + i).random((20, 2)),
        source=f"PCG64 seed={20261141 if i == 0 else 20270000 + i}; uniform[0,1)^2")
        for i in range(count)]


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def _json(value):
    # A failed optimizer may expose inf/NaN for an unavailable dual bound.
    # JSON null records the unavailable field without obscuring its failure.
    def clean(item):
        if isinstance(item, (float, np.floating)) and not np.isfinite(item):
            return None
        if isinstance(item, dict):
            return {key: clean(element) for key, element in item.items()}
        if isinstance(item, (list, tuple, np.ndarray)):
            return [clean(element) for element in item]
        return item
    return json.dumps(clean(value), ensure_ascii=False, allow_nan=False, default=_json_default)


def _write_json(path, value):
    path.write_text(_json(value) + "\n", encoding="utf-8")


def _csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _std(values):
    return float(np.std(values, ddof=1)) if len(values) > 1 else 0.


def validate_result(instance, result, reference):
    """Recompute float64 closed-cycle length and gap; reject bogus certificates."""
    if isinstance(reference, Result):
        certificate = reference.metadata
        gap, bound = certificate.get("mip_gap"), certificate.get("bound")
        if (certificate.get("optimal") is not True or certificate.get("status") != 0
                or gap is None or not np.isfinite(gap) or not 0 <= gap <= 1e-8
                or bound is None or not np.isfinite(bound)):
            raise ValueError("reference has no verified optimal certificate")
        optimal = reference.length
        if bound > optimal + max(1e-7, abs(optimal) * 1e-8):
            raise ValueError("reference optimal bound is inconsistent with its length")
    else:
        optimal = float(reference)
    if not np.isfinite(optimal) or optimal <= 0:
        raise ValueError("reference length must be positive and finite")
    if not valid_route(result.route, instance.n):
        raise ValueError("result route is not a legal city permutation")
    length = tour_length(instance.dist, result.route)
    if not np.isfinite(result.length) or not np.isclose(result.length, length, rtol=1e-9, atol=1e-9):
        raise ValueError("result length disagrees with independently recomputed closed tour length")
    if not np.isfinite(result.elapsed) or result.elapsed < 0 or result.evaluations < 0:
        raise ValueError("invalid elapsed time or evaluation count")
    gap = (length / optimal - 1.) * 100
    if gap < -1e-6:
        raise ValueError("result is shorter than the certified optimal reference")
    return dict(valid=True, closed=True, length=length, optimal_length=float(optimal),
                gap_pct=float(max(0., gap)))


def postprocess(instance, result):
    """Same final first-improvement 2-opt for every method; timed separately.

    The final neighborhood scan is charged by Budget. Reaching its safety cap
    raises instead of incorrectly labelling an incomplete scan a local optimum.
    The input Result and its route/metadata are never modified.
    """
    budget = Budget(instance, max_evals=MAX_EVALS)
    route = two_opt_route(instance, result.route, budget)
    length = tour_length(instance.dist, route)
    extra_seconds = budget.elapsed
    if not budget.available():
        raise RuntimeError("2-opt safety cap reached before a complete local stop")
    return Result(route, length, result.elapsed + extra_seconds,
                  result.evaluations + budget.evaluations, list(result.history),
                  {**result.metadata, "base_elapsed": result.elapsed,
                   "postprocess_seconds": extra_seconds,
                   "postprocess_evaluations": budget.evaluations,
                   "postprocess_termination": "local_optimum",
                   "postprocess": "final first-improvement 2-opt (not population hybrid)",
                   "pre_postprocess_length": result.length})


def _classic_diagnostics(result, method, seconds):
    # Current population solvers log every final partial generation/colony too.
    # Only full evaluation increments prove that a full generation/colony ran.
    width = 28 if method == "GA_E" else 20
    history = result.history
    complete = sum(int(current["evaluations"] - previous["evaluations"] >= width)
                   for previous, current in zip(history, history[1:]))
    termination = ("evaluation_budget" if result.evaluations >= MAX_EVALS else
                   "time_budget" if result.elapsed >= seconds else "iteration_limit")
    result.metadata.update(termination=termination,
                           complete_generations=complete if method == "GA_E" else 0,
                           complete_colonies=complete if method == "AS" else 0)
    if method == "AS":
        updates = max(0, len(history) - 1)
        result.metadata.update(pheromone_updates=updates,
                               updates_followed_by_sampling=max(0, updates - 1))
    return complete


def _preflight(seconds, solvers):
    tune = Instance("tune20", np.random.default_rng(20260020).random((20, 2)),
                    source="independent tune20 PCG64 seed=20260020")
    attempts = []
    locked = float(seconds)
    while True:
        enough = True
        for index, method in enumerate(("GA_E", "AS")):
            result = solvers[method](tune, seed=991733 + index, max_evals=MAX_EVALS,
                                     seconds=locked, **CLASSIC_PARAMS[method])
            complete = _classic_diagnostics(result, method, locked)
            attempts.append(dict(method=method, seconds=locked, seed=991733 + index,
                                 complete_updates=complete, elapsed=result.elapsed,
                                 evaluations=result.evaluations))
            enough = enough and complete >= 10
        if enough:
            return locked, dict(instance="tune20", coordinate_seed=20260020,
                                minimum_complete_updates=10, attempts=attempts,
                                locked_seconds=locked, used_test_results=False)
        if locked >= 2.:
            raise RuntimeError("independent preflight failed to complete 10 generations/colonies at >=2s")
        locked = 2.


def aggregate_results(rows):
    """Average seeds within each instance, then describe independent instances."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["instance_id"], row["method"]), []).append(row)
    instance_rows = []
    for (identifier, method), group in grouped.items():
        instance_rows.append(dict(
            instance=group[0]["instance"], instance_id=identifier, method=method,
            n_seeds=len(group), mean_length=float(np.mean([r["length"] for r in group])),
            std_length=_std([r["length"] for r in group]),
            mean_gap_pct=float(np.mean([r["gap_pct"] for r in group])),
            mean_elapsed=float(np.mean([r["elapsed"] for r in group])),
            mean_postprocess_seconds=float(np.mean([r["postprocess_seconds"] for r in group]))))
    summary = []
    for method in dict.fromkeys(row["method"] for row in instance_rows):
        group = [row for row in instance_rows if row["method"] == method]
        lengths = [row["mean_length"] for row in group]
        gaps = [row["mean_gap_pct"] for row in group]
        elapsed = [row["mean_elapsed"] for row in group]
        summary.append(dict(method=method, n_instances=len(group),
                            runs=sum(row["n_seeds"] for row in group),
                            seeds_per_instance=";".join(map(str, sorted({row["n_seeds"] for row in group}))),
                            mean_length=float(np.mean(lengths)), std_length=_std(lengths),
                            mean_gap_pct=float(np.mean(gaps)), std_gap_pct=_std(gaps),
                            mean_elapsed=float(np.mean(elapsed)), std_elapsed=_std(elapsed),
                            mean_postprocess_seconds=float(np.mean([r["mean_postprocess_seconds"] for r in group])),
                            mean_within_seed_std_length=float(np.mean([r["std_length"] for r in group]))))
    return instance_rows, summary


def paired_comparisons(instance_rows):
    """Instance-paired gap differences, bootstrap CI, dz and Holm correction.

    All pairs in this CSV form one Holm family. Wilcoxon is omitted for fewer
    than six independent instances. A deterministic 10,000-resample percentile
    bootstrap is descriptive and does not treat algorithm seeds as instances.
    """
    by_method = {}
    for row in instance_rows:
        by_method.setdefault(row["method"], {})[row["instance_id"]] = row
    pairs = [("DEITSP16", other) for other in ("GA_E", "AS", "DECODE", "NN+2opt", "DEITSP4")]
    pairs += [("DEITSP16+2opt", other) for other in
              ("GA_E+2opt", "AS+2opt", "DECODE+2opt", "NN+2opt", "DEITSP4+2opt")]
    pairs += [(method + "+2opt", method) for method in by_method if not method.endswith("+2opt")]
    rows = []
    rng = np.random.default_rng(20261121)
    for lhs, rhs in pairs:
        if lhs not in by_method or rhs not in by_method:
            continue
        common = sorted(set(by_method[lhs]) & set(by_method[rhs]))
        if not common:
            continue
        diff = np.asarray([by_method[lhs][i]["mean_gap_pct"] - by_method[rhs][i]["mean_gap_pct"]
                           for i in common])
        averages = diff[rng.integers(0, len(diff), size=(10000, len(diff)))].mean(axis=1)
        low, high = np.quantile(averages, [.025, .975])
        std = _std(diff)
        mean = float(diff.mean())
        pvalue = None
        if len(diff) >= 6:
            nonzero = diff[np.abs(diff) > 1e-10]
            pvalue = float(wilcoxon(nonzero).pvalue) if len(nonzero) else 1.
        rows.append(dict(lhs=lhs, rhs=rhs, n_instances=len(diff), mean_gap_difference_pct=mean,
                         ci_low=float(low), ci_high=float(high),
                         standardized_effect=mean / std if std > 0 else None,
                         effect_note="paired dz" if std > 0 else "undefined: zero paired variance",
                         p_wilcoxon=pvalue, p_holm=None,
                         difference_direction="lhs minus rhs gap percentage points; negative favors lhs",
                         inference_unit="instance mean across seeds", correction="Holm across all tested pairs"))
    tests = sorted([row for row in rows if row["p_wilcoxon"] is not None],
                   key=lambda row: row["p_wilcoxon"])
    previous = 0.
    for index, row in enumerate(tests):
        previous = min(1., max(previous, (len(tests) - index) * row["p_wilcoxon"]))
        row["p_holm"] = previous
    return rows


def _sha(path):
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _environment(repo, checkpoint, device):
    versions = {}
    for package in ("numpy", "scipy", "torch", "torchvision"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    env = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
               cpu=platform.processor(), logical_processors=os.cpu_count(), device=device,
               packages=versions, checkpoint=str(checkpoint.resolve()), checkpoint_sha256=_sha(checkpoint),
               official_repo=str(repo.resolve()), official_commit=None, cuda=None, gpu=None,
               timing_scope="serial per-instance latency; classical CPU and neural GPU are not hardware-equivalent",
               source_sha256={str(path.relative_to(ROOT)): _sha(path) for path in
                              [Path(__file__), ROOT / "algorithms/milp_reference.py",
                               ROOT / "algorithms/baselines.py", ROOT / "algorithms/population.py",
                               ROOT / "core/model.py", ROOT / "frontier/deitsp.py"]})
    if repo.is_dir():
        try:
            env["official_commit"] = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.CalledProcessError):
            pass
    try:
        import torch
        env["cuda"] = torch.version.cuda
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            gpu_index = torch.device(device).index if str(device).startswith("cuda") else 0
            env["gpu"] = torch.cuda.get_device_name(gpu_index or 0)
            env["gpu_memory_bytes"] = torch.cuda.get_device_properties(gpu_index or 0).total_memory
        env["torch_threads"] = torch.get_num_threads()
    except ImportError:
        env["cuda_available"] = False
    return env


def _record(instance, identifier, method, seed, steps, result, reference, is_post=False):
    metadata = result.metadata
    verified = validate_result(instance, result, reference)
    return dict(instance=instance.name, instance_id=identifier, method=method, seed=seed, steps=steps,
                postprocess=is_post, **verified, elapsed=result.elapsed,
                base_elapsed=metadata.get("base_elapsed", result.elapsed),
                postprocess_seconds=metadata.get("postprocess_seconds", 0.),
                evaluations=result.evaluations,
                postprocess_evaluations=metadata.get("postprocess_evaluations", 0),
                termination=metadata.get("postprocess_termination" if is_post else "termination", "completed"),
                complete_generations=metadata.get("complete_generations", 0),
                complete_colonies=metadata.get("complete_colonies", 0),
                objective_evaluations=metadata.get("objective_evaluations", result.evaluations -
                                                   metadata.get("postprocess_evaluations", 0)),
                local_search_evaluations=metadata.get("local_search_evaluations", 0),
                inference_seconds=metadata.get("inference_seconds"), decode_seconds=metadata.get("decode_seconds"),
                input_seconds=metadata.get("input_seconds"), candidate_count=metadata.get("candidate_count"),
                route=[int(city) for city in result.route], history=result.history, metadata=metadata)


def run_benchmark(*, out, repo, checkpoint, count=20, seeds=3, seconds=1., steps=(4, 16),
                  device="cuda", solver_provider=None, decoder=None, reference_solver=None,
                  classic_solvers=None):
    """Execute once; injectable providers allow light tests without model weights.

    ``solver_provider(repo=Path, checkpoint=Path, device=str)`` returns an object
    with ``solve(instance, seed=..., steps=...)->Result``. References and classical
    solvers can likewise be injected; their outputs still undergo validation.
    """
    out, repo, checkpoint = Path(out), Path(repo), Path(checkpoint)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {out}")
    instances = generate_instances(count)
    if isinstance(seeds, bool) or not isinstance(seeds, int) or seeds < 1:
        raise ValueError("seeds must be a positive integer")
    if not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("seconds must be positive and finite")
    steps = tuple(steps)
    if not steps or any(isinstance(step, bool) or not isinstance(step, int) or step < 1 for step in steps):
        raise ValueError("steps must contain positive integers")
    if len(set(steps)) != len(steps):
        raise ValueError("steps must be distinct")
    out.mkdir(parents=True)
    jobs = dict(status="running", started_utc=datetime.now(timezone.utc).isoformat(),
                load_seconds=None, warmup_seconds=None, preflight=None, completed_runs=0)
    config = dict(count=count, seeds=list(range(seeds)), requested_seconds=float(seconds),
                  locked_seconds=None, steps=list(steps), max_evals=MAX_EVALS,
                  postprocess_max_evals=MAX_EVALS, classic_params=CLASSIC_PARAMS,
                  postprocess="same final first-improvement 2-opt until complete local stop",
                  reference="HiGHS symmetric-edge MILP with iterative subtour cuts; gap <= 1e-8",
                  model_device=device, model_repo=str(repo), checkpoint=str(checkpoint),
                  sample_unit="instance; first average algorithm seeds within each instance",
                  gap_unit="percent of certified optimal tour length", bootstrap_resamples=10000,
                  bootstrap_seed=20261121, wilcoxon_min_instances=6,
                  multiplicity="Holm across every tested comparison in paired.csv",
                  fairness="classical shared CPU soft time budget; neural GPU fixed steps, not equal hardware")
    _write_json(out / "config.json", config)
    _write_json(out / "jobs.json", jobs)
    _write_json(out / "instances.json", [dict(id=i, name=instance.name, n=instance.n,
                coordinate_seed=20261141 if i == 0 else 20270000 + i, coords=instance.coords,
                distance_rule=instance.distance_rule, source=instance.source)
                for i, instance in enumerate(instances)])
    rows, references = [], []
    try:
        _write_json(out / "environment.json", _environment(repo, checkpoint, device))
        solvers = classic_solvers or {"GA_E": ga, "AS": as_aco}
        locked, preflight = _preflight(seconds, solvers)
        config["locked_seconds"] = locked
        jobs["preflight"] = preflight
        _write_json(out / "config.json", config)
        _write_json(out / "jobs.json", jobs)
        reference_solver = reference_solver or milp_reference
        for identifier, instance in enumerate(instances):
            try:
                reference = reference_solver(instance)
                validate_result(instance, reference, reference)
                references.append(dict(instance=instance.name, instance_id=identifier, **asdict(reference)))
                _write_json(out / "reference.json", references)
            except Exception as error:
                references.append(dict(instance=instance.name, instance_id=identifier,
                                       error=str(error), metadata=getattr(error, "metadata", {"optimal": False})))
                _write_json(out / "reference.json", references)
                raise
        if solver_provider is None or decoder is None:
            from frontier.deitsp import DEITSPSolver, decode_without_model
            solver_provider = solver_provider or DEITSPSolver
            decoder = decoder or decode_without_model
        started = perf_counter()
        solver = solver_provider(repo=repo, checkpoint=checkpoint, device=device)
        jobs["load_seconds"] = perf_counter() - started
        jobs["model_metadata"] = getattr(solver, "metadata", {})
        warmup = Instance("neural_warmup_tune20", np.random.default_rng(20260020).random((20, 2)))
        started = perf_counter()
        warmed = solver.solve(warmup, seed=991731, steps=min(steps))
        jobs.update(warmup_seconds=perf_counter() - started,
                    warmup=dict(instance=warmup.name, coordinate_seed=20260020, seed=991731,
                                steps=min(steps), elapsed=warmed.elapsed, metadata=warmed.metadata))
        jobs["planned_runs"] = [dict(instance=instance.name, method=method, seed=seed,
                                      steps=step, postprocess=post)
            for instance in instances
            for method, seed, step in ([("NN", 0, None), ("DECODE", 0, None)] +
                [(method, seed, None) for method in ("GA_E", "AS") for seed in range(seeds)] +
                [(f"DEITSP{step}", seed, step) for step in steps for seed in range(seeds)])
            for post, method in [(False, method), (True, method + "+2opt")]]
        _write_json(out / "jobs.json", jobs)
        with (out / "raw.jsonl").open("w", encoding="utf-8", newline="\n") as plain, \
                gzip.open(out / "raw.jsonl.gz", "wt", encoding="utf-8", newline="\n") as compressed:
            def save(instance, identifier, method, seed, step, result, reference):
                for post, candidate in [(False, result), (True, None)]:
                    if post:
                        candidate = postprocess(instance, result)
                    row = _record(instance, identifier, method + ("+2opt" if post else ""),
                                  seed, step, candidate, reference, post)
                    line = _json(row) + "\n"
                    plain.write(line)
                    plain.flush()
                    compressed.write(line)
                    compressed.flush()
                    rows.append(row)
                    jobs["completed_runs"] = len(rows)
                    _write_json(out / "jobs.json", jobs)

            for identifier, instance in enumerate(instances):
                ref = references[identifier]
                reference = Result(ref["route"], ref["length"], ref["elapsed"], ref["evaluations"],
                                   ref["history"], ref["metadata"])
                save(instance, identifier, "NN", 0, None, nearest_neighbor(instance), reference)
                save(instance, identifier, "DECODE", 0, None, decoder(instance, repo), reference)
                for method in ("GA_E", "AS"):
                    for seed in range(seeds):
                        result = solvers[method](instance, seed=seed, max_evals=MAX_EVALS,
                                                 seconds=locked, **CLASSIC_PARAMS[method])
                        _classic_diagnostics(result, method, locked)
                        save(instance, identifier, method, seed, None, result, reference)
                for step in steps:
                    for seed in range(seeds):
                        result = solver.solve(instance, seed=seed, steps=step)
                        save(instance, identifier, f"DEITSP{step}", seed, step, result, reference)
        instance_rows, summary = aggregate_results(rows)
        _csv(out / "runs.csv", rows, RUN_FIELDS)
        _csv(out / "instance_summary.csv", instance_rows, INSTANCE_FIELDS)
        _csv(out / "summary.csv", summary, SUMMARY_FIELDS)
        _csv(out / "paired.csv", paired_comparisons(instance_rows), PAIRED_FIELDS)
        jobs.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat())
        _write_json(out / "jobs.json", jobs)
        return out
    except Exception as error:
        jobs.update(status="failed", error=str(error), traceback=traceback.format_exc(),
                    finished_utc=datetime.now(timezone.utc).isoformat())
        _write_json(out / "jobs.json", jobs)
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3, help="number of fixed seeds 0..N-1")
    parser.add_argument("--seconds", type=float, default=1.)
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 16])
    parser.add_argument("--out", type=Path, default=ROOT / "results/frontier_compare")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    print(run_benchmark(**vars(args)))


if __name__ == "__main__":
    main()
