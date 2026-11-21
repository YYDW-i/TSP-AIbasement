import csv
import gzip
import json

import pytest


def test_validation_pairs_seeds_and_preserves_raw_diagnostics(tmp_path):
    from algorithms import population
    from experiments.validate_mechanisms import run_validation

    original_budget = population.Budget
    out = run_validation(out=tmp_path / "validation", eval_budget=8, repeats=1)
    assert population.Budget is original_budget
    with gzip.open(out / "raw.jsonl.gz", "rt", encoding="utf-8") as stream:
        raw = [json.loads(line) for line in stream]
    assert {r["algorithm"] for r in raw} == {"GA_E", "GA_EL", "AS_L", "MMAS_L"}
    assert len(raw) == 4
    assert {r["seed"] for r in raw} == {0}
    assert {r["instance"] for r in raw} == {"test100"}
    assert len({r["instance_hash"] for r in raw}) == 1
    assert all(r["status"] == "ok" and r["evaluations"] == 8 for r in raw)
    assert all(sorted(r["route"]) == list(range(100)) for r in raw)
    assert all(r["post_hoc"] and not r["preregistered"] for r in raw)
    assert all(r["source_hash"] and r["history"] for r in raw)
    config = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    assert config["config"]["eval_budget"] == 8
    assert config["config"]["seeds"] == [0]
    assert config["diagnostics_overhead_included"]
    with (out / "diagnostics.csv").open(encoding="utf-8-sig", newline="") as stream:
        diagnostics = list(csv.DictReader(stream))
    assert len(diagnostics) == 4
    ga = next(row for row in diagnostics if row["algorithm"] == "GA_EL")
    assert int(ga["initial_population_size"]) == 1
    assert int(ga["complete_generations"]) == 0
    assert int(ga["local_search_evaluations"]) == 7
    with (out / "summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        assert len(list(csv.DictReader(stream))) == 4
    with pytest.raises(FileExistsError):
        run_validation(out=out, eval_budget=8, repeats=1)


def test_diagnostics_distinguish_complete_and_partial_generations():
    from experiments.validate_mechanisms import extract_diagnostics

    record = dict(algorithm="GA_EL", seed=0, params={"population": 4, "elitism": 2},
                  length=4., elapsed=.1, evaluations=33, status="ok", instance="test100",
                  metadata={"objective_evaluations": 7, "local_search_evaluations": 26,
                            "validation": {"objective_evaluation_positions": [1, 6, 11, 16, 21, 26, 31]}},
                  history=[dict(step=0, evaluations=20), dict(step=1, evaluations=30),
                           dict(step=2, evaluations=33)])
    row = extract_diagnostics(record)
    assert row["initial_population_size"] == 4
    assert row["complete_generations"] == 1
    assert row["partial_generations"] == 1
    assert row["initial_population_complete"]
    assert row["objective_evaluations"] + row["local_search_evaluations"] == 33


def test_ant_diagnostics_count_partial_colony_updates_and_reuse():
    from experiments.validate_mechanisms import extract_diagnostics

    record = dict(algorithm="MMAS_L", seed=0, params={"ants": 2}, length=4., elapsed=.1,
                  evaluations=16, status="ok", instance="test100",
                  metadata={"objective_evaluations": 4, "local_search_evaluations": 12,
                            "validation": {"objective_evaluation_positions": [1, 6, 11, 16]}},
                  history=[dict(step=0, evaluations=1), dict(step=1, evaluations=11),
                           dict(step=2, evaluations=16)])
    row = extract_diagnostics(record)
    assert row["complete_colonies"] == 1
    assert row["partial_colonies"] == 1
    assert row["pheromone_updates"] == 2
    assert row["used_after_update"]
    assert row["updates_with_subsequent_sampling"] == 1
    assert not row["last_update_used_afterward"]


@pytest.mark.parametrize("kwargs", [{"eval_budget": 0}, {"repeats": 0}])
def test_validation_rejects_nonpositive_workload(tmp_path, kwargs):
    from experiments.validate_mechanisms import run_validation

    with pytest.raises(ValueError):
        run_validation(out=tmp_path / "unused", **kwargs)


def test_validation_preserves_failed_nonfinite_results_without_corrupting_json(tmp_path, monkeypatch):
    from algorithms import population
    from core.model import Result
    from experiments.validate_mechanisms import run_validation

    original_budget = population.Budget
    # 边界故障注入：合法排列但目标为NaN，不能进入质量汇总，也不能破坏原始JSON。
    def invalid_solver(instance, **kwargs):
        return Result(list(range(100)), float("nan"), .1, 1)

    monkeypatch.setattr(population, "ga", invalid_solver)
    out = run_validation(tmp_path / "failed", eval_budget=8, repeats=1)
    assert population.Budget is original_budget
    with gzip.open(out / "raw.jsonl.gz", "rt", encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream]
    assert [row["status"] for row in records] == ["failed", "failed", "ok", "ok"]
    assert all("length" not in row for row in records[:2])
    environment = json.loads((out / "environment.json").read_text(encoding="utf-8"))
    assert environment["failed_jobs"] == 2
