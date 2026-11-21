import csv
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from core.model import Result, tour_length
from experiments.frontier_compare import (aggregate_results, generate_instances,
                                         paired_comparisons, postprocess,
                                         run_benchmark, validate_result)


def test_instances_are_fixed_independent_uniform_tsp20():
    instances = generate_instances(20)
    assert len(instances) == 20
    assert np.array_equal(instances[0].coords,
                          np.random.default_rng(20261141).random((20, 2)))
    for i in range(1, 20):
        assert np.array_equal(instances[i].coords,
                              np.random.default_rng(20270000 + i).random((20, 2)))


def test_postprocessing_reaches_full_local_stop_and_counts_extra_work():
    from core.model import Instance
    instance = Instance("square", [[0, 0], [1, 0], [1, 1], [0, 1]])
    source = Result([0, 2, 1, 3], tour_length(instance.dist, [0, 2, 1, 3]), .25, 7)
    improved = postprocess(instance, source)
    assert improved.length == pytest.approx(4.)
    assert improved.elapsed >= source.elapsed
    assert improved.metadata["postprocess_evaluations"] > 0
    assert improved.evaluations == 7 + improved.metadata["postprocess_evaluations"]
    assert improved.metadata["postprocess_termination"] == "local_optimum"
    assert source.route == [0, 2, 1, 3]


def test_postprocessing_safety_limit_is_not_called_local_optimum(monkeypatch):
    import experiments.frontier_compare as module
    from core.model import Instance
    instance = Instance("square", [[0, 0], [1, 0], [1, 1], [0, 1]])
    source = Result([0, 2, 1, 3], tour_length(instance.dist, [0, 2, 1, 3]), .25, 7)
    monkeypatch.setattr(module, "MAX_EVALS", 1)
    with pytest.raises(RuntimeError, match="complete local stop"):
        postprocess(instance, source)


def test_reject_inconsistent_length_and_missing_optimal_certificate():
    instance = generate_instances(1)[0]
    route = list(range(20))
    with pytest.raises(ValueError, match="length"):
        validate_result(instance, Result(route, -1., .1, 1), 4.)
    with pytest.raises(ValueError, match="optimal"):
        validate_result(instance, Result(route, tour_length(instance.dist, route), .1, 1),
                        Result(route, 4., .1, 1))


def test_aggregation_uses_instances_after_seed_means():
    rows = [dict(instance=f"i{i}", instance_id=i, method="DEITSP16", seed=j,
                 length=length, gap_pct=length, elapsed=.1, postprocess_seconds=0.)
            for i, values in enumerate([[1., 3., 5.], [9.]])
            for j, length in enumerate(values)]
    per_instance, summary = aggregate_results(rows)
    assert len(per_instance) == 2
    assert summary[0]["mean_length"] == 6.  # (mean(1,3,5)+9)/2, not 4.5
    assert summary[0]["n_instances"] == 2


def test_paired_comparisons_use_instance_means_and_explicit_direction():
    rows = [dict(instance=f"i{i}", instance_id=i, method=method,
                 mean_gap_pct=float(i + offset), mean_length=float(i + offset),
                 mean_elapsed=.1, n_seeds=3, std_length=0., mean_postprocess_seconds=0.)
            for i in range(8) for method, offset in [("DEITSP16", 0), ("GA_E", 1)]]
    paired = paired_comparisons(rows)
    assert len(paired) == 1
    assert paired[0]["n_instances"] == 8
    assert paired[0]["mean_gap_difference_pct"] == -1.
    assert paired[0]["ci_low"] == paired[0]["ci_high"] == -1.
    assert paired[0]["p_holm"] <= .05


def fake_result(instance, **kwargs):
    route = list(range(instance.n))
    return Result(route, tour_length(instance.dist, route), .001, 1,
                  metadata={"candidate_count": kwargs.get("steps", 0) + 1})


def fake_classic(instance, **kwargs):
    result = fake_result(instance)
    result.evaluations = 310
    result.history = [dict(step=0, evaluations=30)] + [
        dict(step=i, evaluations=30 + 28 * i) for i in range(1, 11)]
    if "ants" in kwargs:
        result.evaluations = 201
        result.history = [dict(step=0, evaluations=1)] + [
            dict(step=i, evaluations=1 + 20 * i) for i in range(1, 11)]
    return result


class FakeSolver:
    def solve(self, instance, **kwargs):
        return fake_result(instance, **kwargs)


def test_preflight_can_lock_two_seconds_using_only_independent_tune_instance():
    import experiments.frontier_compare as module
    seen = []

    def solver(instance, **kwargs):
        seen.append((instance.name, kwargs["seconds"], kwargs["seed"]))
        result = fake_classic(instance, **kwargs)
        if kwargs["seconds"] == 1.:
            result.history = result.history[:10]  # nine complete updates
        return result

    locked, record = module._preflight(1., {"GA_E": solver, "AS": solver})
    assert locked == 2.
    assert len(record["attempts"]) == 4
    assert all(name == "tune20" and seed not in (0, 1, 2) for name, _, seed in seen)
    assert [seconds for _, seconds, _ in seen] == [1., 1., 2., 2.]


def test_reference_failure_is_explicitly_persisted(tmp_path, monkeypatch):
    import experiments.frontier_compare as module
    from algorithms.milp_reference import ExactReferenceError
    monkeypatch.setattr(module, "_environment", lambda *args: {"test_double": True})

    def failure(instance):
        raise ExactReferenceError("time limit", {"optimal": False, "bound": float("nan"),
                                                "mip_gap": float("inf"), "solver_calls": 1})

    out = tmp_path / "failed"
    with pytest.raises(ExactReferenceError, match="time limit"):
        run_benchmark(out=out, repo="official", checkpoint="weights", count=1,
                      reference_solver=failure, classic_solvers={"GA_E": fake_classic, "AS": fake_classic})
    jobs = json.loads((out / "jobs.json").read_text(encoding="utf-8"))
    reference = json.loads((out / "reference.json").read_text(encoding="utf-8"))[0]
    assert jobs["status"] == "failed"
    assert reference["metadata"]["optimal"] is False
    assert reference["metadata"]["bound"] is None
    assert reference["error"] == "time limit"


def test_benchmark_writes_reviewable_outputs_without_neural_dependency(tmp_path, monkeypatch):
    out = tmp_path / "run"
    # Keep the artifact-flow test independent of an optional Torch installation.
    import experiments.frontier_compare as module
    monkeypatch.setattr(module, "_environment", lambda *args: {"test_double": True})

    run_benchmark(out=out, repo=Path("official"), checkpoint=Path("weights"),
                  count=2, seeds=2, steps=(4, 16), solver_provider=lambda **kw: FakeSolver(),
                  decoder=lambda instance, repo: fake_result(instance),
                  classic_solvers={"GA_E": fake_classic, "AS": fake_classic})
    expected = {"instances.json", "config.json", "environment.json", "jobs.json",
                "raw.jsonl", "raw.jsonl.gz", "reference.json", "runs.csv",
                "instance_summary.csv", "summary.csv", "paired.csv"}
    assert expected <= {p.name for p in out.iterdir()}
    plain = (out / "raw.jsonl").read_text(encoding="utf-8")
    assert gzip.open(out / "raw.jsonl.gz", "rt", encoding="utf-8").read() == plain
    rows = [json.loads(line) for line in plain.splitlines()]
    assert len(rows) == 2 * (4 + 2 * 4 + 2 * 4)
    assert all(row["valid"] and row["closed"] for row in rows)
    assert all(row["length"] >= 0 and np.isfinite(row["gap_pct"]) for row in rows)
    assert all(row["complete_generations"] >= 10 for row in rows if row["method"] == "GA_E")
    jobs = json.loads((out / "jobs.json").read_text(encoding="utf-8"))
    assert jobs["status"] == "complete"
    assert jobs["warmup_seconds"] >= 0
    with (out / "summary.csv").open(encoding="utf-8", newline="") as stream:
        assert all(int(row["n_instances"]) == 2 for row in csv.DictReader(stream))
    with pytest.raises(FileExistsError):
        run_benchmark(out=out, repo=Path("official"), checkpoint=Path("weights"))
