"""群体求解器的行为测试：合法排列、可重复性和共用评价预算。"""

import math

import numpy as np
import pytest


def sample_instance(n=11):
    from core.model import Instance

    return Instance("population-test", np.random.default_rng(2026).random((n, 2)))


def check_result(result, instance, limit):
    assert sorted(result.route) == list(range(instance.n))
    expected = sum(instance.dist[result.route[i], result.route[(i + 1) % instance.n]]
                   for i in range(instance.n))
    assert result.length == pytest.approx(expected)
    assert 1 <= result.evaluations <= limit
    assert math.isfinite(result.length)
    assert result.elapsed >= 0
    assert (result.metadata["objective_evaluations"]
            + result.metadata["local_search_evaluations"]) == result.evaluations
    assert result.history
    assert all(row["evaluations"] <= result.evaluations for row in result.history)
    assert all(a["best"] >= b["best"] for a, b in zip(result.history, result.history[1:]))
    assert result.history[-1]["best"] == pytest.approx(result.length)


@pytest.mark.parametrize("solver_name", ["ga", "as_aco", "pso"])
@pytest.mark.parametrize("limit", [1, 2, 7, 53])
@pytest.mark.parametrize("local_search", [False, True])
def test_valid_tours_under_tiny_budget(solver_name, limit, local_search):
    from algorithms import population

    instance = sample_instance()
    result = getattr(population, solver_name)(instance, seed=3, max_evals=limit,
                                              local_search=local_search)
    check_result(result, instance, limit)


def test_ordered_crossover_preserves_segment_and_circular_parent_order():
    from algorithms.population import ordered_crossover

    # 从第二个切点开始依父本二循环填充，保留父本一的半开片段 [2:5]。
    child = ordered_crossover(list(range(8)), [3, 7, 5, 1, 6, 0, 2, 4],
                              np.random.default_rng(0), cuts=(2, 5))
    assert child == [1, 6, 2, 3, 4, 0, 7, 5]
    for n in [1, 2, 9]:
        rng = np.random.default_rng(19)
        for _ in range(20):
            child = ordered_crossover(rng.permutation(n).tolist(),
                                      rng.permutation(n).tolist(), rng)
            assert sorted(child) == list(range(n))


@pytest.mark.parametrize("solver_name", ["ga", "as_aco", "pso"])
def test_fixed_seed_repeats_trajectory(solver_name):
    from algorithms import population

    solver = getattr(population, solver_name)
    instance = sample_instance()
    a = solver(instance, seed=42, max_evals=130)
    b = solver(instance, seed=42, max_evals=130)
    assert a.route == b.route
    assert a.length == b.length
    assert a.evaluations == b.evaluations
    assert [(row["evaluations"], row["best"]) for row in a.history] == [
        (row["evaluations"], row["best"]) for row in b.history]


@pytest.mark.parametrize("solver_name", ["ga", "as_aco", "pso"])
@pytest.mark.parametrize("local_search", [False, True])
def test_tiny_time_budget_keeps_one_evaluated_legal_solution(solver_name, local_search):
    from algorithms import population

    instance = sample_instance()
    result = getattr(population, solver_name)(instance, seed=17, seconds=1e-12,
                                              local_search=local_search)
    check_result(result, instance, 1)
    assert result.evaluations == 1


def test_ga_records_population_diagnostics_and_supports_ablation():
    from algorithms.population import ga

    instance = sample_instance()
    for elites in [0, 1, 2]:
        result = ga(instance, seed=9, max_evals=71, population=8,
                    generations=3, elitism=elites, mutation_rate=0.3)
        check_result(result, instance, 71)
        assert result.metadata["elitism"] == elites
        assert len(result.history) == 4
        assert all(row["mean"] >= row["best"] - 1e-12 for row in result.history)
        assert all(0 <= row["diversity"] <= 1 for row in result.history)


def test_ant_system_all_ants_and_mmas_best_only_have_distinct_updates():
    from core.model import Instance
    from algorithms.population import as_aco

    instance = Instance("triangle", [[0, 0], [1, 0], [0, 1]])
    common = dict(seed=7, max_evals=20, ants=3, iterations=1, tau0=1.0,
                  rho=0.5, q=1.0)
    ant_system = as_aco(instance, variant="AS", **common)
    mmas = as_aco(instance, variant="MMAS", **common)
    length = 2 + math.sqrt(2)
    assert ant_system.metadata["pheromone_max"] == pytest.approx(0.5 + 3 / length)
    assert mmas.metadata["pheromone_max"] == pytest.approx(1 / (0.5 * length))
    assert mmas.metadata["tau_min"] <= mmas.metadata["pheromone_min"]
    assert mmas.metadata["pheromone_max"] <= mmas.metadata["tau_max"] + 1e-12
    for result in [ant_system, mmas]:
        check_result(result, instance, 20)
        assert all(0 <= row["entropy"] <= 1 + 1e-12 for row in result.history)


def test_ant_transition_probabilities_and_entropy_match_weights():
    from algorithms.population import _ant_route
    from core.model import Instance

    instance = Instance("choice", [[0, 0], [1, 0], [0, 1]])
    log_weights = np.zeros((3, 3))
    log_weights[0, 1] = math.log(3)
    rng = np.random.default_rng(82)
    second_city = []
    expected_entropy = -(0.75 * math.log(0.75) + 0.25 * math.log(0.25)) / math.log(2)
    for _ in range(6000):
        route, entropy = _ant_route(instance, log_weights, rng)
        assert sorted(route) == [0, 1, 2]
        if route[0] == 0:
            second_city.append(route[1])
            assert entropy == pytest.approx(expected_entropy)
    # 0出发后权重3:1，即P(选1)=.75；统计容差远高于固定种子的采样误差。
    assert np.mean(np.asarray(second_city) == 1) == pytest.approx(.75, abs=.04)


@pytest.mark.parametrize("solver_name,params", [
    ("ga", {"population": 2, "generations": 0}),
    ("as_aco", {"ants": 2, "iterations": 0}),
    ("pso", {"particles": 2, "iterations": 0}),
])
def test_local_search_candidates_are_charged(solver_name, params):
    from algorithms import population

    instance = sample_instance(12)
    solver = getattr(population, solver_name)
    base = solver(instance, seed=11, max_evals=40, local_search=False, **params)
    improved = solver(instance, seed=11, max_evals=40, local_search=True, **params)
    check_result(improved, instance, 40)
    assert improved.evaluations > base.evaluations


@pytest.mark.parametrize("solver_name", ["ga", "as_aco", "pso"])
def test_duplicate_coordinates_and_zero_length_tours(solver_name):
    from core.model import Instance
    from algorithms import population

    for coords in [[[0, 0], [0, 0], [0, 0]], [[0, 0], [0, 0], [1, 0], [1, 0]]]:
        instance = Instance("duplicates", coords)
        result = getattr(population, solver_name)(instance, max_evals=35)
        check_result(result, instance, 35)


def test_improved_wrappers_preserve_budget_and_label_mechanism():
    from improved import ga_two_opt, mmas, pso_two_opt

    instance = sample_instance()
    for solver in [ga_two_opt, mmas, pso_two_opt]:
        result = solver(instance, seed=4, max_evals=60)
        check_result(result, instance, 60)
        assert result.metadata["improvement"]


@pytest.mark.parametrize("solver_name,bad_params", [
    ("ga", {"population": 0}),
    ("ga", {"elitism": 7}),
    ("as_aco", {"variant": "unknown"}),
    ("as_aco", {"rho": 0}),
    ("pso", {"particles": 0}),
    ("pso", {"inertia": float("nan")}),
])
def test_invalid_parameters_are_rejected(solver_name, bad_params):
    from algorithms import population

    with pytest.raises(ValueError):
        getattr(population, solver_name)(sample_instance(), **bad_params)
