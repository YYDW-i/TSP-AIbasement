"""Neural diagnostics, closed-tour rewards, and honest budget accounting."""
import numpy as np
import pytest


def square():
    from core.model import Instance
    return Instance("square", [[0, 0], [1, 0], [1, 1], [0, 1]])


def test_hopfield_gradient_matches_independent_finite_differences():
    from algorithms.neural import hopfield_energy_gradient
    from core.model import Instance
    x = Instance("triangle", [[0, 0], [3, 0], [3, 4]])
    v = np.array([[.2, .4, .7], [.8, .3, .1], [.6, .5, .9]])
    _, gradient = hopfield_energy_gradient(v, x.dist, penalty=3.0,
                                          binary_weight=1.3, temperature=.07)
    for index in np.ndindex(v.shape):
        plus, minus = v.copy(), v.copy()
        plus[index] += 1e-6
        minus[index] -= 1e-6
        e_plus, _ = hopfield_energy_gradient(plus, x.dist, penalty=3.0,
                                            binary_weight=1.3, temperature=.07)
        e_minus, _ = hopfield_energy_gradient(minus, x.dist, penalty=3.0,
                                             binary_weight=1.3, temperature=.07)
        assert gradient[index] == pytest.approx((e_plus-e_minus)/2e-6, abs=1e-7)


def test_hopfield_permutation_energy_counts_the_closing_edge():
    from algorithms.neural import hopfield_energy_gradient
    from core.model import Instance
    x = Instance("triangle", [[0, 0], [3, 0], [3, 4]])
    energy, _ = hopfield_energy_gradient(np.eye(3), x.dist)
    assert energy == pytest.approx(12.0)


def test_raw_threshold_decoder_rejects_duplicate_cities():
    from algorithms.neural import decode_hopfield
    diagnostics = decode_hopfield(np.array([[.9, .9, .9], [.1, .1, .1], [.1, .1, .1]]))
    assert diagnostics["raw_valid"] is False
    assert diagnostics["raw_route"] is None
    assert diagnostics["row_violation"] == 4
    assert diagnostics["column_violation"] == 0
    assert diagnostics["active_units"] == 3
    valid = decode_hopfield(np.eye(3)[:, [2, 0, 1]])
    assert valid["raw_valid"] is True
    assert valid["raw_route"] == [2, 0, 1]


def test_greedy_repair_makes_a_bijection_without_claiming_raw_success():
    from algorithms.neural import decode_hopfield, greedy_assignment
    activity = np.array([[.9, .8, .7], [.85, .1, .2], [.1, .7, .6]])
    assert not decode_hopfield(activity)["raw_valid"]
    assert greedy_assignment(activity) == [0, 2, 1]


def test_hopfield_reports_invalid_raw_and_repaired_quality_separately():
    from algorithms.neural import hopfield
    result = hopfield(square(), steps=0, max_evals=1,
                      initial_activity=np.full((4, 4), .25))
    assert sorted(result.route) == [0, 1, 2, 3]
    assert np.isfinite(result.length)
    assert result.evaluations == 1
    assert result.metadata["raw_valid"] is False
    assert result.metadata["raw_route"] is None
    assert result.metadata["raw_length"] is None
    assert result.metadata["repair_applied"] is True
    assert result.metadata["repaired_length"] == result.length
    assert result.metadata["energy_updates"] == 0


def test_hopfield_valid_raw_is_not_relabelled_as_repair():
    from algorithms.neural import hopfield
    result = hopfield(square(), steps=0, initial_activity=np.eye(4))
    assert result.metadata["raw_valid"] is True
    assert result.metadata["repair_applied"] is False
    assert result.metadata["raw_length"] == pytest.approx(4)
    assert result.length == pytest.approx(4)


def test_continuous_hopfield_dynamics_reduce_energy_and_are_reproducible():
    from algorithms.neural import hopfield
    a = hopfield(square(), seed=12, steps=100, max_evals=1)
    b = hopfield(square(), seed=12, steps=100, max_evals=1)
    energies = np.array([h["energy"] for h in a.history])
    assert a.metadata["energy_updates"] > 0
    assert len(energies) == a.metadata["energy_updates"] + 1
    assert energies[-1] < energies[0]
    assert np.all(np.diff(energies) <= 1e-10)
    assert a.route == b.route
    assert a.length == b.length
    assert np.array_equal(energies, [h["energy"] for h in b.history])
    assert a.evaluations == b.evaluations == 1


def test_q_transition_masks_visited_actions_and_rewards_the_closing_edge():
    from algorithms.neural import legal_actions, transition
    from core.model import Instance
    x = Instance("triangle", [[0, 0], [3, 0], [3, 4]])
    assert legal_actions((0, 1), 3) == [1, 2]
    assert transition(x.dist, (0, 1), 1) == ((1, 3), -3.0, False)
    assert transition(x.dist, (1, 3), 2) == ((2, 7), -9.0, True)
    with pytest.raises(ValueError):
        transition(x.dist, (1, 3), 0)


def test_q_update_masks_bootstrap_values_and_never_bootstraps_terminal():
    from algorithms.neural import q_update
    q = {(0, 1): np.zeros(3), (1, 3): np.array([1000., 1000., -9.]),
         (2, 7): np.full(3, 1000.)}
    q_update(q, (0, 1), 1, -3., (1, 3), False, alpha=1., n=3)
    assert q[(0, 1)][1] == pytest.approx(-12.)
    q_update(q, (1, 3), 2, -9., (2, 7), True, alpha=1., n=3)
    assert q[(1, 3)][2] == pytest.approx(-9.)


def test_q_greedy_evaluation_masks_invalid_high_q_values():
    from algorithms.neural import greedy_policy
    q = {(0, 1): np.array([999., -2., -3., -4.]),
         (1, 3): np.array([999., 999., -1., -2.]),
         (2, 7): np.array([999., 999., 999., -1.])}
    assert greedy_policy(q, 4) == [0, 1, 2, 3]


def test_q_training_records_full_closed_returns_and_separate_costs():
    from algorithms.neural import q_learning
    from core.model import Instance
    x = Instance("triangle", [[0, 0], [3, 0], [3, 4]])
    result = q_learning(x, seed=3, episodes=4, max_evals=8)
    assert result.evaluations == 5
    assert result.length == pytest.approx(12)
    assert [row["return"] for row in result.history if "return" in row] == [-12.] * 4
    assert result.metadata["completed_episodes"] == 4
    assert result.metadata["success_rate"] == 1.
    assert result.metadata["training_evaluations"] == 4
    assert result.metadata["evaluation_evaluations"] == 1
    assert result.metadata["state_count"] > 0
    assert result.metadata["training_seconds"] >= 0
    assert result.metadata["eval_seconds"] >= 0
    assert result.metadata["td_updates"] == 8


def test_q_reserves_greedy_evaluation_and_seed_reproduces_training():
    from algorithms.neural import q_learning
    a = q_learning(square(), seed=42, episodes=500, max_evals=8)
    b = q_learning(square(), seed=42, episodes=500, max_evals=8)
    assert a.evaluations == b.evaluations == 8
    assert a.metadata["completed_episodes"] == 7
    assert a.route == b.route
    assert a.length == b.length
    assert [h.get("return") for h in a.history] == [h.get("return") for h in b.history]
    no_train = q_learning(square(), episodes=100, max_evals=1)
    assert no_train.evaluations == 1
    assert no_train.metadata["completed_episodes"] == 0
    assert sorted(no_train.route) == [0, 1, 2, 3]


@pytest.mark.parametrize("method", ["hopfield", "q_learning"])
def test_tiny_time_budget_still_finishes_one_legal_evaluation(method):
    import algorithms.neural as neural
    result = getattr(neural, method)(square(), seconds=1e-12, max_evals=1)
    assert sorted(result.route) == [0, 1, 2, 3]
    assert np.isfinite(result.length)
    assert result.evaluations == 1
    assert result.metadata["time_budget_exhausted"] is True


@pytest.mark.parametrize("method", ["hopfield", "q_learning"])
def test_neural_methods_handle_duplicate_coordinates(method):
    import algorithms.neural as neural
    from core.model import Instance
    x = Instance("coincident", np.zeros((4, 2)))
    result = getattr(neural, method)(x, max_evals=5, steps=15, episodes=3)
    assert result.length == 0.
    assert sorted(result.route) == [0, 1, 2, 3]


@pytest.mark.parametrize("method", ["hopfield", "q_learning"])
def test_neural_methods_reject_nonpositive_budgets(method):
    import algorithms.neural as neural
    with pytest.raises(ValueError):
        getattr(neural, method)(square(), max_evals=0)
    with pytest.raises(ValueError):
        getattr(neural, method)(square(), seconds=0)
