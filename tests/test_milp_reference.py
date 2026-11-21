from itertools import permutations
from types import SimpleNamespace

import numpy as np
import pytest

from algorithms.exact import held_karp
from algorithms.milp_reference import ExactReferenceError, milp_reference
from core.model import Instance, tour_length, valid_route


@pytest.mark.parametrize("n,seed", [(5, 13), (6, 27), (7, 82), (8, 19), (8, 41)])
def test_milp_matches_independent_enumeration_and_held_karp(n, seed):
    instance = Instance("tiny", np.random.default_rng(seed).random((n, 2)))
    exhaustive = min(tour_length(instance.dist, [0, *tail])
                     for tail in permutations(range(1, n)))
    result = milp_reference(instance)
    assert valid_route(result.route, n)
    assert result.length == pytest.approx(exhaustive, abs=1e-8)
    assert result.length == pytest.approx(held_karp(instance).length, abs=1e-8)
    assert result.metadata["optimal"] is True
    assert result.metadata["mip_gap"] <= 1e-8
    assert result.metadata["bound"] == pytest.approx(result.length, abs=1e-7)


def test_subtour_cuts_join_disjoint_triangle_relaxation():
    instance = Instance("two-clusters", [[0, 0], [.1, 0], [0, .1],
                                         [10, 0], [10.1, 0], [10, .1]])
    result = milp_reference(instance)
    assert result.metadata["ncuts"] >= 2
    assert result.metadata["solver_calls"] >= 2
    assert result.length == pytest.approx(held_karp(instance).length)


@pytest.mark.parametrize("status,gap", [(1, 0.0), (0, .01), (2, 0.0), (0, None)])
def test_nonoptimal_backend_never_certifies_optimal(monkeypatch, status, gap):
    import algorithms.milp_reference as module
    monkeypatch.setattr(module, "milp", lambda **kwargs: SimpleNamespace(
        status=status, mip_gap=gap, mip_dual_bound=3., message="test limit",
        x=np.ones(3), fun=3.))
    with pytest.raises(ExactReferenceError) as error:
        milp_reference(Instance("tri", [[0, 0], [1, 0], [0, 1]]))
    assert error.value.metadata["optimal"] is False
    assert error.value.metadata["solver_calls"] == 1


def test_invalid_integer_solution_is_rejected(monkeypatch):
    import algorithms.milp_reference as module
    monkeypatch.setattr(module, "milp", lambda **kwargs: SimpleNamespace(
        status=0, mip_gap=0., mip_dual_bound=0., message="bad",
        x=np.zeros(3), fun=0.))
    with pytest.raises(ExactReferenceError, match="degree"):
        milp_reference(Instance("tri", [[0, 0], [1, 0], [0, 1]]))
