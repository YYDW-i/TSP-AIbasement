import itertools
import numpy as np
import pytest


def test_geometry_and_routes():
    from core.model import Instance, tour_length, valid_route
    square = Instance('square', [[0,0],[1,0],[1,1],[0,1]])
    assert tour_length(square.dist, [0,1,2,3]) == 4
    assert tour_length(square.dist, [3,2,1,0]) == 4
    assert valid_route([0,1,2,3],4)
    assert not valid_route([0,1,1,3],4)
    assert not valid_route([0,1,2,3,0],4)
    with pytest.raises(ValueError): Instance('empty', [])
    with pytest.raises(ValueError): Instance('bad', [[0,0],[np.nan,1]])


def test_tsplib_rounding_and_duplicates():
    from core.model import Instance
    x=Instance('round',[[0,0],[1.5,0],[0,0]],'EUC_2D')
    assert x.dist[0,1]==2 and x.dist[0,2]==0


def test_budget():
    from core.model import Instance,Budget
    b=Budget(Instance('x',[[0,0],[1,0],[0,1]]),2)
    assert b.evaluate([0,1,2])>0
    b.charge()
    assert not b.available()
    with pytest.raises(RuntimeError): b.evaluate([0,1,2])
    assert b.evaluations==2


@pytest.mark.parametrize('seed',range(4))
def test_exact_agrees_bruteforce(seed):
    from core.model import Instance,tour_length
    from algorithms.exact import held_karp,astar
    x=Instance('tiny',np.random.default_rng(seed).random((7,2)))
    expected=min(tour_length(x.dist,[0,*p]) for p in itertools.permutations(range(1,7)))
    for r in [held_karp(x),astar(x,heuristic='zero'),astar(x,heuristic='mst')]:
        assert r.length==pytest.approx(expected)
        assert sorted(r.route)==list(range(7))
    assert astar(x,heuristic='mst').metadata['expanded']<=astar(x,heuristic='zero').metadata['expanded']


def test_local_search_and_sa():
    from core.model import Instance,Budget,valid_route,tour_length
    from algorithms.baselines import nearest_neighbor,two_opt_route,simulated_annealing
    x=Instance('cross',[[0,0],[1,1],[0,1],[1,0]])
    b=Budget(x,100)
    route=two_opt_route(x,[0,1,2,3],b)
    assert valid_route(route,4) and tour_length(x.dist,route)==4
    for r in [nearest_neighbor(x),simulated_annealing(x,max_evals=40)]:
        assert valid_route(r.route,4) and r.evaluations<=40


@pytest.mark.parametrize('solver_name',['sa','2opt'])
def test_deadline_expiring_between_check_and_charge(monkeypatch,solver_name):
    from itertools import count
    import core.model as model
    from algorithms.baselines import simulated_annealing,two_opt
    ticks=count()
    monkeypatch.setattr(model,'perf_counter',lambda:next(ticks)*.001)
    instance=model.Instance('x',np.random.default_rng(14).random((20,2)))
    solve=simulated_annealing if solver_name=='sa' else two_opt
    result=solve(instance,max_evals=100,seconds=.006)
    assert model.valid_route(result.route,20)
    assert result.evaluations<=100
