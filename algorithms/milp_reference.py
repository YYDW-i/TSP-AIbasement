"""Exact symmetric TSP reference: HiGHS MILP and iterated subtour cuts.

No exponential Held--Karp table is constructed. A certificate is returned only
when HiGHS reports status 0, its MIP gap meets the requested tolerance, and the
integer edge solution is one independently validated Hamiltonian cycle.
"""
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix

from core.model import Result, tour_length, valid_route


class ExactReferenceError(RuntimeError):
    """An attempted reference is not a certified optimum; inspect metadata."""

    def __init__(self, message, metadata):
        super().__init__(message)
        self.metadata = metadata


def milp_reference(instance, *, time_limit=120.0, mip_gap_tol=1e-8):
    """Return a certified Result or raise ExactReferenceError (never a fallback).

    ``time_limit`` applies across all solve/cut iterations, rather than being
    reset after every subtour. The gap is a relative HiGHS MIP gap.
    """
    if time_limit is not None and (not np.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time_limit must be positive or None")
    if not np.isfinite(mip_gap_tol) or not 0 <= mip_gap_tol < 1:
        raise ValueError("mip_gap_tol must be finite and in [0, 1)")
    start = perf_counter()
    n = instance.n
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    cost = np.asarray([instance.dist[i, j] for i, j in edges])
    degree = lil_matrix((n, len(edges)), dtype=float)
    for k, (i, j) in enumerate(edges):
        degree[i, k] = degree[j, k] = 1.
    constraints = [LinearConstraint(degree.tocsc(), 2., 2.)]
    cuts = set()
    calls = 0
    last = None

    def failure(message):
        gap = getattr(last, "mip_gap", None)
        bound = getattr(last, "mip_dual_bound", None)
        return ExactReferenceError(message, dict(
            optimal=False, solver="scipy.optimize.milp/HiGHS",
            status=getattr(last, "status", None), mip_gap=gap, bound=bound,
            ncuts=len(cuts), solver_calls=calls, elapsed=perf_counter() - start,
            termination=message, solver_message=getattr(last, "message", None)))

    while True:
        remaining = None if time_limit is None else time_limit - (perf_counter() - start)
        if remaining is not None and remaining <= 0:
            raise failure("global time limit before optimal tour certificate")
        options = dict(mip_rel_gap=float(mip_gap_tol), presolve=True, disp=False)
        if remaining is not None:
            options["time_limit"] = remaining
        calls += 1
        last = milp(c=cost, integrality=np.ones(len(edges)),
                    bounds=Bounds(0., 1.), constraints=constraints, options=options)
        gap = getattr(last, "mip_gap", None)
        if (last.status != 0 or gap is None or not np.isfinite(gap)
                or gap > mip_gap_tol):
            raise failure("nonoptimal MILP status or uncertified MIP gap")
        x = getattr(last, "x", None)
        if (x is None or len(x) != len(edges) or not np.isfinite(x).all()
                or np.max(np.abs(x - np.round(x))) > 1e-5
                or np.min(x) < -1e-5 or np.max(x) > 1 + 1e-5):
            raise failure("invalid integer edge solution")
        adjacency = [[] for _ in range(n)]
        for chosen, (i, j) in zip(x > .5, edges):
            if chosen:
                adjacency[i].append(j)
                adjacency[j].append(i)
        if any(len(neighbors) != 2 for neighbors in adjacency):
            raise failure("invalid degree in integer edge solution")
        unseen = set(range(n))
        components = []
        while unseen:
            stack = [min(unseen)]
            component = set()
            while stack:
                node = stack.pop()
                if node in component:
                    continue
                component.add(node)
                unseen.discard(node)
                stack.extend(j for j in adjacency[node] if j not in component)
            components.append(frozenset(component))
        if len(components) == 1:
            route, previous, current = [0], 0, min(adjacency[0])
            while current != 0 and len(route) <= n:
                route.append(current)
                following = next(j for j in adjacency[current] if j != previous)
                previous, current = current, following
            if current != 0 or not valid_route(route, n):
                raise failure("invalid Hamiltonian tour reconstructed from edges")
            length = tour_length(instance.dist, route)
            bound = getattr(last, "mip_dual_bound", None)
            tolerance = max(1e-7, abs(length) * max(mip_gap_tol, 1e-8))
            if (bound is None or not np.isfinite(bound)
                    or not np.isfinite(last.fun)
                    or abs(last.fun - length) > tolerance
                    or bound > length + tolerance):
                raise failure("inconsistent objective or dual bound certificate")
            return Result(route, length, perf_counter() - start, 1, metadata=dict(
                optimal=True, solver="scipy.optimize.milp/HiGHS", status=0,
                bound=float(bound), mip_gap=float(gap), ncuts=len(cuts),
                solver_calls=calls, mip_gap_tol=float(mip_gap_tol),
                termination="optimal", solver_message=str(last.message)))
        new = [component for component in components if component not in cuts]
        if not new:
            raise failure("subtour cut stalled without Hamiltonian certificate")
        matrix = lil_matrix((len(new), len(edges)), dtype=float)
        for row, component in enumerate(new):
            for k, (i, j) in enumerate(edges):
                if i in component and j in component:
                    matrix[row, k] = 1.
        constraints.append(LinearConstraint(matrix.tocsc(), -np.inf,
                                            [len(component) - 1 for component in new]))
        cuts.update(new)
