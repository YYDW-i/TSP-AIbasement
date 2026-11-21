"""Continuous Hopfield dynamics and small-instance tabular Q-learning.

Hopfield stores activity V[city, position]. Its energy uses row/column
constraints, a binary attraction term, the cyclic tour interaction, and the
sigmoid neuron's entropy term. The membrane equation is du/dt = -u-dE0/dV,
V = sigmoid(u/T). An explicit Euler step with energy backtracking integrates
that equation; no generic optimizer or tour-search heuristic is involved.

Q-learning uses (current city, visited bitmask), undiscounted negative edge
rewards, and a masked maximum. The last reward includes the edge back to 0.
Training returns are distinct from the final greedy policy's tour quality.
"""
from time import perf_counter

import numpy as np

from core.model import Budget, Result


def _activity(matrix):
    v = np.asarray(matrix, dtype=float)
    if (v.ndim != 2 or v.shape[0] != v.shape[1] or not len(v)
            or not np.isfinite(v).all() or np.any((v < 0) | (v > 1))):
        raise ValueError("activity must be a finite square matrix in [0, 1]")
    return v


def hopfield_energy_gradient(matrix, dist, penalty=4.0, distance_weight=1.0,
                             binary_weight=None, temperature=.05):
    """Return the continuous Hopfield Lyapunov energy and its dE/dV.

    E0 = p/2 (sum_i (sum_t V_it-1)^2 + sum_t (sum_i V_it-1)^2)
         + b/2 sum_it V_it(1-V_it)
         + d sum_ijt D_ij V_it V_j,t+1.
    E = E0 + T sum_it [V_it log V_it + (1-V_it) log(1-V_it)].
    The distance interaction is cyclic, so at a permutation it equals the
    closed-tour length. Distances supplied here are used without rescaling.
    Endpoint gradients use a numerical logit clamp; interior gradients are
    exact. Symmetric distances are required by this TSP network.
    """
    v = _activity(matrix)
    d = np.asarray(dist, dtype=float)
    if d.shape != v.shape or not np.isfinite(d).all() or not np.allclose(d, d.T):
        raise ValueError("dist must be a finite symmetric activity-sized matrix")
    b = penalty if binary_weight is None else binary_weight
    if (not np.isfinite([penalty, distance_weight, b, temperature]).all()
            or penalty <= 0 or distance_weight < 0 or b < 0 or temperature < 0):
        raise ValueError("invalid Hopfield energy weights")
    row = v.sum(axis=1) - 1
    col = v.sum(axis=0) - 1
    following = np.roll(v, -1, axis=1)
    previous = np.roll(v, 1, axis=1)
    constraint = .5 * penalty * (row @ row + col @ col)
    binary = .5 * b * np.sum(v * (1-v))
    distance = distance_weight * np.sum(v * (d @ following))
    interior = np.clip(v, 1e-15, 1-1e-15)
    # Using the original values as coefficients preserves 0*log(0) = 0.
    entropy = temperature * np.sum(v * np.log(interior)
                                   + (1-v) * np.log1p(-interior))
    gradient = (penalty * (row[:, None] + col[None, :])
                + .5 * b * (1-2*v)
                + distance_weight * (d @ (following+previous))
                + temperature * (np.log(interior)-np.log1p(-interior)))
    return float(constraint+binary+distance+entropy), gradient


def decode_hopfield(matrix, threshold=.5):
    """Inspect thresholded neurons without silently forcing a permutation."""
    v = _activity(matrix)
    if not 0 < threshold < 1:
        raise ValueError("threshold must be in (0, 1)")
    active = v > threshold
    row_counts, col_counts = active.sum(axis=1), active.sum(axis=0)
    valid = bool(np.all(row_counts == 1) and np.all(col_counts == 1))
    return {
        "raw_valid": valid,
        "raw_route": np.argmax(active, axis=0).astype(int).tolist() if valid else None,
        "row_violation": int(np.abs(row_counts-1).sum()),
        "column_violation": int(np.abs(col_counts-1).sum()),
        "active_units": int(active.sum()),
        "raw_argmax_route": np.argmax(v, axis=0).astype(int).tolist(),
    }


def greedy_assignment(matrix):
    """Repair activity by descending neuron strength with unique city/position.

    This deterministic greedy assignment is an explicit decoder repair. It
    does not imply that thresholded network output was a valid tour.
    """
    v = _activity(matrix)
    n = len(v)
    route = [-1] * n
    used = set()
    for flat in np.argsort(-v.ravel(), kind="stable"):
        city, position = divmod(int(flat), n)
        if city not in used and route[position] == -1:
            route[position] = city
            used.add(city)
            if len(used) == n:
                break
    return route


def _time_limit(seconds):
    if seconds is not None and (not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("seconds must be positive and finite")
    return seconds


def _has_time(budget, seconds):
    return seconds is None or budget.elapsed < seconds


def hopfield(instance, seed=0, max_evals=10000, seconds=None, steps=1000,
             penalty=4.0, **params):
    """Integrate a genuine continuous Hopfield city-position network.

    Accepted parameters: binary_weight (default penalty), temperature=.05,
    distance_weight=1, step_size=.2, threshold=.5, initial_activity=None.
    Distance is normalized by max(dist) inside the network only. The final
    returned length always uses instance.dist. Energy/gradient updates are
    separate counters and never counted as full-tour evaluations.

    Wall-time is checked at each neural update/backtrack. Final decoding and
    one objective evaluation are an atomic finishing step, so a very small
    time limit can be exceeded by that step. This is reported explicitly.
    """
    seconds = _time_limit(seconds)
    budget = Budget(instance, max_evals, seconds=None)
    if int(steps) != steps or steps < 0:
        raise ValueError("steps must be a nonnegative integer")
    temperature = float(params.get("temperature", .05))
    step_size = float(params.get("step_size", .2))
    threshold = float(params.get("threshold", .5))
    binary_weight = float(params.get("binary_weight", penalty))
    distance_weight = float(params.get("distance_weight", 1.))
    if (not np.isfinite([temperature, step_size]).all()
            or temperature <= 0 or step_size <= 0 or not 0 < threshold < 1):
        raise ValueError("invalid Hopfield dynamics parameters")
    rng = np.random.default_rng(seed)
    initial = params.get("initial_activity")
    if initial is None:
        v = np.clip(1/instance.n + rng.normal(0, .02, (instance.n, instance.n)),
                    1e-12, 1-1e-12)
    else:
        v = _activity(initial).copy()
        if v.shape != (instance.n, instance.n):
            raise ValueError("initial_activity shape must match city count")
        v = np.clip(v, 1e-12, 1-1e-12)
    scale = float(np.max(instance.dist))
    if scale == 0:
        scale = 1.
    normalized_dist = instance.dist / scale
    weights = dict(penalty=penalty, binary_weight=binary_weight,
                   distance_weight=distance_weight, temperature=temperature)
    energy, gradient = hopfield_energy_gradient(v, normalized_dist, **weights)
    gradient_evaluations = 1
    updates = 0
    line_search_rejections = 0

    def observation(step):
        diagnostic = decode_hopfield(v, threshold)
        continuous_violation = (np.abs(v.sum(axis=0)-1).sum()
                                + np.abs(v.sum(axis=1)-1).sum())
        return dict(step=step, best=None, elapsed=budget.elapsed,
                    evaluations=budget.evaluations, energy=float(energy),
                    violation=float(continuous_violation),
                    raw_valid=diagnostic["raw_valid"],
                    row_violation=diagnostic["row_violation"],
                    column_violation=diagnostic["column_violation"])

    history = [observation(0)]
    for _ in range(int(steps)):
        if not _has_time(budget, seconds):
            break
        # Because u=T*logit(V), -dE/dV equals -u-dE0/dV: the
        # continuous leaky membrane dynamics, not direct tour optimization.
        membrane = temperature * (np.log(v)-np.log1p(-v))
        dt = step_size
        accepted = False
        for _backtrack in range(30):
            if not _has_time(budget, seconds):
                break
            candidate_u = membrane - dt * gradient
            candidate = np.clip(1 / (1 + np.exp(-np.clip(
                candidate_u / temperature, -35, 35))), 1e-12, 1-1e-12)
            next_energy, next_gradient = hopfield_energy_gradient(
                candidate, normalized_dist, **weights)
            gradient_evaluations += 1
            if next_energy <= energy + 1e-12:
                accepted = True
                break
            line_search_rejections += 1
            dt *= .5
        if not accepted:
            break
        change = float(np.max(np.abs(candidate-v)))
        v, energy, gradient = candidate, next_energy, next_gradient
        updates += 1
        history.append(observation(updates))
        if change < 1e-10:
            break

    diagnostics = decode_hopfield(v, threshold)
    repair_applied = not diagnostics["raw_valid"]
    route = greedy_assignment(v) if repair_applied else diagnostics["raw_route"]
    # A single full objective evaluation, after neural dynamics and repair.
    length = budget.evaluate(route)
    history[-1].update(best=length, elapsed=budget.elapsed,
                       evaluations=budget.evaluations)
    metadata = {
        **diagnostics, "repair_applied": repair_applied,
        "raw_length": length if diagnostics["raw_valid"] else None,
        "repaired_route": list(route), "repaired_length": length,
        "energy_updates": updates, "gradient_evaluations": gradient_evaluations,
        "line_search_rejections": line_search_rejections,
        "initial_energy": history[0]["energy"], "final_energy": energy,
        "final_activity": v.tolist(), "distance_scale": scale,
        "penalty": float(penalty), "binary_weight": binary_weight,
        "temperature": temperature, "distance_weight": distance_weight,
        "step_size": step_size, "threshold": threshold,
        "time_budget_exhausted": not _has_time(budget, seconds),
        "time_policy": "check dynamics; final decoding/evaluation is atomic",
        "dynamics": "du/dt=-u-dE0/dV; V=sigmoid(u/T); Euler with energy backtracking",
    }
    return Result(list(route), length, budget.elapsed, budget.evaluations,
                  history, metadata)


def legal_actions(state, n):
    """Return only cities absent from state's visited bitmask."""
    return [city for city in range(n) if not state[1] & (1 << city)]


def transition(dist, state, action, start=0):
    """One masked transition, including return-to-start cost at termination."""
    n = len(dist)
    current, visited = state
    if not 0 <= action < n or visited & (1 << action):
        raise ValueError("action must select an unvisited city")
    new_visited = visited | (1 << action)
    terminal = new_visited == (1 << n)-1
    reward = -float(dist[current, action])
    if terminal:
        reward -= float(dist[action, start])
    return (int(action), int(new_visited)), reward, terminal


def q_update(q, state, action, reward, next_state, terminal, alpha=.2, n=None):
    """Undiscounted tabular TD update with a legal-action maximum only."""
    if n is None:
        n = len(q[state])
    values = q.setdefault(state, np.zeros(n))
    target = float(reward)
    if not terminal:
        following = q.setdefault(next_state, np.zeros(n))
        choices = legal_actions(next_state, n)
        target += max(float(following[a]) for a in choices)
    values[action] += alpha * (target-values[action])


def greedy_policy(q, n, start=0):
    """Evaluate the greedy policy without exploration or parameter updates."""
    route = [int(start)]
    state = (int(start), 1 << start)
    while len(route) < n:
        choices = legal_actions(state, n)
        values = q.get(state)
        # Stable smallest-city tie breaking makes seeded runs reproducible.
        action = (max(choices, key=lambda a: (float(values[a]), -a))
                  if values is not None else choices[0])
        route.append(int(action))
        state = (int(action), state[1] | (1 << action))
    return route


def q_learning(instance, seed=0, max_evals=10000, seconds=None, episodes=2000,
               alpha=.2, decay=.995, **params):
    """Train on this instance, then evaluate one masked greedy closed tour.

    Optional epsilon=1.0 and min_epsilon=.05 control exploration. Gamma is
    deliberately one: each undiscounted episode return is negative full
    closed-tour distance. A completed training tour consumes one objective
    evaluation. One evaluation is always reserved for greedy evaluation.
    Partial episodes at a wall-time boundary retain their TD updates but
    have no complete-tour return and do not consume a tour evaluation.
    """
    seconds = _time_limit(seconds)
    budget = Budget(instance, max_evals, seconds=None)
    if int(episodes) != episodes or episodes < 0:
        raise ValueError("episodes must be a nonnegative integer")
    epsilon = float(params.get("epsilon", 1.))
    min_epsilon = float(params.get("min_epsilon", .05))
    if (not np.isfinite([alpha, decay, epsilon, min_epsilon]).all()
            or not 0 < alpha <= 1 or not 0 < decay <= 1
            or not 0 <= min_epsilon <= epsilon <= 1):
        raise ValueError("invalid Q-learning parameters")
    rng = np.random.default_rng(seed)
    q = {}
    history = []
    completed = attempted = td_updates = 0
    best = float("inf")
    training_start = perf_counter()
    for episode in range(int(episodes)):
        if not budget.available(2) or not _has_time(budget, seconds):
            break
        attempted += 1
        state = (0, 1)
        route = [0]
        episode_return = 0.
        terminal = False
        used_epsilon = epsilon
        while not terminal and _has_time(budget, seconds):
            choices = legal_actions(state, instance.n)
            values = q.setdefault(state, np.zeros(instance.n))
            if rng.random() < epsilon:
                action = int(rng.choice(choices))
            else:
                action = max(choices, key=lambda a: (float(values[a]), -a))
            following, reward, terminal = transition(instance.dist, state, action)
            q_update(q, state, action, reward, following, terminal,
                     alpha=alpha, n=instance.n)
            td_updates += 1
            episode_return += reward
            route.append(action)
            state = following
        if not terminal:
            break
        length = budget.evaluate(route)
        best = min(best, length)
        completed += 1
        history.append(dict(step=episode+1, best=best, elapsed=budget.elapsed,
                            evaluations=budget.evaluations, **{"return": episode_return},
                            training_length=length, epsilon=used_epsilon,
                            success_rate=completed/attempted, phase="training"))
        epsilon = max(min_epsilon, epsilon*decay)
    training_seconds = perf_counter()-training_start
    training_evaluations = budget.evaluations
    evaluation_start = perf_counter()
    route = greedy_policy(q, instance.n)
    length = budget.evaluate(route)
    eval_seconds = perf_counter()-evaluation_start
    history.append(dict(step=completed, best=length, elapsed=budget.elapsed,
                        evaluations=budget.evaluations, phase="evaluation",
                        evaluation_length=length))
    metadata = {
        "completed_episodes": completed, "attempted_episodes": attempted,
        "partial_episodes": attempted-completed,
        "success_rate": completed/attempted if attempted else None,
        "success_definition": "completed legal closed tour, not optimality",
        "state_count": len(q), "td_updates": td_updates,
        "training_seconds": training_seconds, "eval_seconds": eval_seconds,
        "training_evaluations": training_evaluations, "evaluation_evaluations": 1,
        "training_best_length": best if completed else None,
        "evaluation_length": length, "alpha": float(alpha), "decay": float(decay),
        "final_epsilon": epsilon, "min_epsilon": min_epsilon, "discount": 1.,
        "time_budget_exhausted": not _has_time(budget, seconds),
        "time_policy": "check before each training action; final greedy evaluation is atomic",
        "policy_scope": "tabular policy trained and evaluated on the same instance",
    }
    return Result(route, length, budget.elapsed, budget.evaluations, history, metadata)
