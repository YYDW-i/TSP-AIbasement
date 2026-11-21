"""排列 GA、经典 Ant System / MMAS 和随机键 PSO。

这些是已有机制的可复现实验实现，不作为原创算法。所有完整目标评价及
2-opt 候选增量均共享 Budget；2-opt 后的长度重算仅校验已付费接受的交换。
"""

from numbers import Integral

import numpy as np

from algorithms.baselines import two_opt_route
from core.model import Budget, Result, tour_length


def _parameters(params, defaults):
    unknown = set(params) - set(defaults)
    if unknown:
        raise TypeError(f"未知参数: {', '.join(sorted(unknown))}")
    return defaults | params


def _integer(name, value, minimum):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} 必须是 >= {minimum} 的整数")
    return int(value)


def _finite(name, value, minimum=0.0, maximum=None, strict=False):
    value = float(value)
    if (not np.isfinite(value) or value < minimum or (strict and value == minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f"{name} 超出合法范围")
    return value


def ordered_crossover(parent1, parent2, rng, cuts=None):
    """OX：保留父本一半开片段，从右切点按父本二循环顺序填充其余城市。"""
    n = len(parent1)
    if len(parent2) != n or len(set(parent1)) != n or set(parent1) != set(parent2):
        raise ValueError("OX 的双亲必须是同一城市集合的排列")
    if n < 2:
        return list(parent1)
    if cuts is None:
        left, right = sorted(rng.choice(n + 1, 2, replace=False).tolist())
    else:
        left, right = cuts
        if not 0 <= left < right <= n:
            raise ValueError("OX 切点必须满足 0 <= left < right <= n")
    child = [None] * n
    child[left:right] = parent1[left:right]
    copied = set(parent1[left:right])
    empty = list(range(right, n)) + list(range(left))
    remaining = [parent2[i % n] for i in range(right, right + n)
                 if parent2[i % n] not in copied]
    for index, city in zip(empty, remaining):
        child[index] = city
    return child


class _LocalBudget:
    """主预算的限额视图，使一次局部搜索不会独占全部群体计算预算。"""

    def __init__(self, parent, allowance):
        self.parent = parent
        self.allowance = allowance
        self.used = 0

    def available(self, k=1):
        return self.used + k <= self.allowance and self.parent.available(k)

    def charge(self, k=1):
        if not self.available(k):
            raise RuntimeError("局部搜索预算耗尽")
        self.parent.charge(k)
        self.used += k


class _Run:
    def __init__(self, instance, seed, max_evals, seconds, local_search, ls_max_evals):
        self.instance = instance
        self.rng = np.random.default_rng(seed)
        self.budget = Budget(instance, max_evals, seconds)
        self.local_search = bool(local_search)
        self.ls_max_evals = _integer("ls_max_evals", ls_max_evals, 0)
        self.best_route = None
        self.best = float("inf")
        self.objective_evaluations = 0
        self.local_search_evaluations = 0
        self.history = []

    def evaluate(self, route):
        route = list(route)
        # 首次完整评价由公共 Budget 的初始化原子操作语义保证可执行。
        if self.best_route is not None and not self.budget.available():
            return None
        try:
            value = self.budget.evaluate(route)
        except RuntimeError:
            if self.best_route is None:
                raise
            return None  # 时间可能在 available 与 charge 之间耗尽。
        self.objective_evaluations += 1
        if self.local_search and self.ls_max_evals and self.budget.available():
            local = _LocalBudget(self.budget, self.ls_max_evals)
            try:
                improved = two_opt_route(self.instance, route, local)
            except RuntimeError:
                # charge 尚未成功的候选不执行；保留已评价的原路径。
                improved = route
            self.local_search_evaluations += local.used
            route = improved
            value = tour_length(self.instance.dist, route)
        if value < self.best:
            self.best, self.best_route = value, route[:]
        return route, value

    def log(self, step, **extra):
        self.history.append(dict(step=step, best=self.best,
                                 elapsed=self.budget.elapsed,
                                 evaluations=self.budget.evaluations, **extra))

    def result(self, **metadata):
        metadata.update(local_search=self.local_search,
                        ls_max_evals=self.ls_max_evals,
                        objective_evaluations=self.objective_evaluations,
                        local_search_evaluations=self.local_search_evaluations,
                        budget_unit="完整目标或一个2-opt增量候选")
        return Result(self.best_route, self.best, self.budget.elapsed,
                      self.budget.evaluations, self.history, metadata)


def _edges(route):
    return {tuple(sorted((route[i], route[(i + 1) % len(route)])))
            for i in range(len(route))}


def _population_diagnostics(routes, values, best_route):
    # 平均边距离对旋转/反向排列不敏感：克隆种群为0，边完全不相交为1。
    reference = _edges(best_route)
    diversity = float(np.mean([1 - len(_edges(r) & reference) / len(reference)
                               for r in routes]))
    return dict(mean=float(np.mean(values)), diversity=diversity)


def ga(instance, seed=0, max_evals=10000, seconds=None, **params):
    """排列遗传算法：锦标赛选择 + OX + 两点互换 + 可设0/1/2个精英。

    population=30, generations=1000, crossover_rate=.9, mutation_rate=.2,
    tournament=3, elitism=1；local_search=False，开启时每个个体最多检查
    ls_max_evals=n 个2-opt候选。达到代数或任一预算即停，末代允许不足额。
    """
    p = _parameters(params, dict(population=30, generations=1000, crossover_rate=.9,
                                mutation_rate=.2, tournament=3, elitism=1,
                                local_search=False, ls_max_evals=instance.n))
    size = _integer("population", p["population"], 2)
    generations = _integer("generations", p["generations"], 0)
    elites = _integer("elitism", p["elitism"], 0)
    if elites not in (0, 1, 2) or elites >= size:
        raise ValueError("elitism 应为0/1/2，且小于 population")
    tournament = _integer("tournament", p["tournament"], 1)
    crossover = _finite("crossover_rate", p["crossover_rate"], maximum=1)
    mutation = _finite("mutation_rate", p["mutation_rate"], maximum=1)
    run = _Run(instance, seed, max_evals, seconds, p["local_search"], p["ls_max_evals"])
    routes, values = [], []
    for _ in range(size):
        candidate = run.evaluate(run.rng.permutation(instance.n).tolist())
        if candidate is None:
            break
        route, value = candidate
        routes.append(route)
        values.append(value)
    run.log(0, **_population_diagnostics(routes, values, run.best_route))

    def select():
        indices = run.rng.integers(0, len(routes), size=tournament)
        return routes[min(indices, key=lambda i: values[i])]

    for generation in range(1, generations + 1):
        if not run.budget.available():
            break
        ordering = np.argsort(values, kind="stable")
        keep = min(elites, len(routes), size - 1)
        children = [routes[int(i)][:] for i in ordering[:keep]]
        child_values = [values[int(i)] for i in ordering[:keep]]
        while len(children) < size and run.budget.available():
            first, second = select(), select()
            child = (ordered_crossover(first, second, run.rng)
                     if run.rng.random() < crossover else first[:])
            if instance.n > 1 and run.rng.random() < mutation:
                a, b = run.rng.choice(instance.n, 2, replace=False)
                child[a], child[b] = child[b], child[a]
            candidate = run.evaluate(child)
            if candidate is None:
                break
            route, value = candidate
            children.append(route)
            child_values.append(value)
        if children:
            routes, values = children, child_values
        run.log(generation, **_population_diagnostics(routes, values, run.best_route))
    return run.result(algorithm="GA", population=size, generations=generations,
                      elitism=elites, tournament=tournament, mutation_rate=mutation,
                      crossover_rate=crossover, diversity="相对历史最优路径的平均边距离")


def _ant_route(instance, log_weights, rng):
    n = instance.n
    route = [int(rng.integers(n))]
    remaining = np.ones(n, dtype=bool)
    remaining[route[0]] = False
    entropies = []
    for _ in range(n - 1):
        options = np.flatnonzero(remaining)
        # 每代吸引度固定，只抽取当前未访问城市；对数域平移避免数值溢出。
        selected = log_weights[route[-1], options]
        weights = np.exp(selected - np.max(selected))
        cumulative = np.cumsum(weights)
        probabilities = weights / cumulative[-1]
        if len(options) > 1:
            positive = probabilities[probabilities > 0]
            entropies.append(float(-np.sum(positive * np.log(positive)) / np.log(len(options))))
        # 逆CDF和加权choice同分布；固定种子在本实现内部可重复。
        index = int(np.searchsorted(cumulative, rng.random() * cumulative[-1], side="right"))
        city = int(options[min(index, len(options) - 1)])
        route.append(city)
        remaining[city] = False
    return route, float(np.mean(entropies)) if entropies else 0.0


def _deposit(pheromone, route, amount):
    cities = np.asarray(route)
    following = np.roll(cities, -1)
    np.add.at(pheromone, (cities, following), amount)
    np.add.at(pheromone, (following, cities), amount)


def as_aco(instance, seed=0, max_evals=10000, seconds=None, **params):
    """AS全蚂蚁沉积；variant='MMAS' 改为历史最优蚂蚁沉积和上下界截断。

    ants=20, iterations=1000, alpha=1, beta=2, rho=.5, q=1, tau0=1。
    MMAS上界 q/(rho*Lbest)，下界 tau_min_ratio*上界（默认1/(2n)）。
    entropy 为实际选城分布的平均归一化熵；local_search/ls_max_evals同GA。
    """
    p = _parameters(params, dict(ants=20, iterations=1000, alpha=1., beta=2., rho=.5,
                                q=1., tau0=1., variant="AS", tau_min_ratio=1 / (2 * instance.n),
                                local_search=False, ls_max_evals=instance.n))
    ants = _integer("ants", p["ants"], 1)
    iterations = _integer("iterations", p["iterations"], 0)
    alpha, beta = (_finite(key, p[key]) for key in ("alpha", "beta"))
    rho = _finite("rho", p["rho"], maximum=1, strict=True)
    q, tau0 = (_finite(key, p[key], strict=True) for key in ("q", "tau0"))
    ratio = _finite("tau_min_ratio", p["tau_min_ratio"], maximum=1, strict=True)
    variant = str(p["variant"]).upper()
    if variant not in ("AS", "MMAS"):
        raise ValueError("variant 应为 AS 或 MMAS")
    run = _Run(instance, seed, max_evals, seconds, p["local_search"], p["ls_max_evals"])
    run.evaluate(run.rng.permutation(instance.n).tolist())
    pheromone = np.full((instance.n, instance.n), tau0)
    np.fill_diagonal(pheromone, 0.)
    run.log(0, entropy=1.0)
    tau_min = tau_max = None
    log_heuristic = -beta * np.log(np.maximum(instance.dist, 1e-12))
    for iteration in range(1, iterations + 1):
        if not run.budget.available():
            break
        log_weights = alpha * np.log(np.maximum(pheromone, 1e-300)) + log_heuristic
        tours, lengths, entropies = [], [], []
        for _ in range(ants):
            if not run.budget.available():
                break
            route, entropy = _ant_route(instance, log_weights, run.rng)
            candidate = run.evaluate(route)
            if candidate is None:
                break
            route, value = candidate
            tours.append(route)
            lengths.append(value)
            entropies.append(entropy)
        if not tours:
            break
        pheromone *= 1 - rho
        if variant == "AS":
            for route, value in zip(tours, lengths):
                _deposit(pheromone, route, q / max(value, 1e-12))
        else:
            _deposit(pheromone, run.best_route, q / max(run.best, 1e-12))
            tau_max = q / (rho * max(run.best, 1e-12))
            tau_min = ratio * tau_max
            np.clip(pheromone, tau_min, tau_max, out=pheromone)
        np.fill_diagonal(pheromone, 0.)
        run.log(iteration, entropy=float(np.mean(entropies)), mean=float(np.mean(lengths)))
    off_diagonal = pheromone[~np.eye(instance.n, dtype=bool)]
    return run.result(algorithm=variant, variant=variant, ants=ants, iterations=iterations,
                      alpha=alpha, beta=beta, rho=rho, q=q, tau0=tau0,
                      tau_min_ratio=ratio,
                      tau_min=tau_min, tau_max=tau_max,
                      pheromone_min=float(off_diagonal.min()),
                      pheromone_max=float(off_diagonal.max()),
                      entropy="选城概率的平均归一化熵")


def pso(instance, seed=0, max_evals=10000, seconds=None, **params):
    """随机键PSO：argsort把连续位置解码为合法排列，适应度为闭环路径长。

    particles=30, iterations=1000, inertia=.7, cognitive=1.5, social=1.5,
    vmax=.5；速度限幅、位置截断至[0,1]，稳定排序处理并列键。
    开启2-opt后将改进路径重新编码为秩键，确保个体最优位置与路径一致。
    """
    p = _parameters(params, dict(particles=30, iterations=1000, inertia=.7,
                                cognitive=1.5, social=1.5, vmax=.5,
                                local_search=False, ls_max_evals=instance.n))
    size = _integer("particles", p["particles"], 1)
    iterations = _integer("iterations", p["iterations"], 0)
    inertia = _finite("inertia", p["inertia"], maximum=1)
    cognitive, social = (_finite(key, p[key]) for key in ("cognitive", "social"))
    vmax = _finite("vmax", p["vmax"], strict=True)
    run = _Run(instance, seed, max_evals, seconds, p["local_search"], p["ls_max_evals"])
    positions, velocities, routes, values = [], [], [], []

    def encode(route):
        keys = np.empty(instance.n)
        keys[route] = np.arange(instance.n) / instance.n
        return keys

    for _ in range(size):
        keys = run.rng.random(instance.n)
        velocity = run.rng.uniform(-vmax, vmax, instance.n)
        candidate = run.evaluate(np.argsort(keys, kind="stable").tolist())
        if candidate is None:
            break
        route, value = candidate
        positions.append(encode(route) if run.local_search else keys)
        velocities.append(velocity)
        routes.append(route)
        values.append(value)
    positions, velocities = np.asarray(positions), np.asarray(velocities)
    personal_positions = positions.copy()
    personal_values = np.asarray(values).copy()
    global_keys = personal_positions[int(np.argmin(personal_values))].copy()
    global_value = float(np.min(personal_values))
    run.log(0, **_population_diagnostics(routes, values, run.best_route))
    for iteration in range(1, iterations + 1):
        if not run.budget.available():
            break
        for index in range(len(positions)):
            if not run.budget.available():
                break
            velocity = (inertia * velocities[index]
                        + cognitive * run.rng.random(instance.n) * (personal_positions[index] - positions[index])
                        + social * run.rng.random(instance.n) * (global_keys - positions[index]))
            velocity = np.clip(velocity, -vmax, vmax)
            keys = np.clip(positions[index] + velocity, 0., 1.)
            candidate = run.evaluate(np.argsort(keys, kind="stable").tolist())
            if candidate is None:
                break
            route, value = candidate
            positions[index] = encode(route) if run.local_search else keys
            velocities[index] = velocity
            routes[index], values[index] = route, value
            if value < personal_values[index]:
                personal_values[index] = value
                personal_positions[index] = positions[index].copy()
            if value < global_value:
                global_value, global_keys = value, positions[index].copy()
        run.log(iteration, **_population_diagnostics(routes, values, run.best_route))
    return run.result(algorithm="random-key PSO", particles=size, iterations=iterations,
                      inertia=inertia, cognitive=cognitive, social=social, vmax=vmax,
                      encoding="稳定argsort随机键")
