"""实验用改进封装；2-opt和MMAS均为已有方法，不主张原创性。"""

from algorithms.population import as_aco, ga, pso


def ga_two_opt(instance, seed=0, max_evals=10000, seconds=None, **params):
    """GA + 计费限额2-opt；elitism仍可设为0/1/2以单独消融精英机制。"""
    result = ga(instance, seed, max_evals, seconds, **(params | {"local_search": True}))
    result.metadata["improvement"] = "GA结合预算内2-opt"
    return result


def mmas(instance, seed=0, max_evals=10000, seconds=None, **params):
    """将AS的全蚂蚁沉积替换为历史最优沉积和信息素上下界。"""
    result = as_aco(instance, seed, max_evals, seconds, **(params | {"variant": "MMAS"}))
    result.metadata["improvement"] = "历史最优沉积与信息素上下界"
    return result


def pso_two_opt(instance, seed=0, max_evals=10000, seconds=None, **params):
    """随机键PSO结合预算内2-opt，并把改进路径回写为秩键。"""
    result = pso(instance, seed, max_evals, seconds, **(params | {"local_search": True}))
    result.metadata["improvement"] = "随机键PSO结合预算内2-opt"
    return result
