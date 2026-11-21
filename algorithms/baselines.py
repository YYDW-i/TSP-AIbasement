import math
import numpy as np
from core.model import Budget,Result,tour_length


def nn_route(instance,start=0):
    route=[start]; remaining=set(range(instance.n))-{start}
    while remaining:
        city=min(remaining,key=lambda j:(instance.dist[route[-1],j],j))
        route.append(city); remaining.remove(city)
    return route


def nearest_neighbor(instance,seed=0,max_evals=10000,seconds=None,**params):
    b=Budget(instance,max_evals,seconds)
    route=nn_route(instance)
    length=b.evaluate(route)
    return Result(route,length,b.elapsed,b.evaluations)


def two_opt_route(instance,route,budget):
    """首改进 2-opt；仅在成功预算检查后计算候选增量，保留城市0位置。"""
    route=list(route); n=instance.n; d=instance.dist
    changed=True
    while changed and budget.available():
        changed=False
        for i in range(1,n-1):
            for j in range(i+1,n):
                if not budget.available(): return route
                try: budget.charge()
                except RuntimeError: return route
                a,c=route[i-1],route[j]; bb,dd=route[i],route[(j+1)%n]
                delta=d[a,c]+d[bb,dd]-d[a,bb]-d[c,dd]
                if delta < -1e-10:
                    route[i:j+1]=reversed(route[i:j+1]); changed=True; break
            if changed: break
    return route


def two_opt(instance,seed=0,max_evals=10000,seconds=None,**params):
    b=Budget(instance,max_evals,seconds); route=nn_route(instance); initial=b.evaluate(route)
    route=two_opt_route(instance,route,b)
    # 已知目标通过每个增量维护的等价结果；最终校验重算不作为搜索评价。
    length=tour_length(instance.dist,route)
    return Result(route,length,b.elapsed,b.evaluations,metadata={'initial_length':initial})


def simulated_annealing(instance,seed=0,max_evals=10000,seconds=None,temperature=0.1,cooling=0.998,**params):
    rng=np.random.default_rng(seed); b=Budget(instance,max_evals,seconds)
    route=nn_route(instance); current=b.evaluate(route); best=current; best_route=route[:]
    scale=max(float(instance.dist.mean()),1e-12); temp=temperature*scale; history=[]; step=0
    while b.available():
        i,j=sorted(rng.choice(instance.n,2,replace=False)); candidate=route[:]
        candidate[i:j+1]=reversed(candidate[i:j+1])
        try: value=b.evaluate(candidate)
        except RuntimeError: break
        if value<current or rng.random()<math.exp(min(0,(current-value)/max(temp,1e-15))):
            route,current=candidate,value
        if current<best: best,best_route=current,route[:]
        step+=1; temp*=cooling
        if step%20==0: history.append(dict(step=step,best=best,elapsed=b.elapsed,evaluations=b.evaluations))
    return Result(best_route,best,b.elapsed,b.evaluations,history)
