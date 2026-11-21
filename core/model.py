"""路径内部用 n 个不重复城市表示，最后一条回起点边由评价器加入。"""
from dataclasses import dataclass, field
from time import perf_counter
import numpy as np


def valid_route(route, n):
    return len(route) == n and all(isinstance(v, (int,np.integer)) for v in route) and set(route) == set(range(n))


def tour_length(dist, route):
    a=np.asarray(route,dtype=int)
    if not valid_route(route,len(dist)):
        raise ValueError('路径必须是全部城市的排列，闭环边隐式计入')
    return float(dist[a,np.roll(a,-1)].sum())


@dataclass
class Instance:
    name: str
    coords: object
    distance_rule: str = 'EXACT_2D'
    known_opt: float | None = None
    source: str = 'generated'

    def __post_init__(self):
        self.coords=np.asarray(self.coords,dtype=float)
        if self.coords.ndim!=2 or self.coords.shape[1]!=2 or len(self.coords)<3 or not np.isfinite(self.coords).all():
            raise ValueError('至少三个有限二维坐标')
        self.n=len(self.coords)
        d=np.linalg.norm(self.coords[:,None,:]-self.coords[None,:,:],axis=2)
        if self.distance_rule=='EUC_2D': d=np.floor(d+0.5)
        elif self.distance_rule!='EXACT_2D': raise ValueError('不支持的距离规则')
        self.dist=d


@dataclass
class Result:
    route: list
    length: float
    elapsed: float
    evaluations: int
    history: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class Budget:
    """完整路径评价或一个 2-opt 增量候选各计一次，非等价 FLOP 成本。"""
    def __init__(self,instance,max_evals=10000,seconds=None):
        if max_evals<1 or (seconds is not None and seconds<=0): raise ValueError('预算必须为正')
        self.instance=instance
        self.max_evals=int(max_evals)
        self.seconds=seconds
        self.evaluations=0
        self.start=perf_counter()

    @property
    def elapsed(self): return perf_counter()-self.start

    def available(self,k=1):
        # 首次初始化评价视为原子工作，极短时限也能交付一个已计费合法解。
        return self.evaluations+k<=self.max_evals and (self.evaluations==0 or self.seconds is None or self.elapsed<self.seconds)

    def charge(self,k=1):
        if not self.available(k): raise RuntimeError('预算耗尽')
        self.evaluations+=k

    def evaluate(self,route):
        self.charge()
        return tour_length(self.instance.dist,route)


def load_tsplib(path,known_opt=None):
    from pathlib import Path
    lines=Path(path).read_text(encoding='utf-8').splitlines()
    rule=None; coords=[]; active=False
    for line in lines:
        if line.startswith('EDGE_WEIGHT_TYPE'): rule=line.split(':')[-1].strip()
        if line.strip()=='NODE_COORD_SECTION': active=True; continue
        if line.strip()=='EOF': break
        if active:
            fields=line.split()
            if len(fields)>=3: coords.append([float(fields[1]),float(fields[2])])
    if rule!='EUC_2D': raise ValueError('当前仅实现 EUC_2D TSPLIB')
    return Instance(Path(path).stem,coords,rule,known_opt,str(path))
