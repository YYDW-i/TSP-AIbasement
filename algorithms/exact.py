"""Held–Karp 与带可采纳 MST 下界的 A*，固定起点0。"""
from functools import lru_cache
from heapq import heappush,heappop
from time import perf_counter
import numpy as np
from core.model import Result,tour_length


def held_karp(instance,**params):
    start=perf_counter(); n=instance.n; d=instance.dist
    if n>20: raise ValueError('Held–Karp 限制 n<=20，避免指数内存')
    dp={(1,0):(0.0,-1)}; transitions=0
    for mask in range(1,1<<n,2):
        for last in range(n):
            if (mask,last) not in dp: continue
            g=dp[mask,last][0]
            for nxt in range(1,n):
                if mask>>nxt&1: continue
                key=(mask|1<<nxt,nxt); value=g+d[last,nxt]; transitions+=1
                if value<dp.get(key,(float('inf'),0))[0]: dp[key]=(float(value),last)
    mask=(1<<n)-1
    length,last=min((dp[mask,j][0]+d[j,0],j) for j in range(1,n))
    route=[]
    while last!=-1:
        route.append(last); prev=dp[mask,last][1]; mask^=1<<last; last=prev
    route.reverse()
    return Result(route,float(length),perf_counter()-start,1,metadata={'states':len(dp),'transitions':transitions,'optimal':True})


def astar(instance,heuristic='mst',max_nodes=2000000,**params):
    start=perf_counter(); n=instance.n; d=instance.dist; full=(1<<n)-1
    if heuristic not in ('zero','mst'): raise ValueError('未知启发式')
    @lru_cache(None)
    def mst(mask):
        nodes=[j for j in range(n) if mask>>j&1]
        if len(nodes)<2: return 0.
        used={nodes[0]}; cost=0.
        best={j:float(d[nodes[0],j]) for j in nodes[1:]}
        while best:
            node=min(best,key=best.get); cost+=best.pop(node); used.add(node)
            for j in best: best[j]=min(best[j],float(d[node,j]))
        return cost
    def h(last,mask):
        if heuristic=='zero': return 0.
        left=full^mask
        if not left: return float(d[last,0])
        unvisited=[j for j in range(n) if left>>j&1]
        return mst(left)+min(d[last,j] for j in unvisited)+min(d[j,0] for j in unvisited)
    heap=[(h(0,1),0.,0,1)]; gscore={(1,0):0.}; parent={}; expanded=0; generated=1
    while heap:
        f,g,last,mask=heappop(heap)
        if last==-1:
            state=(full,mask); route=[]
            while state!=(1,0): route.append(state[1]); state=parent[state]
            route.append(0); route.reverse()
            return Result(route,float(g),perf_counter()-start,1,metadata={'expanded':expanded,'generated':generated,'optimal':True})
        if g!=gscore.get((mask,last)): continue
        expanded+=1
        # 完整状态优先级包含闭环边，所以第一次出队即最优。
        if mask==full:
            # 显式闭环终点；零启发式在未付回程边的完整状态不能直接结束。
            goal_cost=g+d[last,0]
            heappush(heap,(float(goal_cost),float(goal_cost),-1,last))
            continue
        if expanded>=max_nodes: raise RuntimeError('A* 节点上限')
        for nxt in range(1,n):
            if mask>>nxt&1: continue
            newmask=mask|1<<nxt; ng=g+d[last,nxt]; key=(newmask,nxt)
            if ng<gscore.get(key,float('inf')):
                gscore[key]=float(ng); parent[key]=(mask,last); generated+=1
                heappush(heap,(float(ng+h(nxt,newmask)),float(ng),nxt,newmask))
    raise RuntimeError('搜索未找到解')
