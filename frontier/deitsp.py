"""官方DEITSP的只读推理适配：原网络与扩散、官方NumPy贪心解码。

不依赖旧版Lightning训练入口，不调用官方默认2-opt。16步会产生17张
候选热图，与官方sample返回值一致。解码后择优，局搜由对比脚本统一施加。
"""
import ast
from functools import lru_cache
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter
import numpy as np
from core.model import Result,valid_route,tour_length

# 必须在进程第一次CUDA矩阵运算之前设置，而不能等到对象构造时才设置。
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1]
PINNED='d6f128b6d94835f6da8eec2a4d55a540af32aeb2'
UPSTREAM_FILES=('tsp_net.py','utils/tsp_diffusion.py','utils/tsp_utils.py')


def verify_upstream(repo):
    repo=Path(repo).resolve()
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    if commit!=PINNED: raise ValueError('官方代码必须固定到已核验提交')
    tree=json.loads((ROOT/'frontier/evidence/tree.json').read_text(encoding='utf-8'))
    hashes={item['path']:item['sha'] for item in tree['tree'] if item['type']=='blob'}
    verified={}
    for relative in UPSTREAM_FILES:
        data=(repo/relative).read_bytes()
        blob=hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()
        if blob!=hashes[relative]: raise ValueError(f'官方源码被改动: {relative}')
        verified[relative]=dict(git_blob=blob,sha256=hashlib.sha256(data).hexdigest())
    return dict(commit=commit,verified_files=verified)


@lru_cache(maxsize=4)
def _numpy_merge(repo):
    """从已核验官方文件取原样函数，绕开模块顶层Linux Cython导入。

    不重写贪心规则，不伪装Cython扩展；独立验证闭环与排列后才能进入统计。
    """
    verify_upstream(repo)
    path=Path(repo)/'utils/tsp_utils.py'
    tree=ast.parse(path.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='numpy_merge')
    namespace={'np':np}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),namespace)
    return namespace['numpy_merge']


def decode_heatmaps(coords,heatmaps,repo):
    coords=np.asarray(coords,dtype=float); maps=np.asarray(heatmaps,dtype=float)
    if maps.ndim==2: maps=maps[None]
    n=len(coords)
    if (coords.shape!=(n,2) or n<3 or maps.ndim!=3 or maps.shape[1:]!=(n,n)
            or not np.isfinite(coords).all() or not np.isfinite(maps).all() or np.any(maps<0)):
        raise ValueError('坐标/热图尺寸或数值无效')
    merge=_numpy_merge(str(Path(repo).resolve()))
    routes=[]; counts=[]
    for heat in maps:
        # 同官方merge_tours，先双向相加；对角除零由官方算法跳过自环。
        with np.errstate(divide='ignore',invalid='ignore'):
            adj,count=merge(coords,heat+heat.T)
        route=[0]
        while len(route)<n+1:
            candidates=np.flatnonzero(adj[route[-1]])
            if len(route)>1: candidates=candidates[candidates!=route[-2]]
            if not len(candidates): raise RuntimeError('官方贪心解码未形成闭环')
            route.append(int(candidates.max()))
        if route[-1]!=route[0] or not valid_route(route[:-1],n):
            raise RuntimeError('官方解码输出不是合法闭环')
        routes.append(route[:-1]); counts.append(int(count))
    return routes,counts


def checkpoint_model_state(checkpoint):
    state=checkpoint.get('state_dict')
    if not isinstance(state,dict) or not state or any(not k.startswith('model.') for k in state):
        raise ValueError('checkpoint不是官方TSPModel的完整网络参数')
    return {k[len('model.'):]:v for k,v in state.items()}


def model_dimensions(state):
    try:
        hidden=int(state['node_embed.weight'].shape[0])
        layers=max(int(k.split('.')[1]) for k in state if k.startswith('layers.'))+1
        out=int(state['out.2.weight'].shape[0])
    except (KeyError,ValueError,IndexError) as exc:
        raise ValueError('无法从官方权重辨认网络结构') from exc
    if out!=2 or hidden%32: raise ValueError('不是期望的二分类TSP边网络')
    return layers,hidden,out


def _module(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


class DEITSPSolver:
    def __init__(self,repo,checkpoint,device='cuda'):
        started=perf_counter()
        import torch
        self.torch=torch; self.repo=Path(repo).resolve(); self.checkpoint=Path(checkpoint).resolve()
        self.upstream=verify_upstream(self.repo)
        self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available():
            raise RuntimeError('请求CUDA但当前Torch没有可用CUDA设备')
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.use_deterministic_algorithms(True)
        # 只用受限weights_only加载，不执行旧Lightning训练对象。
        loaded=torch.load(str(self.checkpoint),map_location='cpu',weights_only=True)
        state=checkpoint_model_state(loaded)
        layers,hidden,out=model_dimensions(state)
        net=_module(self.repo/'tsp_net.py','deitsp_verified_network')
        diff=_module(self.repo/'utils/tsp_diffusion.py','deitsp_verified_diffusion')
        self.model=net.TmEncoder(n_layers=layers,hidden_dim=hidden,out_channels=out)
        self.model.load_state_dict(state,strict=True)
        self.model.to(self.device).eval()
        self.diffusion=diff.CategoricalDiffusion(T=1000,schedule='linear')
        self._sync()
        self.load_seconds=perf_counter()-started
        self.metadata=dict(upstream=self.upstream,checkpoint_sha256=hashlib.sha256(self.checkpoint.read_bytes()).hexdigest(),
            checkpoint_bytes=self.checkpoint.stat().st_size,torch=torch.__version__,numpy=np.__version__,
            cuda_build=torch.version.cuda,device=str(self.device),device_name=torch.cuda.get_device_name(self.device) if self.device.type=='cuda' else 'CPU',
            layers=layers,hidden_dim=hidden,out_channels=out,parameters=sum(p.numel() for p in self.model.parameters()),
            load_seconds=self.load_seconds,diffusion_steps=1000,diffusion_schedule='linear',
            training_executed=False,checkpoint_loaded_strict=True,decoder='official numpy_merge; no built-in 2-opt',
            adaptation='standalone official TmEncoder+CategoricalDiffusion; bypass Lightning trainer and native Cython import')

    def _sync(self):
        if self.device.type=='cuda': self.torch.cuda.synchronize(self.device)

    def solve(self,instance,seed=0,steps=16):
        if instance.distance_rule!='EXACT_2D': raise ValueError('小规模前沿对比限定实数欧氏坐标，不混用TSPLIB取整')
        if steps<1 or int(steps)!=steps: raise ValueError('推理步数必须为正整数')
        torch=self.torch
        self._sync(); start=perf_counter()
        torch.manual_seed(int(seed)); np.random.seed(int(seed))
        if self.device.type=='cuda': torch.cuda.manual_seed_all(int(seed))
        points=torch.as_tensor(instance.coords,dtype=torch.float32,device=self.device).unsqueeze(0)
        xt=(torch.randn((1,instance.n,instance.n),device=self.device)>0).long()
        self._sync(); t0=perf_counter(); input_seconds=t0-start
        with torch.inference_mode():
            maps=self.diffusion.sample(self.model,xt,points,inference_step=int(steps)+1,
                inference_schedule='pow',device=self.device)
        self._sync(); t1=perf_counter()
        heatmaps=maps.float().cpu().numpy()+1e-6
        routes,counts=decode_heatmaps(instance.coords,heatmaps,self.repo)
        values=[tour_length(instance.dist,r) for r in routes]; best=int(np.argmin(values))
        finished=perf_counter()
        metadata=dict(input_seconds=input_seconds,inference_seconds=t1-t0,decode_seconds=finished-t1,
            candidate_count=len(routes),candidate_lengths=values,chosen_candidate=best,
            merge_iterations=counts,neural_steps=int(steps),neural_forward_calls=int(steps),
            device=str(self.device),checkpoint_sha256=self.metadata['checkpoint_sha256'],local_search_applied=False,
            inference_executed=True,checkpoint_loaded=True,trained_model=True,
            semantics='all intermediate predictions plus final denoised map, exactly as official sample returns')
        return Result(routes[best],values[best],finished-start,len(routes),metadata=metadata)


def decode_without_model(instance,repo):
    start=perf_counter()
    routes,counts=decode_heatmaps(instance.coords,np.ones((1,instance.n,instance.n)),repo)
    length=tour_length(instance.dist,routes[0]); elapsed=perf_counter()-start
    return Result(routes[0],length,elapsed,1,metadata=dict(candidate_count=1,decode_seconds=elapsed,
        learned_heatmap=False,decoder='same official numpy_merge, constant heatmap; distance prior only',merge_iterations=counts))
