"""python -m experiments.run quick|full|report。每次独立结果 JSONL 即时落盘。"""
import argparse
from dataclasses import asdict
import hashlib
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback
import numpy as np
from core.model import Instance,load_tsplib,valid_route,tour_length
from algorithms.baselines import nearest_neighbor,two_opt,simulated_annealing
from algorithms.exact import held_karp,astar

ROOT=Path(__file__).resolve().parents[1]


def make_instances(include_standard=True):
    instances={}
    for n in [6,8,10,12,20,50,100]:
        for split,seed in [('test',20261121+n),('tune',20260000+n)]:
            name=f'{split}{n}'
            x=Instance(name,np.random.default_rng(seed).random((n,2)),source=f'PCG64 seed={seed}; uniform[0,1)^2')
            if n<=12: x.known_opt=held_karp(x).length
            instances[name]=x
    if include_standard:
        for name,opt in [('eil51',426),('berlin52',7542),('kroA100',21282)]:
            instances[name]=load_tsplib(ROOT/'data'/f'{name}.tsp',opt)
    return instances


def build_jobs(instances,mode='full',config=None):
    full=mode=='full'
    config=config or {}
    repeats=config.get('repeats',20 if full else 2)
    cap=config.get('eval_budget',2000 if full else 300)
    seconds=config.get('time_budget',0.2 if full else 0.04)
    jobs=[]
    def add(group,name,alg,seed=0,params=None,**kw):
        jobs.append(dict(group=group,instance=name,algorithm=alg,seed=seed,params=params or {},max_evals=kw.get('max_evals',cap),seconds=kw.get('seconds')))
    configs=[('NN',{}),('2opt',{}),('SA',{}),('GA',{'elitism':0}),('GA_E',{'elitism':2}),('GA_L',{'elitism':0,'local_search':True}),('GA_EL',{'elitism':2,'local_search':True}),('AS',{}),('MMAS',{'variant':'MMAS'}),('AS_L',{'local_search':True}),('MMAS_L',{'variant':'MMAS','local_search':True}),('PSO',{})]
    names=['test20','test50','test100']+[x for x in ['eil51','berlin52','kroA100'] if x in instances]
    if not full: names=['test20']
    for name in names:
        for alg,p in configs:
            count=1 if alg in ('NN','2opt') else repeats
            for seed in range(count): add('main_eval',name,alg,seed,p)
            if alg not in ('NN','2opt'):
                for seed in range(repeats): add('main_time',name,alg,seed,p,max_evals=1000000,seconds=seconds)
    for n in [6,8,10,12]:
        name=f'test{n}'
        for alg in ['HK','A0','AMST']: add('exact',name,alg)
    for n in [6,8,10]:
        for seed in range(10 if full else 2):
            add('neural',f'test{n}','Hopfield',seed,{'steps':1200,'penalty':4.0})
            add('neural',f'test{n}','Q',seed,{'episodes':5000 if full else 200,'alpha':0.2,'decay':0.999},max_evals=5001 if full else 201)
    sensitivity=[('GA','mutation_rate',[0.05,0.2,0.6],{'elitism':2}),('AS','rho',[0.1,0.5,0.8],{}),('PSO','inertia',[0.3,0.7,0.95],{}),('Hopfield','penalty',[0.5,2.,8.],{'steps':1200,'binary_weight':4.0}),('Q','alpha',[0.05,0.2,0.7],{'episodes':5000 if full else 200}),('Q','decay',[0.99,0.999,1.0],{'episodes':5000 if full else 200,'alpha':0.2})]
    for alg,key,values,base in sensitivity:
        name='tune8' if alg in ('Q','Hopfield') else 'tune50'
        for value in values:
            for seed in range(10 if full else 2):
                add('sensitivity',name,alg,seed,{**base,key:value},max_evals=5001 if alg=='Q' and full else (201 if alg=='Q' else cap))
    return jobs


def solver(algorithm):
    from algorithms.population import ga,as_aco,pso
    from algorithms.neural import hopfield,q_learning
    return {'NN':nearest_neighbor,'2opt':two_opt,'SA':simulated_annealing,'HK':held_karp,'A0':lambda x,**k:astar(x,heuristic='zero',**k),'AMST':lambda x,**k:astar(x,heuristic='mst',**k),'GA':ga,'GA_E':ga,'GA_L':ga,'GA_EL':ga,'AS':as_aco,'MMAS':as_aco,'AS_L':as_aco,'MMAS_L':as_aco,'PSO':pso,'Hopfield':hopfield,'Q':q_learning}[algorithm]


def source_hash():
    h=hashlib.sha256()
    for folder in ['core','algorithms','improved','experiments']:
        for p in sorted((ROOT/folder).glob('*.py')): h.update(p.read_bytes())
    return h.hexdigest()


def validate_resume(out,jobs,hash_value):
    previous=json.loads((Path(out)/'environment.json').read_text(encoding='utf-8'))
    old_jobs=json.loads((Path(out)/'jobs.json').read_text(encoding='utf-8'))
    if previous['source_hash']!=hash_value or old_jobs!=jobs:
        raise ValueError('续跑源码或配置改变，请使用独立输出目录或从头运行，禁止混合记录')


def hardware_info():
    info=dict(cpu=platform.processor(),logical_processors=os.cpu_count(),total_memory_gib=None)
    try:
        if sys.platform=='win32':
            import ctypes,winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                info['cpu']=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
            class Memory(ctypes.Structure):
                _fields_=[('length',ctypes.c_ulong),('load',ctypes.c_ulong)]+[(n,ctypes.c_ulonglong) for n in ['total','available','page','available_page','virtual','available_virtual','extended']]
            memory=Memory(); memory.length=ctypes.sizeof(memory)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)): info['total_memory_gib']=memory.total/1024**3
        else:
            info['total_memory_gib']=os.sysconf('SC_PAGE_SIZE')*os.sysconf('SC_PHYS_PAGES')/1024**3
    except (OSError,ValueError,AttributeError): pass
    return info


def run(mode,config=None,resume=False):
    out=ROOT/'results'/mode; out.mkdir(parents=True,exist_ok=True)
    instances=make_instances(); jobs=build_jobs(instances,mode,config)
    if resume and (out/'raw.jsonl').exists(): validate_resume(out,jobs,source_hash())
    (ROOT/'data'/'generated.json').write_text(json.dumps({k:dict(coords=v.coords.tolist(),seed=v.source,distance_rule=v.distance_rule,known_opt=v.known_opt) for k,v in instances.items() if k.startswith(('test','tune'))},ensure_ascii=False,indent=2),encoding='utf-8')
    version=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip()
    meta=dict(start_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),python=sys.version,platform=platform.platform(),cpu_count=os.cpu_count(),numpy=np.__version__,git_commit=version,source_hash=source_hash(),mode=mode,config=config,jobs=len(jobs),budget_unit='完整路径评价和2-opt增量候选各计1；不等同FLOP；初始路径/局部搜索均计时',timing='同一进程串行执行，不并行跑计时实验；time截止允许一个原子操作收尾')
    meta['hardware']=hardware_info()
    (out/'environment.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'jobs.json').write_text(json.dumps(jobs,ensure_ascii=False,indent=2),encoding='utf-8')
    path=out/'raw.jsonl'
    done=set()
    if resume and path.exists():
        done={json.loads(line)['job_id'] for line in path.read_text(encoding='utf-8').splitlines()}
    with path.open('a' if resume else 'w',encoding='utf-8',buffering=1) as stream:
        for idx,j in enumerate(jobs):
            if idx in done: continue
            x=instances[j['instance']]; record={**j,'job_id':idx,'n':x.n,'distance_rule':x.distance_rule,'known_opt':x.known_opt,'source_hash':meta['source_hash']}
            start=time.perf_counter()
            try:
                result=solver(j['algorithm'])(x,seed=j['seed'],max_evals=j['max_evals'],seconds=j['seconds'],**j['params'])
                assert valid_route(result.route,x.n), '非法排列'
                assert abs(tour_length(x.dist,result.route)-result.length)<1e-7, '输出长度不符'
                assert result.evaluations<=j['max_evals'], '预算越界'
                record.update(asdict(result)); record['status']='ok'
                record['gap_pct']=100*(result.length/x.known_opt-1) if x.known_opt else None
            except Exception:
                record.update(status='failed',error=traceback.format_exc())
            record['wall_seconds']=time.perf_counter()-start
            stream.write(json.dumps(record,ensure_ascii=False,allow_nan=False)+'\n')
            if idx%20==0 or record['status']!='ok': print(f'{idx+1}/{len(jobs)} {j["group"]} {x.name} {j["algorithm"]} {record["status"]}',flush=True)
    with path.open('rb') as src,gzip.open(out/'raw.jsonl.gz','wb',compresslevel=6) as dest:
        import shutil
        shutil.copyfileobj(src,dest)
    return out


def read_records(out):
    """提交压缩原始轨迹；工作目录也保留逐行明文便于检查与续跑。"""
    path=Path(out)/'raw.jsonl.gz'
    plain=Path(out)/'raw.jsonl'
    if plain.exists(): return [json.loads(s) for s in plain.read_text(encoding='utf-8').splitlines()]
    if path.exists():
        with gzip.open(path,'rt',encoding='utf-8') as stream: return [json.loads(s) for s in stream]
    raise FileNotFoundError(f'缺少原始结果: {out}')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('mode',choices=['quick','full','report']); parser.add_argument('--config',type=Path); parser.add_argument('--resume',action='store_true'); parser.add_argument('--results',default='full'); args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8')) if args.config else None
    if args.mode!='report': run(args.mode,config,args.resume)
    from experiments.analyze import analyze
    analyze(args.results if args.mode=='report' else args.mode)
    if args.mode=='report':
        from report.compose import compose
        from report.build import build_report
        content=compose()
        build_report(content,ROOT/'report'/'学号待填写+姓名待填写+实践作业.docx')
        if os.name=='nt':
            subprocess.run(['powershell','-NoProfile','-File',str(ROOT/'report'/'export_word.ps1'),'-InputDocx',str(ROOT/'report'/'学号待填写+姓名待填写+实践作业.docx'),'-OutputPdf',str(ROOT/'report'/'学号待填写+姓名待填写+实践作业.pdf')],check=True)
        else:
            print('已生成 DOCX；请用本地 Word/LibreOffice 导出 PDF 并检查排版。')


if __name__=='__main__': main()
