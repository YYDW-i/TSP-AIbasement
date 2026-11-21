"""从每次真实结果计算统计量并绘制中文图表；不使用手填指标。"""
import json
import hashlib
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t,wilcoxon,rankdata
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties,fontManager

ROOT=Path(__file__).resolve().parents[1]
LABEL={'NN':'最近邻','2opt':'最近邻+2-opt','SA':'模拟退火','GA':'遗传基础','GA_E':'遗传+精英','GA_L':'遗传+局搜','GA_EL':'遗传+精英+局搜','AS':'经典蚁群','MMAS':'最大最小蚁群','AS_L':'经典蚁群+局搜','MMAS_L':'最大最小蚁群+局搜','PSO':'随机键粒子群','A0':'A*零启发','AMST':'A*生成树','HK':'动态规划','Q':'Q学习','Hopfield':'Hopfield网络'}


def mean_ci(values):
    a=np.asarray(values,float); mean=float(a.mean())
    if len(a)<2: return mean,mean
    half=float(t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))
    return mean-half,mean+half


def paired_stats(before,after):
    delta=np.asarray(after,float)-np.asarray(before,float)
    nz=delta[abs(delta)>1e-10]; ranks=rankdata(abs(nz))
    rb=float(np.sum(np.sign(nz)*ranks)/ranks.sum()) if len(nz) else 0.
    ci=mean_ci(delta)
    return dict(n=len(delta),mean_delta=float(delta.mean()),ci_low=ci[0],ci_high=ci[1],p=float(wilcoxon(nz,method='auto').pvalue) if len(nz) else 1.,rank_biserial=rb,win_rate=float(np.mean(delta < -1e-10)),tie_rate=float(np.mean(abs(delta)<=1e-10)))


def setup_fonts():
    path=Path('C:/Windows/Fonts/simhei.ttf')
    if path.exists(): fontManager.addfont(str(path)); plt.rcParams['font.family']=FontProperties(fname=str(path)).get_name()
    else: plt.rcParams['font.sans-serif']=['Noto Sans CJK SC','SimHei','DejaVu Sans']
    plt.rcParams.update({'axes.unicode_minus':False,'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.constrained_layout.use':True,'savefig.dpi':300})


def analyze(mode='full'):
    out=ROOT/'results'/mode; figdir=ROOT/'figures'/mode; figdir.mkdir(parents=True,exist_ok=True)
    from experiments.run import read_records
    records=read_records(out)
    good=[r for r in records if r['status']=='ok']
    flat=[{k:v for k,v in r.items() if k not in ['history','route','metadata']}|{'params':json.dumps(r['params'],sort_keys=True),'raw_valid':r.get('metadata',{}).get('raw_valid')} for r in good]
    df=pd.DataFrame(flat); df.to_csv(out/'runs.csv',index=False,encoding='utf-8-sig')
    rows=[]
    for keys,g in df.groupby(['group','instance','algorithm','params'],sort=False):
        lo,hi=mean_ci(g.length)
        rows.append(dict(zip(['group','instance','algorithm','params'],keys))|dict(n_runs=len(g),best=float(g.length.min()),mean=float(g.length.mean()),std=float(g.length.std(ddof=1)) if len(g)>1 else 0.,ci_low=lo,ci_high=hi,mean_seconds=float(g.elapsed.mean()),mean_evals=float(g.evaluations.mean()),gap_pct=float(g.gap_pct.mean()) if g.gap_pct.notna().any() else None))
    summary=pd.DataFrame(rows); summary.to_csv(out/'summary.csv',index=False,encoding='utf-8-sig')
    pairs=[]
    for group in ['main_eval','main_time']:
        for inst in sorted(df[df.group==group].instance.unique()):
            for before,after in [('GA','GA_E'),('GA','GA_L'),('GA_E','GA_EL'),('AS','MMAS'),('AS','AS_L'),('MMAS','MMAS_L')]:
                a=df[(df.group==group)&(df.instance==inst)&(df.algorithm==before)].set_index('seed')
                b=df[(df.group==group)&(df.instance==inst)&(df.algorithm==after)].set_index('seed')
                seeds=a.index.intersection(b.index)
                if len(seeds)<2: continue
                stat=paired_stats(a.loc[seeds].length,b.loc[seeds].length)
                stat.update(group=group,instance=inst,before=before,after=after,mean_time_ratio=float(b.loc[seeds].elapsed.mean()/a.loc[seeds].elapsed.mean()),relative_improvement_pct=float(np.mean((a.loc[seeds].length.to_numpy()-b.loc[seeds].length.to_numpy())/a.loc[seeds].length.to_numpy())*100))
                pairs.append(stat)
    # 全部预定义比较构成同一多重检验族，Holm逐步校正。
    order=np.argsort([r['p'] for r in pairs]); previous=0.
    for rank,idx in enumerate(order):
        previous=max(previous,min(1.,pairs[int(idx)]['p']*(len(order)-rank))); pairs[int(idx)]['p_holm']=previous
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False,encoding='utf-8-sig')
    setup_fonts()
    def save(fig,name): fig.savefig(figdir/f'{name}.png',dpi=300); plt.close(fig)
    # 图1：标准数据质量与种子波动。
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    algorithms=['GA_E','GA_EL','AS','MMAS','AS_L','MMAS_L','PSO','SA']
    standard=df[(df.group=='main_eval')&df.instance.isin(['eil51','berlin52','kroA100'])]
    if len(standard):
        for name,g in standard.groupby('instance'):
            axes[0].plot(range(len(algorithms)),[g[g.algorithm==a].gap_pct.mean() for a in algorithms],marker='o',label=name)
        axes[0].set_xticks(range(len(algorithms)),[LABEL[a] for a in algorithms],rotation=45,ha='right'); axes[0].legend(fontsize=8)
        axes[0].set_ylabel('相对已知最优值误差（%）')
    sample=df[(df.group=='main_eval')&(df.instance=='test50')]
    if sample.empty: sample=df[(df.group=='main_eval')&(df.instance=='test20')]
    axes[1].boxplot([sample[sample.algorithm==a].length for a in algorithms],tick_labels=[LABEL[a] for a in algorithms],showfliers=True)
    axes[1].tick_params(axis='x',rotation=45); axes[1].set_ylabel('单位正方形实例的闭环长度')
    axes[0].set_title('标准实例的评价预算比较'); axes[1].set_title(f'{sample.instance.iloc[0]} 的种子间波动')
    save(fig,'01_quality')
    # 图2：所有曲线均取同一个正式实例；插值为阶梯最后观测。
    target='test50' if any(r['instance']=='test50' for r in good) else 'test20'
    fig,axes=plt.subplots(1,2,figsize=(10,3.5))
    for alg in ['GA','GA_E','GA_EL','AS','MMAS_L','PSO']:
        runs=[r for r in good if r['group']=='main_eval' and r['instance']==target and r['algorithm']==alg and r['history']]
        if not runs: continue
        grid=np.linspace(1,max(r['max_evals'] for r in runs),100); paths=[]; divers=[]
        for r in runs:
            h=r['history']; xx=np.array([v['evaluations'] for v in h]); yy=np.array([v['best'] for v in h]); loc=np.searchsorted(xx,grid,side='right')-1
            vals=yy[np.maximum(loc,0)].astype(float); vals[loc<0]=np.nan; paths.append(vals)
            if 'diversity' in h[0]:
                d=np.array([v.get('diversity',np.nan) for v in h]); dv=d[np.maximum(loc,0)].astype(float); dv[loc<0]=np.nan; divers.append(dv)
        arr=np.array(paths); mask=np.isfinite(arr).any(axis=0)
        axes[0].plot(grid[mask],np.nanmean(arr[:,mask],axis=0),label=LABEL[alg])
        if divers:
            ar=np.array(divers); mask=np.isfinite(ar).any(axis=0); axes[1].plot(grid[mask],np.nanmean(ar[:,mask],axis=0),label=LABEL[alg])
    for ax in axes: ax.set_xlabel('已用目标评价与增量候选次数'); ax.legend(fontsize=8)
    axes[0].set_ylabel('历次最优闭环长度的种子均值'); axes[1].set_ylabel('种群多样性（算法定义见正文）')
    axes[0].set_title(f'{target} 收敛过程'); axes[1].set_title('群体边多样性')
    save(fig,'02_convergence')
    # 图3：消融，同一实例两种预算分开展示，避免伪公平排名。
    fig,axes=plt.subplots(1,2,figsize=(10,3.8)); ab=['GA','GA_E','GA_L','GA_EL','AS','MMAS','AS_L','MMAS_L']
    for ax,group,title in zip(axes,['main_eval','main_time'],['固定评价预算','固定时间预算']):
        g=df[(df.group==group)&(df.instance==target)]
        means=[g[g.algorithm==a].length.mean() for a in ab]; std=[g[g.algorithm==a].length.std() for a in ab]
        ax.bar(range(len(ab)),means,yerr=std,capsize=2,color=['#4c78a8']*4+['#59a14f']*4)
        ax.set_xticks(range(len(ab)),[LABEL[a] for a in ab],rotation=45,ha='right'); ax.set_ylabel('平均闭环长度（误差线为标准差）'); ax.set_title(f'{target} {title}')
    save(fig,'03_ablation')
    # 图4：规模与时间（不混合单位距离）。
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for alg in ['GA_E','GA_EL','AS','MMAS_L','PSO']:
        g=df[(df.group=='main_eval')&df.instance.isin(['test20','test50','test100'])&(df.algorithm==alg)].groupby('n')
        axes[0].plot(g.elapsed.mean().index,g.elapsed.mean().values,marker='o',label=LABEL[alg])
    ex=[r for r in good if r['group']=='exact']
    for alg in ['A0','AMST','HK']:
        r=sorted([v for v in ex if v['algorithm']==alg],key=lambda a:a['n'])
        axes[1].plot([v['n'] for v in r],[v['metadata'].get('expanded',v['metadata'].get('states')) for v in r],marker='o',label=LABEL[alg])
    axes[0].set_xlabel('城市数'); axes[0].set_ylabel('固定评价预算平均秒数'); axes[0].set_title('群体方法规模开销'); axes[1].set_xlabel('城市数'); axes[1].set_ylabel('扩展节点数或动态规划状态数'); axes[1].set_yscale('log'); axes[1].set_title('精确方法状态空间');
    for ax in axes: ax.legend(fontsize=8)
    save(fig,'04_scaling')
    # 图5：独立调参实例。
    fig,axes=plt.subplots(2,3,figsize=(10,6))
    specs=[('GA','mutation_rate','变异率'),('AS','rho','蒸发率'),('PSO','inertia','惯性权重'),('Hopfield','penalty','约束惩罚权重'),('Q','alpha','学习率'),('Q','decay','探索率衰减')]
    for ax,(alg,key,cn) in zip(axes.flat,specs):
        rs=[r for r in good if r['group']=='sensitivity' and r['algorithm']==alg and key in r['params'] and (key!='alpha' or 'decay' not in r['params'])]
        vals=sorted(set(r['params'][key] for r in rs))
        means=[np.mean([r['length'] for r in rs if r['params'][key]==v]) for v in vals]
        std=[np.std([r['length'] for r in rs if r['params'][key]==v],ddof=1) for v in vals]
        ax.errorbar(vals,means,yerr=std,marker='o',capsize=3); ax.set_xlabel(cn); ax.set_ylabel('路径长度均值与标准差'); ax.set_title(('遗传精英配置' if alg=='GA' else LABEL[alg])+' 独立调参')
    save(fig,'05_sensitivity')
    # 图6：Hopfield原始合法性与能量，不把repair当神经成功。
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    hrs=[r for r in good if r['group']=='sensitivity' and r['algorithm']=='Hopfield']
    for p in sorted(set(r['params']['penalty'] for r in hrs)):
        r=next(r for r in hrs if r['params']['penalty']==p)
        h=r['history']; axes[0].plot([v['step'] for v in h],[v['energy'] for v in h],label=f'惩罚权重{p:g}')
    vals=sorted(set(r['params']['penalty'] for r in hrs)); rates=[np.mean([r['metadata']['raw_valid'] for r in hrs if r['params']['penalty']==p]) for p in vals]
    axes[1].bar([str(p) for p in vals],rates,color='#b279a2'); axes[1].set_ylim(0,1.05); axes[1].set_ylabel('原始矩阵解合法比例'); axes[1].set_xlabel('约束惩罚权重'); axes[1].set_title('Hopfield原始合法性'); axes[0].set_xlabel('动力学更新步'); axes[0].set_ylabel('能量'); axes[0].set_title('同一种子下的能量轨迹'); axes[0].legend()
    save(fig,'06_hopfield')
    fig,axes=plt.subplots(1,2,figsize=(10,3.4))
    for n in [6,8,10]:
        rs=[r for r in good if r['group']=='neural' and r['algorithm']=='Q' and r['n']==n]
        if not rs: continue
        h=[v for v in rs[0]['history'] if 'return' in v]
        windows=[h[i:i+50] for i in range(0,len(h),50)]
        axes[0].plot([v[-1]['step'] for v in windows],[np.mean([row['return'] for row in v]) for v in windows],label=f'{n}城市')
        axes[1].scatter([n]*len(rs),[r['gap_pct'] for r in rs],label=f'{n}城市',alpha=.6)
    axes[0].set_xlabel('训练回合'); axes[0].set_ylabel('窗口平均训练回报'); axes[0].set_title('Q学习训练轨迹'); axes[1].set_xlabel('城市数'); axes[1].set_ylabel('评估贪心策略最优误差（%）'); axes[1].set_title('训练与评估分离'); axes[0].legend()
    save(fig,'07_qlearning')
    from experiments.run import make_instances
    xs=make_instances()
    fig,axes=plt.subplots(1,3,figsize=(10,3.4))
    for ax,alg in zip(axes,['NN','GA_E','MMAS_L']):
        r=min((r for r in good if r['group']=='main_eval' and r['instance']==target and r['algorithm']==alg),key=lambda x:x['length']); points=xs[target].coords[r['route']+[r['route'][0]]]
        ax.plot(points[:,0],points[:,1],'-o',markersize=2,linewidth=.8); ax.set_title(f'{LABEL[alg]} 长度{r["length"]:.3f}'); ax.set_xlabel('横坐标'); ax.set_ylabel('纵坐标'); ax.set_aspect('equal')
    save(fig,'08_routes')
    # 数据审计汇总，不删除失败行。
    audit=dict(total=len(records),ok=len(good),failed=len(records)-len(good),figures=len(list(figdir.glob('*.png'))),groups=df.groupby('group').size().to_dict(),conditional_inference='置信区间与配对检验条件于固定实例；不同种子不等于独立问题样本',failed_jobs=[r['job_id'] for r in records if r['status']!='ok'])
    (out/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    provenance=dict(analyzed_at_utc=datetime.now(timezone.utc).isoformat(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),raw_gzip_sha256=hashlib.sha256((out/'raw.jsonl.gz').read_bytes()).hexdigest(),confidence='t distribution, two-sided 95%, conditional on instance',paired_family=len(pairs),correction='Holm across all main_eval/main_time predefined pairs',zero_tolerance=1e-10)
    (out/'analysis-manifest.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(audit,ensure_ascii=False),flush=True)
    return summary


if __name__=='__main__': analyze()
