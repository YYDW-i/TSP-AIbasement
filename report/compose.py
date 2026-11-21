"""读取正式统计与完整轨迹，组装可审计报告源；所有数值由文件计算。"""
import json
import re
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.run import read_records

ROOT=Path(__file__).resolve().parents[1]


def para(text): return {'type':'paragraph','text':text}
def eq(text,number): return {'type':'equation','text':text,'number':str(number)}
def fig(name,caption): return {'type':'figure','path':f'figures/full/{name}.png','caption':caption}
def table(caption,headers,rows): return {'type':'table','caption':caption,'headers':headers,'rows':rows}


def compose():
    summary=pd.read_csv(ROOT/'results/full/summary.csv')
    paired=pd.read_csv(ROOT/'results/full/paired.csv')
    records=read_records(ROOT/'results/full'); good=[r for r in records if r['status']=='ok']
    def stat(inst,alg,group='main_eval'):
        return summary[(summary.instance==inst)&(summary.algorithm==alg)&(summary.group==group)].iloc[0]
    def runs(inst,alg,group='main_eval'):
        return [r for r in good if r['instance']==inst and r['algorithm']==alg and r['group']==group]
    def pair(inst,before,after,group='main_eval'):
        return paired[(paired.instance==inst)&(paired.before==before)&(paired.after==after)&(paired.group==group)].iloc[0]
    from experiments.analyze import LABEL
    chapters=[]
    chapters.append({'title':'第一章 绪论与问题定义','blocks':[
        para('仓储设备巡检与物流站点访问经常需要确定访问次序。本文把这些应用抽象为标准对称旅行商问题：给定城市及任意两城之间的固定对称距离，寻找恰好访问每座城市一次并返回起点的最短闭环。本文不引入车辆容量、时间窗或动态道路约束，所得结论仅适用于这一静态模型。二维坐标用于构造测试实例，标准数据则严格采用各自规定的距离规则。'),
        para('旅行商问题具有简单的目标函数与迅速增长的排列空间，适合在同一应用中比较人工智能的不同表示方式。符号搜索维护可解释的离散状态，神经网络把约束转化为能量，进化与群智能通过群体反馈探索排列，强化学习从连续决策回报中更新价值。方法间的差异既来自优化规则，也来自表示、初始化和可用计算预算，因此不能仅凭一次最短路径判断整体优劣。'),
        para('本文围绕求解质量、时间、稳定性及规模边界设计分组实验，以精确算法验证小规模正确性，以独立种子评价随机方法，并通过遗传与蚁群消融考察局部搜索的实际作用。研究贡献是课程知识的统一实现、可追踪的比较与有边界的机制分析，所用混合策略均为已有技术的工程组合，不宣称原创算法突破。')
    ]})
    chapters.append({'title':'第二章 多范式人工智能求解技术方案','sections':[
        {'title':'2.1 统一目标与符号搜索','blocks':[
            eq('L(π) = Σₜ₌₀ⁿ⁻² d(πₜ, πₜ₊₁) + d(πₙ₋₁, π₀),    d(i,j) = d(j,i)',1),
            para('排列π包含全部城市，闭环边由统一评价器加入，程序内部不重复存储起点。最近邻每步选择最近未访问城市，提供具有距离先验的确定性基线；二边交换即二段路径反转，以减少边长为接受条件。模拟退火允许按温度相关概率接受变差路径，借助扰动跳出单调改进的限制；这些基础方法用于建立比较坐标，不包装为创新算法[1—2]。'),
            para('Held–Karp以访问集合和终点建立动态规划，保留到达同一状态的最小成本[3]。A*状态为当前位置与已访问集合，优先级为已付成本加剩余下界[4]。生成树下界由未访问城市的最小生成树、当前位置接入边与返回起点边组成；任一完成路线都必须承担这些连接成本，因此下界可采纳。零启发式也使用显式闭环终点，避免遗漏回程距离。两者在六至十二城比较最优性与搜索节点。') ]},
        {'title':'2.2 神经能量与试错学习','blocks':[
            eq('E(V) = A C(V)/2 + B ΣᵢₜVᵢₜ(1−Vᵢₜ)/2 + D L(V) + T H(V)',2),
            para('式中，约束函数C为所有行和与列和偏离一的平方和，连续长度项L为相邻访问位置的活动乘积按城市间距加权求和，位置按闭环循环。负二元熵函数H是活动值乘其对数与剩余活动值乘其对数之和，不能把它的符号解释为鼓励同样方向的信息熵。参数分别控制约束、二值吸引、距离与神经响应温度；约束敏感性组固定二值项权重为四，避免同时改变两个惩罚来源。'),
            para('Hopfield使用城市与访问位置活动矩阵，行列项要求每城和每位置只出现一次，二值项推动活动接近零或一，距离项鼓励短边，熵项对应连续神经元响应[5]。程序积分膜电位动力学，以回溯步长检查能量不增，没有调用通用优化器代替网络。阈值化矩阵必须单独验证；非法矩阵经贪心一一指派修复，修复路径质量与原始合法率分别报告。网络内距离归一化，输出仍用原距离评分。'),
            eq('dU/dt = −U − ∂E₀/∂V,    V = sigmoid(U/T),    E₀ = E − T H(V)',3),
            para('膜电位的泄漏项与能量梯度共同驱动连续状态，活动由温度化逻辑函数给出，实际离散步长经能量回溯缩减。二值阈值化会改变连续解性质，因此梯度数值验证、能量单调检查和路径合法性检查分别执行，彼此不能替代。路径修复不再更新网络权重，也不算作神经网络学会了约束。'),
            eq('Q(s,a) ← Q(s,a) + α[r + maxₐ′∈合法动作 Q(s′,a′) − Q(s,a)]',4),
            para('Q学习状态同时包含当前城市和访问集合，动作掩码排除已访问城市，末步奖励加入返回起点的距离，折扣取一[6]。探索率随回合衰减，训练结束后用贪心策略单独评估；合法完成率只表示走完闭环，不表示达到最优。表格随可达集合增长，故训练限于六、八、十城，且每个实例分别训练，不声称获得跨实例泛化能力。终止状态的后继价值按零处理，不对空动作集取最大值；完整回合累计奖励恰等于闭环距离的负值，这一恒等式纳入测试。有限回合和衰减探索不保证满足理论收敛所需的无限充分访问条件。') ]},
        {'title':'2.3 进化群智能与混合改进','blocks':[
            para('遗传算法沿用选择与变异的进化框架[7]，以排列为染色体，锦标赛选择后进行顺序交叉，保留一个父本片段并按另一个父本的相对次序填充，其后交换变异，因而后代天然合法。实验分别关闭与开启精英保留、有限二边交换，构成四组消融。多样性定义为各个体相对历史最好路线的平均无向边差异，数值下降反映边结构趋同，但不能单独证明陷入局部最优。'),
            eq('p(i→j) ∝ τᵢⱼᵅ(1/dᵢⱼ)ᵝ,    τ ← (1−ρ)τ + Δτ',5),
            para('经典蚁群按信息素与逆距离共同构路，每代全部蚂蚁沉积信息素并蒸发[8]。最大最小蚁群改为历史最好路径沉积，并将信息素限制在上下界之间[9]。本实现上界由最好长度和蒸发率计算，下界为上界的固定比例；不包含所有文献变体中的重启机制。四组蚁群消融保持相同实例，逐代记录选城分布的归一化熵，区分概率集中与性能停滞。'),
            para('粒子群更新沿用连续位置与速度框架[10]，本文用随机键排序适配城市访问次序。这一编码保证排列合法，却意味着连续的小位移未必对应路径的平滑变化。遗传和蚁群的局部搜索均以首改进二边交换完成，每条候选路径最多检查城市数个交换，局部候选与完整目标共享预算。该设计能量化探索与局部修整的竞争；前沿扩散求解器的条件与实测状态另在第五章说明。') ]}
    ]})
    env=json.loads((ROOT/'results/full/environment.json').read_text(encoding='utf-8'))
    hardware=env.get('hardware') or json.loads((ROOT/'results/hardware.json').read_text(encoding='utf-8'))
    memory_label=f"约{hardware['total_memory_gib']:.1f}GiB物理内存" if hardware.get('total_memory_gib') else '未记录物理内存容量'
    chapters.append({'title':'第三章 实验环境与评价方法','blocks':[
        para(f'实验在Windows平台的同一Python进程串行运行，Python {env["python"].split()[0]}、NumPy {env["numpy"]}，处理器为{hardware["cpu"]}，系统报告{env["cpu_count"]}个逻辑处理器与{memory_label}。二维随机实例采用固定PCG64种子，在单位正方形均匀生成；正式与调参实例的种子完全分离。六至十二城以动态规划给出最优值；二十、五十、一百城的未知最优值不计算最优误差。TSPLIB的eil51、berlin52、kroA100最优值分别为426、7542、21282，已用官方下载的最优路径复算[12]。'),
        para('标准实例逐边采用欧氏距离加零点五后向下取整，随机实例保留浮点欧氏距离。常规随机方法各运行二十个配对种子，神经及调参组各十个种子；确定性基线只运行一次。正式对照分为两千次评价预算及零点二秒时间预算，局部候选也计数，所有局部搜索计入总时间。完整目标与常数规模增量的成本不同，评价预算不等价于浮点运算预算；时间截止允许一个原子操作收尾。'),
        para('报告均值、最好值、标准差、时间、评价次数及已知最优误差。置信区间采用t分布近似的百分之九十五种子均值区间；改进比较按同实例同种子配对，使用符号秩检验、对预设七十二项主组比较作Holm校正，报告秩二列相关效应；均值区间未作同时覆盖校正。推断条件于固定实例，不能把随机种子当作独立问题样本。参数实验与正式测试分别保存，完整配置、源码哈希、运行状态和轨迹均可追溯。')
    ]})
    # 第四章在所有数据完成后计算，不挑选最幸运种子代替总体结果。
    chapters.append(results_chapter(stat,runs,pair,good,LABEL,table,fig,para))
    chapters.append({'title':'第五章 前沿方法拓展与讨论','blocks':[
        para('DEITSP是发表于KDD二〇二五年的扩散式非自回归旅行商求解方法，正式论文、作者机构记录和官方仓库已交叉核验[11]。其基本路线是学习边连接结构的分布，通过并行预测与迭代更新产生候选图，再经解码构造路线。与逐城选择相比，并行边预测具有潜在的批量推理优势；这些是论文方法与模型结构的介绍，不是本次测得的速度结论。'),
        para('本项目保存官方代码固定提交的依赖、关键源码与MIT许可证证据，核对到二十、五十和一百城的三个预训练权重入口；未观察到单独的权重许可证声明。本机确有笔记本独立显卡，但系统Python环境中的PyTorch是CPU构建，不能由显卡存在推断推理已具备加速。官方环境为较旧的Python及PyTorch组合，还依赖神经训练框架和本地编译扩展；本次未搭建完整兼容环境，也未下载加载权重与官方测试集。预检脚本实际返回未就绪状态，没有运行模型推理。'),
        para('因此本报告不提供DEITSP路径长度、推理秒数或与经典方法的性能排名，也不把论文结果写成本项目结果。此处限制是集成尚未完成，而不是已证明模型不能在CPU或本机运行。后续应在隔离环境锁定依赖与权重哈希，先验证官方小实例，再对相同输入比较原模型及模型后二边交换，同时分别记录预处理、推理、解码和局搜时间。'),
        para('官方评价代码使用实数欧氏距离，而本项目标准实例使用逐边取整；即使坐标相同也必须重新统一评分。学习式方法把部分搜索成本转移至离线训练，预训练权重承载先验，比较时应披露训练样本、算力和分布。单位正方形上训练出的统计规律能否迁移至结构化城市分布，需要专门的跨分布测试；仅在训练规模得到短路线不能证明普适优势。传统方法可直接适应给定距离矩阵，但每个新实例需重新搜索，两类成本应按实际使用次数评估。')
    ]})
    chapters.append({'title':'第六章 总结与展望','blocks':[
        para('本实验完成了统一对称模型下的精确搜索、连续神经优化、进化计算、群智能和表格强化学习实现，并保留全部正式结果与中断记录。小规模精确交叉验证保障评价正确，双预算消融说明算法结论依赖计算资源的分配。能量下降、合法输出与路径最优是不同性质，群体结构趋同也不自动等同于算法失败。'),
        para('后续优先增加独立实例数量，使用更长时间预算检验预算与机制之间可能的交互，再按问题规模调整局部搜索份额。对神经方法需改进可行解码并分离训练与迁移测试；对前沿模型应补齐可运行环境后再报告实测。上述扩展对应本次证据的具体不足，不能用更多算法名称替代验证。')
    ]})
    references=[
        '[1] Croes G A. A Method for Solving Traveling-Salesman Problems. Operations Research, 1958, 6(6):791–812. DOI:10.1287/opre.6.6.791.',
        '[2] Kirkpatrick S, Gelatt C D, Vecchi M P. Optimization by Simulated Annealing. Science, 1983, 220:671–680. DOI:10.1126/science.220.4598.671.',
        '[3] Held M, Karp R M. A Dynamic Programming Approach to Sequencing Problems. J SIAM, 1962,10(1):196–210. DOI:10.1137/0110015.',
        '[4] Hart P, Nilsson N, Raphael B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths. IEEE TSSC,1968,4(2):100–107. DOI:10.1109/TSSC.1968.300136.',
        '[5] Hopfield J J, Tank D W. “Neural” computation of decisions in optimization problems. Biological Cybernetics,1985,52:141–152. DOI:10.1007/BF00339943.',
        '[6] Watkins C J C H, Dayan P. Q-Learning. Machine Learning,1992,8:279–292. DOI:10.1023/A:1022676722315.',
        '[7] Holland J H. Adaptation in Natural and Artificial Systems. University of Michigan Press,1975.',
        '[8] Dorigo M, Maniezzo V, Colorni A. Ant system: optimization by a colony of cooperating agents. IEEE TSMC B,1996,26(1):29–41. DOI:10.1109/3477.484436.',
        '[9] Stützle T, Hoos H H. MAX–MIN Ant System. Future Generation Computer Systems,2000,16:889–914. DOI:10.1016/S0167-739X(00)00043-1.',
        '[10] Kennedy J, Eberhart R. Particle swarm optimization. ICNN’95,1995,4:1942–1948. DOI:10.1109/ICNN.1995.488968.',
        '[11] Wang M, Zhou Y, Cao Z, et al. An Efficient Diffusion-based Non-Autoregressive Solver for Traveling Salesman Problem. KDD 2025 V.1:1469–1480. DOI:10.1145/3690624.3709343. 官方代码 https://github.com/DEITSP/DEITSP （访问日期2026-11-21）.',
        '[12] Reinelt G. TSPLIB95. https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/ （访问日期2026-11-21）.'
    ]
    content=dict(title='旅行商问题的多范式人工智能求解与混合优化实验',subtitle='人工智能基础课程期末实践报告 2026—2027学年第一学期',author='学号：待填写    姓名：待填写',chapters=chapters,references=references)
    content['cover_title']='旅行商问题的多范式人工智能\n求解与混合优化实验'
    (ROOT/'report/content.json').write_text(json.dumps(content,ensure_ascii=False,indent=2),encoding='utf-8')
    texts=[]; counts={}
    for ch in chapters:
        blocks=ch.get('blocks',[])+[b for s in ch.get('sections',[]) for b in s['blocks']]
        text='\n\n'.join(b['text'] for b in blocks if b['type']=='paragraph'); counts[ch['title']]=len(re.findall(r'[\u4e00-\u9fff]',text)); texts.append(ch['title']+'\n\n'+text)
    counts['total']=sum(counts.values()); (ROOT/'report/word_count.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2),encoding='utf-8')
    (ROOT/'report/正文.txt').write_text('\n\n'.join(texts),encoding='utf-8')
    print(json.dumps(counts,ensure_ascii=False)); return content


def results_chapter(stat,runs,pair,good,LABEL,table,fig,para):
    def direction(p): return '降低' if p>=0 else '升高'
    def trace_steps(inst,alg,group='main_eval'):
        return [max((v['step'] for v in r['history']),default=0) for r in runs(inst,alg,group)]
    nn=stat('test50','NN'); opt=stat('test50','2opt'); ga=stat('test50','GA_E'); gl=stat('test50','GA_EL'); ac=stat('test50','AS'); ml=stat('test50','MMAS_L'); ps=stat('test50','PSO')
    tg=stat('test50','GA_E','main_time'); tl=stat('test50','GA_EL','main_time'); ta=stat('test50','AS','main_time'); tm=stat('test50','MMAS_L','main_time')
    pg=pair('test50','GA_E','GA_EL'); pa=pair('test50','MMAS','MMAS_L'); pe=pair('test50','GA','GA_E'); pm=pair('test50','AS','MMAS')
    pgt=pair('test50','GA_E','GA_EL','main_time')
    ge_runs=runs('test50','GA_EL'); gt_runs=runs('test50','GA_EL','main_time')
    ge_obj=np.mean([r['metadata']['objective_evaluations'] for r in ge_runs]); ge_ls=np.mean([r['metadata']['local_search_evaluations'] for r in ge_runs])
    gt_obj=np.mean([r['metadata']['objective_evaluations'] for r in gt_runs]); gt_ls=np.mean([r['metadata']['local_search_evaluations'] for r in gt_runs])
    timed=[r['elapsed'] for r in good if r['group']=='main_time']
    small=[r for r in good if r['group']=='exact']
    h12=next(r for r in small if r['algorithm']=='HK' and r['n']==12); a0=next(r for r in small if r['algorithm']=='A0' and r['n']==12); am=next(r for r in small if r['algorithm']=='AMST' and r['n']==12)
    def rank_std(name):
        algs=['NN','2opt','SA','GA','GA_E','GA_L','GA_EL','AS','MMAS','AS_L','MMAS_L','PSO']
        return min(algs,key=lambda a:stat(name,a)['mean'])
    std_rows=[]
    for a in ['NN','2opt','SA','GA','GA_E','GA_L','GA_EL','AS','MMAS','AS_L','MMAS_L','PSO']:
        std_rows.append([LABEL[a]]+[f'{stat(n,a)["gap_pct"]:.2f}' for n in ['eil51','berlin52','kroA100']])
    qualities=[]
    for a in ['NN','2opt','SA','GA','GA_E','GA_L','GA_EL','AS','MMAS','AS_L','MMAS_L','PSO']:
        s=stat('test50',a); qualities.append([LABEL[a],f'{s["best"]:.3f}',f'{s["mean"]:.3f}±{s["std"]:.3f}',f'{s["mean_seconds"]:.4f}',f'{s["mean_evals"]:.0f}'])
    neural_rows=[]
    for n in [6,8,10]:
        hs=runs(f'test{n}','Hopfield','neural'); qs=runs(f'test{n}','Q','neural')
        neural_rows.append([n,f'{sum(r["metadata"]["raw_valid"] for r in hs)}/{len(hs)}',f'{np.mean([r["gap_pct"] for r in hs]):.2f}',f'{np.mean([r["gap_pct"] for r in qs]):.2f}',f'{np.mean([r["metadata"]["training_seconds"] for r in qs]):.3f}',f'{np.mean([r["metadata"]["eval_seconds"] for r in qs])*1000:.3f}'])
    sensitivity=[r for r in good if r['group']=='sensitivity']
    def sens(alg,key):
        rs=[r for r in sensitivity if r['algorithm']==alg and key in r['params'] and (key!='alpha' or 'decay' not in r['params'])]
        values=sorted({r['params'][key] for r in rs}); return [(v,np.mean([r['length'] for r in rs if r['params'][key]==v])) for v in values]
    gm=sens('GA','mutation_rate'); pi=sens('PSO','inertia'); rho=sens('AS','rho'); qa=sens('Q','alpha'); qd=sens('Q','decay')
    hop=[r for r in sensitivity if r['algorithm']=='Hopfield']; hv=sorted({r['params']['penalty'] for r in hop}); hr=[np.mean([r['metadata']['raw_valid'] for r in hop if r['params']['penalty']==v])*100 for v in hv]
    # 读取由审查问题触发的补充实验，不与预先设计的主组混合。
    vr=read_records(ROOT/'results/validation'); vrows=[]
    for alg in ['GA_E','GA_EL','AS_L','MMAS_L']:
        rs=[r for r in vr if r['algorithm']==alg and r['status']=='ok']
        vrows.append([LABEL[alg],f'{np.mean([r["length"] for r in rs]):.3f}',f'{np.std([r["length"] for r in rs],ddof=1):.3f}',f'{np.mean([r["elapsed"] for r in rs]):.3f}',str(min(max(h['step'] for h in r['history']) for r in rs)),len(rs)])
    vmeans={a:np.mean([r['length'] for r in vr if r['algorithm']==a and r['status']=='ok']) for a in ['GA_E','GA_EL','AS_L','MMAS_L']}
    vobj={a:np.mean([r['metadata']['objective_evaluations'] for r in vr if r['algorithm']==a and r['status']=='ok']) for a in ['GA_E','GA_EL']}
    g100=trace_steps('test100','GA_EL'); a100=trace_steps('test100','AS_L')
    entropy=[]
    for alg in ['AS','MMAS']:
        rs=runs('test50',alg); entropy.append((alg,float(np.mean([r['history'][-1]['entropy'] for r in rs]))))
    divers=[]
    for alg in ['GA','GA_E']:
        rs=runs('test50',alg); divers.append((alg,float(np.mean([r['history'][-1]['diversity'] for r in rs]))))
    sections=[]
    sections.append({'title':'4.1 正确性与多范式结果','blocks':[
        para(f'表1显示，六至十二城的动态规划、零启发与生成树启发搜索所得长度完全一致。十二城时，零启发扩展{a0["metadata"]["expanded"]}个节点，生成树启发扩展{am["metadata"]["expanded"]}个，动态规划保存{h12["metadata"]["states"]}个状态。图3右图以对数纵轴呈现状态增长，说明有效下界能减少无效扩展，但下界计算与缓存也有开销，节点减少不能直接按比例换算成时间收益。这里的正确性证据限于已测小实例，不意味着消除了指数复杂度。'),
        table('表1 小规模精确结果与搜索规模', ['城市数','方法','闭环长度','秒数','状态或扩展数'],[[r['n'],LABEL[r['algorithm']],f'{r["length"]:.6f}',f'{r["elapsed"]:.5f}',r['metadata'].get('expanded',r['metadata'].get('states'))] for r in small]),
        para(f'表2和图1给出固定评价预算的正式结果。在五十城随机实例中，最近邻长度为{nn["mean"]:.3f}，加二边交换后为{opt["mean"]:.3f}；遗传加精英、经典蚁群和随机键粒子群的均值分别为{ga["mean"]:.3f}、{ac["mean"]:.3f}和{ps["mean"]:.3f}。这些配置既有结构先验差异，也有初始化差异：最近邻和退火从短边路径起步，遗传与粒子群从随机群体起步。短预算下基线较强不能单独归因于某一人工智能范式的能力。'),
        table('表2 五十城随机实例固定两千次评价结果', ['方法','最好值','均值±标准差','平均秒数','评价次数'],qualities),
        para(f'表3用相同取整距离衡量三个标准实例，按本组均值最短的配置依次为{LABEL[rank_std("eil51")]}、{LABEL[rank_std("berlin52")]}和{LABEL[rank_std("kroA100")]}。这只是给定实例与预算下的观测排序。图1左图纵轴为相对官方最优值的百分比误差，右图箱线展示固定实例的种子波动；不能将原始长度跨实例相加比较。图2只展示若干配置的最好路线，用于观察几何结构，不承担稳定性论证。'),
        table('表3 标准实例平均最优误差 百分比', ['配置','eil51','berlin52','kroA100'],std_rows),fig('01_quality','图1 标准实例误差与五十城重复实验分布'),fig('08_routes','图2 五十城若干配置的最好闭环示意')
    ]})
    sections.append({'title':'4.2 稳定性与规模边界','blocks':[
        para(f'五十城经典蚁群标准差为{ac["std"]:.3f}，遗传加精英为{ga["std"]:.3f}，粒子群为{ps["std"]:.3f}。这些波动描述算法对随机性的敏感程度，不能与仅运行一次的确定性最近邻直接比较统计稳定性。配对检验保持实例和种子相同，表4同时给出差值区间、校正p值与效应方向。差值定义为改进后减去对照，负值更好；区间跨零时不能仅凭一次最好结果判断提升。'),
        para('图3左图横轴为城市数，纵轴为固定评价预算的平均时间。每条路径变长会增加构路与完整目标计算成本，而二边交换增量只读取四条边，因此相同次数并不意味着相同实际工作量。蚁群还须为每一步建立合法选城概率，粒子群每次排序随机键，遗传需要交叉和种群诊断。观察到的时间包含这些实现开销，结论适用于本Python实现；向量化或编译后可能改变排序。计时采用固定配置顺序，未随机化顺序或记录温度，后台负载与热状态可能引入时间偏差，因此时间只作为本机预算指标，不外推处理器效率。'),
        para('动态规划的指数集合状态限制了精确方法的规模，表格学习同样需要区分当前城市及历史集合，神经网络则使用平方数量的活动单元。群体方法保持有限种群，内存增长较温和，却面对阶乘排列空间，固定预算提供的有效覆盖率不断下降。因而本文把精确与强化学习限制在小实例，并将大实例作为有限预算近似优化分析；不同组之间不合并成统一总排行榜。'),para('对称旅行商中，轮转与反向表示同一闭环，排列编码仍保留这些等价状态。精确方法固定起点以消除轮转冗余，群体实现没有统一每个个体的起点，所以个体数不等于不同闭环数。本次多样性使用无向边而非城市位置差异，避免把等价路线误判为结构差异；进一步消除编码冗余是否改善收敛，还需单独消融，不能由表示分析直接断言。'),fig('04_scaling','图3 群体方法时间与精确方法状态数量随规模变化')
    ]})
    sections.append({'title':'4.3 收敛与参数的证据','blocks':[
        para(f'图4横轴为已用评价及局部候选次数，纵轴为历次最好长度的种子均值；多样性面板使用相同实例。五十城基础遗传与精英遗传末代边多样性均值分别为{divers[0][1]:.3f}与{divers[1][1]:.3f}。边结构趋同为探索范围收缩提供证据，但精英与非精英的均值差为{pe["mean_delta"]:.3f}，Holm校正p值为{pe["p_holm"]:.3g}，不能仅凭曲线变平断定精英机制导致早熟或已经找到局部最优。'),
        para(f'为检验参数解释，图5采用独立调参实例。遗传变异率从{gm[0][0]:g}到{gm[-1][0]:g}时均值由{gm[0][1]:.3f}变为{gm[-1][1]:.3f}；粒子群惯性从{pi[0][0]:g}到{pi[-1][0]:g}时由{pi[0][1]:.3f}变为{pi[-1][1]:.3f}。随机键排序存在次序不变区间，速度较小可能无法改变排列，较大又可能扰乱已知结构，但本组没有直接测量排序翻转频率，因此该机制仍是解释假设。'),
        para(f'经典蚁群与最大最小蚁群末代选城熵均值为{entropy[0][1]:.3f}与{entropy[1][1]:.3f}，其五十城配对长度差为{pm["mean_delta"]:.3f}。边界截断维持低信息素边的非零概率，同时最好路径沉积会加强集中，两种作用竞争，不能预设最大最小方法必然更分散。蒸发率{rho[0][0]:g}与{rho[-1][0]:g}的独立均值为{rho[0][1]:.3f}和{rho[-1][1]:.3f}。参数图误差线是标准差，三档十次运行不足以确定通用最佳值，也未用测试组反向挑参。'),fig('02_convergence','图4 五十城按代或轮记录的收敛过程与种群边多样性'),fig('05_sensitivity','图5 独立调参实例的关键参数敏感性')
    ]})
    pairrows=[]
    for before,after in [('GA','GA_E'),('GA_E','GA_EL'),('AS','MMAS'),('MMAS','MMAS_L')]:
        p=pair('test50',before,after); pairrows.append([LABEL[before]+'→'+LABEL[after],f'{p["mean_delta"]:.3f}',f'[{p["ci_low"]:.3f}, {p["ci_high"]:.3f}]',f'{p["p_holm"]:.3g}',f'{p["rank_biserial"]:.2f}'])
    sections.append({'title':'4.4 混合优化的消融与补充验证','blocks':[
        para(f'图6给出四组遗传与四组蚁群消融。在五十城固定评价组，加入局搜使精英遗传的平均配对相对长度{direction(pg["relative_improvement_pct"])}{abs(pg["relative_improvement_pct"]):.2f}%，平均时间比为{pg["mean_time_ratio"]:.2f}；最大最小蚁群加入局搜后的变化为{direction(pa["relative_improvement_pct"])}{abs(pa["relative_improvement_pct"]):.2f}%。因此，局部修整本身不会增加已评价候选的长度，也不保证整个群体在固定预算结束时更好：局搜消耗了本可产生新个体或新蚂蚁的次数。'),
        para(f'这一预算竞争可在一百城轨迹中直接验证：混合遗传的最大代数范围为{min(g100)}至{max(g100)}，局搜蚁群的信息素更新步数为{min(a100)}至{max(a100)}。三十个初始个体各需一次完整评价与最多一百次局部候选，完整初始化就可能超过两千次。此时精英保留尚未作用，两个局搜遗传配置相同不能解释成精英无效；蚁群只有一次末尾更新时，也不能把结果归因于更新后的概率学习。'),
        para(f'固定时间组提供不同资源约束。五十城精英遗传均值为{tg["mean"]:.3f}，混合后为{tl["mean"]:.3f}；经典蚁群与混合最大最小蚁群分别为{ta["mean"]:.3f}和{tm["mean"]:.3f}。其中遗传局搜配对变化为{direction(pgt["relative_improvement_pct"])}{abs(pgt["relative_improvement_pct"]):.2f}%。两种预算下结论必须并列阅读：常数规模增量通常较便宜，两类截止制度提供不同的候选数量，评价组则在局搜与群体更新之间直接分配次数。这说明预算定义是结论的一部分，而非可以忽略的实验细节。'),
        para(f'分项计数进一步核对这一解释：五十城混合遗传在评价组平均进行{ge_obj:.1f}次完整路径候选评价和{ge_ls:.1f}次局部候选检查，时间组则为{gt_obj:.1f}次与{gt_ls:.1f}次。局搜并非免费，其代价已经进入两类总量；只是同样一次计数可能读取整条路径或仅四条边。因此两组比较不能相互替代，也不宜用迭代次数统一排行。二边交换配额固定为城市数还偏向先扫描到的边，后续可随机化扫描或采用候选边集，在保持总成本可测的前提下检验扫描顺序的影响。'),
        para(f'时间组{len(timed)}次实际耗时平均{np.mean(timed):.3f}秒，最大{max(timed):.3f}秒；原子操作收尾及调度会越过截止，所得比较属于软时间上限，不能解释为严格等时。'),
        table('表4 五十城固定评价预算的配对比较', ['配置变化','均值差','95%差值区间','校正p值','秩效应'],pairrows),fig('03_ablation','图6 五十城固定评价与固定时间预算消融'),
        para(f'针对初始化不足，另追加一百城、二万次评价、十个配对种子的验证，表5保留全部结果，未并入预先设计的主组。精英遗传与混合遗传均值为{vmeans["GA_E"]:.3f}与{vmeans["GA_EL"]:.3f}，两组局搜蚁群为{vmeans["AS_L"]:.3f}与{vmeans["MMAS_L"]:.3f}。表中实际最大步数表明机制得以展开，而非只完成种群初始化。该补充排除了“两千预算根本未进入多代”的解释障碍，但一个实例的后验验证仍不能确立普遍因果关系。应进一步调整局搜配额并增加独立实例，识别搜索深度与全局探索的交互。'),
        para(f'多代展开后混合遗传仍较差，因此初始化不足并非唯一解释。分项记录显示，混合组完整候选平均只有{vobj["GA_EL"]:.0f}个，精英组为{vobj["GA_E"]:.0f}个；局搜继续占据大量计数。增加总预算并没有自动解决探索机会的分配问题，后续应改变局搜频率或只优化少量精英。这个负结果针对当前配额与扫描策略，不能推广为二边交换邻域本身无效。'),
        table('表5 一百城二万次评价的补充验证', ['配置','均值','标准差','平均秒数','步数下限','成功数'],vrows)
    ]})
    sections.append({'title':'4.5 神经与强化学习及失败分析','blocks':[
        para(f'图7将能量与原始合法率分开。固定二值权重后，约束权重为{hv[0]:g}、{hv[1]:g}、{hv[2]:g}时，八城原始合法率分别为{hr[0]:.0f}%、{hr[1]:.0f}%、{hr[2]:.0f}%。能量降低只说明连续系统向其能量的低处移动；约束、二值项与距离项可以互相补偿，不能推出阈值矩阵必为排列，更不能推出路线全局最优。非法输出被修复后的长度可用于工程比较，却同时包含修复规则贡献。若进一步改进，应分别考察约束调度和解码策略，而不是只提高能量曲线的平滑程度。'),
        table('表6 小规模网络原始合法性与Q学习评估', ['城市数','网络原始合法','网络合法或修复误差%','Q策略误差%','训练秒数','评估毫秒'],neural_rows),fig('06_hopfield','图7 八城种子0的能量轨迹与十种子的原始合法率'),
        para(f'图8左图对种子零按五十回合窗口汇总真实训练回报，右图为训练后贪心评估误差。独立调参中，学习率{qa[0][0]:g}与{qa[-1][0]:g}对应长度{qa[0][1]:.3f}与{qa[-1][1]:.3f}，探索衰减{qd[0][0]:g}与{qd[-1][0]:g}对应{qd[0][1]:.3f}与{qd[-1][1]:.3f}。本组未衰减配置较弱，持续高探索可能分散有限回合的价值更新；尚未测量逐状态动作覆盖，不能将其写成已证实原因。训练回报还混入探索动作，不必单调提高。表6区分训练和评估时间，避免将一次极短策略查询与从头搜索的成本混作同一指标。'),
        para('未达到预期的现象分属不同层次：原始矩阵不合法是模型与解码问题；低预算未启动多代是实验资源限制；运行到截止边界抛异常则是程序错误。首次正式批次曾暴露退火检查预算与实际评价之间的时间竞态，已停止、增加确定性回归测试并从头重跑，原始中断记录仍保存。失败数据不以最优成绩代替，修复后的正式组也不混入旧数据。数据清理只区分运行状态，所有统计均从保存的路径及记录计算。'),fig('07_qlearning','图8 种子0的Q学习训练窗口回报及十种子的策略误差')
    ]})
    return {'title':'第四章 实验结果与科学分析','sections':sections}


if __name__=='__main__': compose()
