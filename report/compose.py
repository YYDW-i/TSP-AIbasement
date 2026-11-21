"""从保存的课程实验与前沿同实例实测生成报告，不在组稿时运行求解。"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from experiments.run import read_records

ROOT = Path(__file__).resolve().parents[1]
FRONTIER_METHODS = ['NN', 'NN+2opt', 'DECODE', 'DECODE+2opt', 'GA_E', 'GA_E+2opt',
                    'AS', 'AS+2opt', 'DEITSP4', 'DEITSP4+2opt', 'DEITSP16', 'DEITSP16+2opt']
FRONTIER_LABEL = {
    'NN': '最近邻', 'NN+2opt': '最近邻+2-opt', 'DECODE': '无学习解码',
    'DECODE+2opt': '无学习解码+2-opt', 'GA_E': '精英遗传', 'GA_E+2opt': '精英遗传+后处理',
    'AS': '经典蚁群', 'AS+2opt': '经典蚁群+后处理', 'DEITSP4': 'DEITSP 4步',
    'DEITSP4+2opt': 'DEITSP 4步+2-opt', 'DEITSP16': 'DEITSP 16步',
    'DEITSP16+2opt': 'DEITSP 16步+2-opt',
}


def para(text): return {'type': 'paragraph', 'text': text}
def eq(text, number): return {'type': 'equation', 'text': text, 'number': str(number)}
def fig(name, caption, folder='full'):
    return {'type': 'figure', 'path': f'figures/{folder}/{name}.png', 'caption': caption}
def table(caption, headers, rows):
    return {'type': 'table', 'caption': caption, 'headers': headers, 'rows': rows}
def section(title, *blocks): return {'title': title, 'blocks': list(blocks)}


def load_frontier_data(root=ROOT):
    """结果不齐则停止，避免覆盖成一份没有真实前沿实验的最终稿。"""
    directory = root / 'results/frontier_compare'
    required = ['runs.csv', 'instance_summary.csv', 'summary.csv', 'paired.csv',
                'environment.json', 'reference.json', 'instances.json']
    missing = [name for name in required if not (directory / name).is_file()]
    if missing:
        raise FileNotFoundError('前沿实测尚未齐备，暂不覆盖报告：' + ', '.join(missing))
    data = {name: pd.read_csv(directory / f'{name}.csv')
            for name in ['runs', 'instance_summary', 'summary', 'paired']}
    for name in ['environment', 'reference', 'instances']:
        data[name] = json.loads((directory / f'{name}.json').read_text(encoding='utf-8'))
    config = directory / 'config.json'
    data['config'] = json.loads(config.read_text(encoding='utf-8')) if config.exists() else {}
    jobs = directory / 'jobs.json'
    data['jobs'] = json.loads(jobs.read_text(encoding='utf-8')) if jobs.exists() else {}
    if data['jobs'].get('status') != 'complete':
        raise ValueError('前沿任务尚未完整结束，暂不覆盖正式报告')
    references = data['reference']
    if not references or not all(r.get('metadata', {}).get('optimal') is True
                                 and r['metadata'].get('status') == 0
                                 and r['metadata'].get('mip_gap', 1) <= 1e-8 for r in references):
        raise ValueError('前沿参考尚未全部取得最优性证书')
    with gzip.open(directory / 'raw.jsonl.gz', 'rt', encoding='utf-8') as stream:
        data['raw'] = [json.loads(line) for line in stream if line.strip()]
    runs = data['runs']
    needed = {'instance', 'method', 'seed', 'length', 'optimal_length', 'gap_pct', 'elapsed', 'valid', 'postprocess_seconds'}
    if not needed.issubset(runs.columns):
        raise ValueError(f'前沿runs.csv缺列：{sorted(needed - set(runs.columns))}')
    if set(FRONTIER_METHODS) - set(runs.method):
        raise ValueError('前沿实验缺少预定方法')
    if not runs.valid.astype(str).str.lower().isin(['true', '1']).all():
        raise ValueError('前沿结果包含非法路线，应先完成审计')
    if not np.isfinite(runs[['length', 'optimal_length', 'gap_pct', 'elapsed']].to_numpy(float)).all():
        raise ValueError('前沿结果包含非有限数值')
    if (runs.optimal_length <= 0).any() or (runs.gap_pct < -1e-6).any():
        raise ValueError('前沿最优参考或Gap不一致')
    instances = data['instance_summary']
    expected = set(instances.instance.unique())
    for method in FRONTIER_METHODS:
        rows = instances[instances.method == method]
        if set(rows.instance) != expected or rows.instance.duplicated().any():
            raise ValueError(f'{method}的实例聚合不齐备')
    data['n_instances'] = len(expected)
    return data


def front_stat(frontier, method):
    rows = frontier['summary'][frontier['summary'].method == method]
    if len(rows) != 1: raise ValueError(f'统计缺失或重复：{method}')
    return rows.iloc[0]


def instance_difference(frontier, lhs, rhs):
    values = frontier['instance_summary'].pivot(index='instance', columns='method', values='mean_gap_pct')
    return (values[lhs] - values[rhs]).to_numpy(float)


def difference_words(value):
    if abs(value) < .005: return '相差不足0.01个百分点'
    return ('低' if value < 0 else '高') + f'{abs(value):.2f}个百分点'


def introduction():
    return {'title': '第一章 应用问题与研究目标', 'blocks': [
        para('仓储巡检与物流站点访问都涉及访问次序。本文把场景抽象为标准对称旅行商问题：给定城市及固定对称距离，寻找恰好访问每座城市一次并返回起点的最短闭环。它描述单条路线的次序优化，不含车辆容量、时间窗和动态路况。二维坐标提供几何结构，距离规则决定优化目标，因而随机欧氏实例与标准取整实例分别评分。'),
        para('这一问题既能用离散搜索逐步构路，也能把排列约束嵌入神经能量，或通过进化、信息素反馈及试错学习改善决策。课程第1讲将这些列为人工智能的重要实现途径[13]。本文不以方法数量衡量完成度，而比较同一目标在不同表示下的可行性、求解质量与资源开销，并说明课程原理怎样被适配到具体问题。'),
        para('研究集中回答三个问题：状态和约束表示为何影响搜索效率与合法性；局部搜索改善当前路径，为何未必改善受限预算下的整体求解；预训练神经求解器在同一批新实例上表现如何，其收益来自预测、解码还是后处理。小规模精确结果建立校验基准，课程实验揭示机制边界，新增独立实例检验DEITSP真实推理。所有组合均为已有技术的工程实现，不宣称原创算法。'),
        para('应用价值在于说明何时应选可校验搜索、简单局部改进或带训练先验的求解器，并把选择理由落实为可重复的数据，而不是只提供一条看似较短的路线。'),
    ]}


def methods_chapter():
    return {'title': '第二章 课程技术方案与科学依据', 'sections': [
        section('2.1 统一目标与课程实现路径',
            eq('L(π) = Σₜ d(πₜ, π₍ₜ₊₁₎),    πₙ = π₀', 1),
            para('排列π必须覆盖全部城市且无重复，最后一条边计入回程。统一评价器独立检查合法性与闭环长度，避免把不同表示的内部目标直接比较。最近邻提供距离先验，二边交换通过反转一段次序替换两条边；模拟退火允许概率接受变差路线[1—2]。这些是比较基线，Held–Karp动态规划仅作小规模最优参考[3]。表1对应课程实现途径、核心模型及优化学习规则。'),
            table('表1 课程原理到TSP模型与更新机制的对应', ['课程实现途径', '核心模型', '优化或学习规则'], [
                ['符号搜索（第4讲）', '访问集合与当前位置', 'A*、MST可采纳下界'],
                ['连接主义（第3讲）', '城市—位置活动矩阵', '能量动力学、约束惩罚'],
                ['进化计算（第5讲）', '合法排列种群', '选择、OX交叉、变异、精英'],
                ['群智能（第6讲）', '信息素图、随机键群体', '蒸发沉积与界限、速度更新'],
                ['强化学习（第7讲）', '含访问历史的状态与动作', 'Q更新、动作掩码、探索衰减'],
            ])),
        section('2.2 状态、约束与序贯决策',
            eq('f(s) = g(s) + h(s)', 2),
            para('第4讲PDF第50—51、59—65页讨论A*与可采纳性[15]。本项目固定起点，以当前城市和已访问集合建状态；下界取未访问城市的最小生成树，加当前位置接入边及返回起点边。任一完成路线都承担这些连接成本，故不会高估；未访问集合为空时直接计回程。MST是依据课内原理设计的TSP适配，不是课件现成公式[4]。'),
            eq('E = A C(V)/2 + B ΣV(1−V)/2 + D L(V) + T H(V)', 3),
            para('第3讲PDF第87—90页用城市—位置矩阵说明TSP能量[14]。本实现采用连续变体：行列平方约束C要求每城、每位置各出现一次，二值项推动活动趋近零或一，距离项L鼓励短边，负二元熵H对应连续响应。膜电位积分并回溯步长检查能量不增；它依据课程模型适配，没有逐式复现课件第89页。阈值化后仍须检查排列，非法输出的指派修复与原始合法率分开统计[5]。'),
            eq('Q(s,a) ← Q(s,a) + α[r + max Q(s′,a′) − Q(s,a)]', 4),
            para('Q学习依据第7讲PDF第23—32页的状态、回报与价值更新[18]。状态含当前位置与访问集合，动作掩码排除已访问城市；奖励为负边长，末步再减回程，折扣取一，使完整回报等于负闭环长度。项目在课件简化替换式上加入学习率α平滑；终止后继价值为零，不对空动作集求最大。训练后单独评估无探索策略；它是同实例表格学习，不是跨实例通用模型[6]。')),
        section('2.3 群体优化与前沿拓展',
            para('第5讲PDF第48—57页强调表示、选择、算子及探索开发[16]。GA用锦标赛选择、OX顺序交叉与交换变异：保留一段并按另一父本相对次序补齐，后代天然为合法排列。OX是为TSP选择的适配算子，精英与有限2-opt分别开关形成消融。边多样性记录结构趋同，但趋同不等于已陷入局部最优[7]。'),
            eq('p(i→j) ∝ τᵢⱼᵅ(1/dᵢⱼ)ᵝ,    τ ← (1−ρ)τ + Δτ', 5),
            para('第6讲PDF第32—35、40页直接讲AS与MMAS[17]。AS全蚂蚁沉积，MMAS改为历史最好沉积并截断上下界；ρ统一指蒸发率，上界取Q除以ρ与最好长度之积，下界为上界除以两倍城市数。本变体未实现重启或沉积对象切换，AS到MMAS同时改变两项机制，不能只归因于边界[8—9]。PSO保留连续速度更新，用随机键排序生成排列；这是课内连续模型的离散适配，小位移未必平滑改变路径[10]。DEITSP使用离线学得的边结构先验，经扩散推理和解码构路，属于课外拓展[11]。'),
            para('方案的合理性来自表示与问题结构相匹配。排列编码和动作掩码直接排除重复访问，网络能量则把硬约束转为软惩罚，必须检验离散输出；两者获得可行解的机制不同。动态规划与Q表都区分访问历史，状态随子集数量增长；Hopfield活动数量按城市数平方增长，却不保证找到能量的全局最低点。有限群体避免枚举全部状态，但仍需足够多的候选探索。故精确、能量和学习实验分规模安排，不能强迫全部方法同规模排名。'),
            para('遗传局搜与信息素界限选作优化对象，是因为它们分别改变局部开发份额和群体反馈，能够设计开关对照并记录实际执行机会。参数组只改一项、使用独立点集，避免为解释测试结果反向挑参；细参数与全部配置保存在项目文件中。')),
    ]}


def design_chapter(frontier, env):
    budget = frontier.get('config', {}).get('locked_seconds', 1.)
    return {'title': '第三章 实验设计与评价口径', 'blocks': [
        para(f'课程主组在Windows、Python {env["python"].split()[0]}、NumPy {env["numpy"]}下串行运行，处理器为i5-13450HX。PCG64固定种子生成六至一百城实例，调参与测试点集分离，精确算法限于六至十二城。eil51、berlin52、kroA100按TSPLIB逐边欧氏距离加零点五取整，官方最优值经路径复算[12]；随机实例保留实数欧氏距离。'),
        para('常规随机方法每固定实例运行二十种子，神经及参数组十种子，确定性基线一次。课程组分别设两千次共同计数及零点二秒软时限，完整路径评价与2-opt增量候选各计一次，二者成本不同。保存实际代数、构路数与局搜份额，初始化和局搜均计时。主组配对检验采用符号秩与Holm校正，推断仅限固定实例的种子波动。'),
        para(f'新增比较采用{frontier["n_instances"]}个自建TSP20点集，其中编号零沿用旧test20，其余由独立种子生成，并非官方测试集。共享坐标与float64欧氏评分，混合整数规划验证最优参考。GA_E、AS各三种子、每次{budget:g}秒CPU预算；DEITSP四步和十六步各三种子，在GPU推理并分记各阶段时间，加载与预热单列。先每实例内平均，再跨实例配对，三种子不等于三个独立问题；无学习解码检验规则自身贡献。'),
        para('新增后处理对同一基础路线使用同一首改进2-opt，完整扫描无改进才自然结束，额外时间计入总成本，区别于旧群体内部受限局搜。Gap均依据已验证最优值。CPU搜索和GPU推理的时间是本机工程指标，不代表等算力；训练未重跑，权重指纹、设备与适配随结果保存。'),
        para('最优参考须同时通过路线复算和求解器最优状态、上下界差检查；近似解仅合法不算完成认证。新增差值区间用实例级重采样，标准差区分跨实例难度与实例内随机波动，不以六十次运行制造更大的独立样本量。'),
    ]}


def results_chapter(stat, runs, pair, good, LABEL=None, table=table, fig=fig, para=para):
    exact = [r for r in good if r['group'] == 'exact']
    exact_rows = []
    for n in [6, 8, 10, 12]:
        rr = {r['algorithm']: r for r in exact if r['n'] == n}
        exact_rows.append([n, f'{rr["HK"]["length"]:.6f}', rr['A0']['metadata']['expanded'],
                           rr['AMST']['metadata']['expanded'], f'{rr["A0"]["elapsed"]:.5f}', f'{rr["AMST"]["elapsed"]:.5f}'])
    h12, a0, am = [next(r for r in exact if r['algorithm'] == a and r['n'] == 12) for a in ['HK', 'A0', 'AMST']]
    nn, opt, ac, ga, ps = [stat('test50', a) for a in ['NN', '2opt', 'AS', 'GA_E', 'PSO']]
    def sensitivity(algorithm, key, values):
        return [float(np.mean([r['length'] for r in good if r['group'] == 'sensitivity'
                               and r['algorithm'] == algorithm and r['params'].get(key) == v])) for v in values]
    mutation = sensitivity('GA', 'mutation_rate', [.05, .2, .6])
    psos = sensitivity('PSO', 'inertia', [.3, .7, .95])
    pe, pm = pair('test50', 'GA', 'GA_E'), pair('test50', 'AS', 'MMAS')
    pg, pgt = pair('test50', 'GA_E', 'GA_EL'), pair('test50', 'GA_E', 'GA_EL', 'main_time')
    g, gt, get = stat('test50', 'GA_EL'), stat('test50', 'GA_EL', 'main_time'), stat('test50', 'GA_E', 'main_time')
    def mean_meta(records, key): return float(np.mean([r['metadata'][key] for r in records]))
    er, tr = runs('test50', 'GA_EL'), runs('test50', 'GA_EL', 'main_time')
    budget_rows = []
    for group, budget in [('main_eval', '2000次计数'), ('main_time', '0.2秒')]:
        for algorithm, label in [('GA_E', '精英遗传'), ('GA_EL', '群体内混合遗传')]:
            s, rr = stat('test50', algorithm, group), runs('test50', algorithm, group)
            budget_rows.append([budget, label, f'{s["mean"]:.3f}', f'{mean_meta(rr,"objective_evaluations"):.1f}',
                                f'{mean_meta(rr,"local_search_evaluations"):.1f}', f'{s["mean_seconds"]:.4f}'])
    validation = pd.read_csv(ROOT / 'results/validation/diagnostics.csv')
    vm, vg = validation.groupby('algorithm').length.mean(), validation.groupby('algorithm').complete_generations.min()
    hop = [r for r in good if r['group'] == 'sensitivity' and r['algorithm'] == 'Hopfield']
    rates = [np.mean([r['metadata']['raw_valid'] for r in hop if r['params']['penalty'] == v]) * 100 for v in [.5, 2., 8.]]
    neural_rows = []
    for n in [6, 8, 10]:
        hr, qr = runs(f'test{n}', 'Hopfield', 'neural'), runs(f'test{n}', 'Q', 'neural')
        neural_rows.append([n, f'{sum(r["metadata"]["raw_valid"] for r in hr)}/{len(hr)}',
                            f'{np.mean([r["gap_pct"] for r in hr]):.2f}', f'{np.mean([r["gap_pct"] for r in qr]):.2f}',
                            f'{np.mean([r["metadata"]["training_seconds"] for r in qr]):.3f}'])
    return {'title': '第四章 课程实验结果与原因分析', 'sections': [
        section('4.1 表示、先验与搜索效率',
            para(f'表2中动态规划、零启发和MST启发均得到相同最优长度。十二城长度为{h12["length"]:.6f}，零启发扩展{a0["metadata"]["expanded"]}个节点，MST仅{am["metadata"]["expanded"]}个。有效下界把不可能优于当前候选的状态延后或排除，表明课程启发式在该实例确实减少无效扩展；时间也下降，但比例受下界计算与缓存影响。它没有改变集合状态指数增长的性质，不能由十二城结果外推百城精确求解能力。'),
            table('表2 小规模精确交叉验证（两种A*与动态规划同值）', ['城市数', '最优长度', '零启发扩展', 'MST扩展', '零启发秒数', 'MST秒数'], exact_rows),
            para(f'五十城固定计数组中，最近邻长度{nn["mean"]:.3f}，受限2-opt后{opt["mean"]:.3f}，经典蚁群均值{ac["mean"]:.3f}，精英遗传{ga["mean"]:.3f}，随机键粒子群{ps["mean"]:.3f}。最近邻与蚁群直接利用短边信息，随机排列群体需先从大量交叉边中寻找结构。起点和每候选开销不同，故这里只能判断配置在本预算下的实用表现，不能把差距全部归给范式。标准实例也未给出统一赢家：本组eil51以退火均值较短，berlin52与kroA100以AS较短，完整结果保存在统计文件。'),
            para('同一规模还有不同几何难度，三个随机实例的规模变化同时改变点集。精确状态复杂度与群体表示的内存差异可由模型解释，具体质量下降却不能只由三个点归因于规模。验证需每个规模多个独立点集，并在相同成本下重复。这也是新增组改用独立实例而不只增加种子的原因。')),
        section('4.2 参数与群体反馈为何没有单调收益',
            para(f'图1使用独立调参点集，每档十种子。GA变异率0.05、0.2、0.6对应均值{mutation[0]:.3f}、{mutation[1]:.3f}、{mutation[2]:.3f}，呈非单调。过少变异可能缺乏新边，过多又可能破坏已保留结构，中档在此例取得较好平衡；但三个档位与一个点集不能确定通用最佳参数。PSO惯性0.3、0.7、0.95对应{psos[0]:.3f}、{psos[1]:.3f}、{psos[2]:.3f}。大惯性较差与随机键扰动不平滑相容，因未测排序翻转率，尚不能确认机制。'),
            para(f'精英机制降低五十城群体边多样性，但GA到GA_E的均值差为{pe["mean_delta"]:.3f}，Holm校正p值{pe["p_holm"]:.3f}，不足以支持稳定提升，也不能证明等效。AS到MMAS差为{pm["mean_delta"]:.3f}，差值区间跨零。最好沉积增强集中、下界保留弱边机会，两种作用可以竞争；对照同时改变沉积对象与界限，不能声称已分离上下界的独立作用。下一步应分别只改沉积对象或截断，结合选城熵与更新后构路检查。'),
            para(f'AS在五十城的种子标准差为{ac["std"]:.3f}，GA_E为{ga["std"]:.3f}。这说明本点集上前者重复结果更集中，不能把只运行一次的确定性最近邻称为统计上更稳定。收敛曲线变平也可能是预算不足、群体趋同或暂时没有更优候选，应同时读多样性、轨迹长度和种子波动，而不是自动写成陷入局部最优。'),
            para('蒸发率的三档变化没有产生数量级差异，与变异率和惯性效应大小也不能直接跨算法相比：它们的搜索轨迹与初始质量不同。有效的参数分析应先指出本组变化方向，再说明保留历史与增加探索的竞争，并提出能区分替代解释的验证。仅增加一张参数曲线，不会自动建立因果机制。'),
            fig('05_sensitivity', '图1 独立调参实例的参数效应；误差线为种子标准差')),
        section('4.3 局部修整与全局探索的预算竞争',
            para(f'局搜对当前路线只接受缩短操作，却不保证整个限额求解器更优。图2与表3中，五十城精英遗传在计数组均值{ga["mean"]:.3f}，群体内混合后{g["mean"]:.3f}，配对相对长度平均升高{abs(pg["relative_improvement_pct"]):.2f}%。改为零点二秒后，均值从{get["mean"]:.3f}降至{gt["mean"]:.3f}，配对平均降低{pgt["relative_improvement_pct"]:.2f}%。两种资源约束产生反转，必须把优化规则及成本制度合起来解释。'),
            table('表3 五十城遗传局搜的预算分解（各20种子）', ['预算', '配置', '平均长度', '完整候选', '局搜候选', '秒数'], budget_rows),
            para(f'计数组混合遗传完整候选平均{mean_meta(er,"objective_evaluations"):.0f}个、局搜候选{mean_meta(er,"local_search_evaluations"):.0f}个；时间组分别{mean_meta(tr,"objective_evaluations"):.1f}与{mean_meta(tr,"local_search_evaluations"):.1f}。完整评价读取整条路径，增量检查仅看四条边，却被各记一单位。局搜用尽计数时，减少的是产生新个体的机会，不是已接受的交换使路线变长。因此“同样两千评价”并不代表同等计算量；固定时间更接近本机在线成本，但原子操作收尾仍会软超时。'),
            para('一百城旧计数组更加直接：局搜遗传只生成二十个初始个体，三十个种群尚未初始化完，完整代数为零；局搜蚁群只在结尾更新一次信息素，没有后续采样。此时比较精英开关或AS/MMAS不能检验跨代保留和概率反馈。保留结果能发现设计问题，却不应当作算法机制失效的证据。'),
            para('三十个初始个体若每个都检查至多一百个局部候选，理论上初始化便可能超过两千计数。因预算从程序开始统一计入，短预算下观察到的相同配置结果是执行路径相同，不是精英保留或信息素界限理论上无效。设计消融时应先看机制是否发生，再讨论质量差，不能仅比较算法名字。'),
            para(f'另追加一百城、两万次计数、十种子的事后验证。精英与混合遗传均值{vm["GA_E"]:.3f}、{vm["GA_EL"]:.3f}，分别完成至少{int(vg["GA_E"])}与{int(vg["GA_EL"])}个完整代；后者仅评价199条完整路线，局搜检查19801次。AS_L、MMAS_L均经历九个完整群体轮及更新后再次构路，均值{vm["AS_L"]:.3f}、{vm["MMAS_L"]:.3f}。这排除了完全未启动机制的障碍，仍未控制探索份额，不能证明邻域本身有害。'),
            para('改进应针对份额：降低群体内局搜频率，只修整少量精英，或放到最终输出后。后一方案能让同一路径直接配对，又不截断群体搜索；新增组据此检验局部改进空间。它没有替代旧消融，也不等于群体内融合已经改善。后续应在多个独立点集绘制时间质量曲线，区分初始化、探索深度和局搜强度的交互。'),
            para('局搜候选固定顺序还可能使有限配额偏向先扫描的边。把配额简单加大只能改变深度，不会检验扫描偏差；可在同一份额下随机化边顺序或使用近邻候选集，再对比接受交换数与最好长度。此建议直接来自当前实现的截断方式，尚未运行，因此不能列作本次已获得的优化收益。'),
            fig('03_ablation', '图2 五十城四组GA与四组蚁群的双预算结果；误差线为种子标准差')),
        section('4.4 能量可行性与有限回合学习的边界',
            para(f'图3固定二值项，仅改变八城约束惩罚0.5、2、8，原始合法率{rates[0]:.0f}%、{rates[1]:.0f}%、{rates[2]:.0f}%。低惩罚允许距离和二值项补偿约束违反，提高惩罚后本组可行性改善；但表4神经主组虽都输出合法排列，平均误差仍随实例从六城到十城增大。能量下降、阈值排列可行、路线最优是三个不同命题。非法输出修复后评分包含指派贡献，原始合法率始终单列。'),
            table('表4 同实例网络与Q策略的边界（各10种子）', ['城市数', 'Hopfield原始合法', 'Hopfield平均Gap%', 'Q平均Gap%', 'Q训练秒数'], neural_rows),
            para('Q学习六城达到最优，八城和十城仍有明显误差；固定五千回合不随集合状态空间同步增长，有限探索覆盖可能不足。训练回报混有探索动作，不能当作最终贪心策略质量。独立调参中提高学习率、衰减探索可改善部分结果，但未记录逐状态访问，覆盖不足仍是待验证解释。训练秒数与极短的策略查询应分开，不能只以查询时间宣传学习比从头搜索更快。'),
            para('惩罚加大也不应无限推高：当约束已满足，继续增强可能主要改变动力学尺度和数值步长，而非自动缩短路线。本组只有三个档位，较高两档都合法，下一步应同时记录回溯次数、距离项与约束项，而不是只追求更低总能量。对Q学习同样要比较相同训练成本下的策略，训练中偶然发现的最好路线不能冒充最终价值表的决策能力。'),
            para('负结果分别涉及表示约束、资源份额和有限训练，不是一种统一的“算法失败”。截止竞态曾使旧批次中断，修复后已整批重跑，原记录保留；它属于程序问题，不用于解释算法质量。接下来应先测合法性与动作覆盖，再改惩罚调度或探索，避免把曲线更平滑当成模型改善。'),
            fig('06_hopfield', '图3 Hopfield能量轨迹与十种子的原始合法率；能量不等于路线长度')),
    ]}


def frontier_chapter(frontier):
    s = lambda method: front_stat(frontier, method)
    s4, s16, p4, p16 = [s(m) for m in ['DEITSP4', 'DEITSP16', 'DEITSP4+2opt', 'DEITSP16+2opt']]
    nn, greedy, ga, ants = [s(m) for m in ['NN+2opt', 'DECODE', 'GA_E', 'AS']]
    delta = instance_difference(frontier, 'DEITSP16', 'DEITSP4')
    post_delta = instance_difference(frontier, 'DEITSP16+2opt', 'NN+2opt')
    model_post = instance_difference(frontier, 'DEITSP16+2opt', 'DEITSP16')
    rows = [[FRONTIER_LABEL[m], f'{s(m).mean_length:.4f}', f'{s(m).mean_gap_pct:.3f}±{s(m).std_gap_pct:.3f}',
             f'{s(m+"+2opt").mean_gap_pct:.3f}±{s(m+"+2opt").std_gap_pct:.3f}',
             f'{s(m).mean_elapsed:.4f}', f'{s(m+"+2opt").mean_postprocess_seconds:.4f}']
            for m in ['NN', 'DECODE', 'GA_E', 'AS', 'DEITSP4', 'DEITSP16']]
    counts = frontier['runs'].groupby('method').candidate_count.mean()
    jobs, environment = frontier['jobs'], frontier['environment']
    steps_pair = frontier['paired'][(frontier['paired'].lhs == 'DEITSP16') & (frontier['paired'].rhs == 'DEITSP4')].iloc[0]
    ants_pair = frontier['paired'][(frontier['paired'].lhs == 'DEITSP16+2opt') & (frontier['paired'].rhs == 'AS+2opt')].iloc[0]
    interval_comment = ('各实例均无差异，区间退化为零；这是本组输出一致，不是任意输入上等效的证明。' if np.all(abs(delta) < 1e-8) else
                       '区间跨零，现有样本不足以确认步数产生稳定质量差异。'
                        if steps_pair.ci_low <= 0 <= steps_pair.ci_high else
                        '区间未跨零，差异在此批实例较一致，但不能外推其他规模和分布。')
    step_post_delta = float(p16.mean_gap_pct - p4.mean_gap_pct)
    if abs(step_post_delta) + .005 < abs(float(delta.mean())):
        interaction = '后处理缩小了两档差距，说明局部修整吸收了部分初始质量差异。'
    elif abs(step_post_delta) > abs(float(delta.mean())) + .005:
        interaction = '后处理没有缩小两档差距，初始结构可能使局搜进入不同邻域，需更多实例确认。'
    else:
        interaction = '后处理也未拉开两档差距，额外推理在本组未转化为质量收益。'
    learned_comment = ('解码阶段已超过无学习规则，支持预训练边结构在本组提供额外信息。'
                       if s16.mean_gap_pct < greedy.mean_gap_pct - .005 else
                       '解码阶段没有明显超过无学习规则，现有数据不支持把质量收益全部归给网络。')
    raw4 = {(r['instance'], r['seed']): r for r in frontier['raw'] if r['method'] == 'DEITSP4'}
    raw16 = {(r['instance'], r['seed']): r for r in frontier['raw'] if r['method'] == 'DEITSP16'}
    common = sorted(raw4.keys() & raw16.keys())
    same_routes = sum(raw4[key]['route'] == raw16[key]['route'] for key in common)
    first_choices = [sum(r['metadata'].get('chosen_candidate') == 0 for r in records.values())
                     for records in [raw4, raw16]]
    return {'title': '第五章 预训练DEITSP的同实例实测', 'sections': [
        section('5.1 真实推理流程与比较',
            para('本次加载官方TSP20权重，固定源码提交d6f128b6，严格核对网络参数，GPU执行真实扩散推理。为兼容当前环境，适配器调用未改动的网络、扩散源码及官方NumPy解码，未重建旧训练框架。每次从热图候选中选解码最短者；这是有记录的推理兼容适配，不等于完整训练复现。无学习解码保留规则、去除预训练预测，帮助区分先验与后处理贡献。'),
            para(f'表5与图4汇总{frontier["n_instances"]}个实例种子均值。四步、十六步平均Gap均为{s16.mean_gap_pct:.4f}%，精英遗传与AS为{ga.mean_gap_pct:.2f}%、{ants.mean_gap_pct:.2f}%，最近邻完整2-opt为{nn.mean_gap_pct:.2f}%。十六步相较无学习解码误差{difference_words(float(s16.mean_gap_pct-greedy.mean_gap_pct))}。质量收益伴随成本：最近邻2-opt仅{nn.mean_elapsed:.4f}秒，不能宣称模型整体更快。'),
            para(f'无学习组给同一官方解码器输入常数热图，仍保留距离启发，因此不是完全随机构路。{learned_comment}但模型有多个候选而常数组只有一个，这个对照检验整条预测解码流程，不是严格控制候选数量后的纯网络因果效应。'),
            table('表5 TSP20基础输出及同路径后处理（Gap均值±跨实例标准差，耗时为秒）', ['基础方法', '基础平均长度', '基础Gap%', '后处理Gap%', '基础秒数', '额外2-opt'], rows),
            fig('quality_time', '图4 同实例质量与本机端到端时间；CPU与GPU为不同硬件配置', 'frontier_compare')),
        section('5.2 后处理、步数和实际成本',
            para(f'官方评价本含2-opt，本次先保存无局搜解码，再统一首改进后处理。图5十六步Gap由{s16.mean_gap_pct:.4f}%降至{p16.mean_gap_pct:.4f}%，额外{p16.mean_postprocess_seconds:.4f}秒，仅{int((model_post < -1e-8).sum())}个实例改善。相较最近邻2-opt误差{difference_words(float(post_delta.mean()))}；与AS后处理比较的校正p值{ants_pair.p_holm:.3f}，未支持稳定优于充分运行蚁群。剩余邻域空间很小，不等于所有路线都已全局最优。'),
            para(f'图6四步与十六步在{int((abs(delta) <= 1e-8).sum())}个实例持平，后处理Gap同为{p16.mean_gap_pct:.4f}%。实际产生{counts["DEITSP4"]:.0f}与{counts["DEITSP16"]:.0f}个热图候选，但平均端到端时间从{s4.mean_elapsed:.3f}增至{s16.mean_elapsed:.3f}秒，约{float(s16.mean_elapsed/s4.mean_elapsed):.2f}倍。{interaction}步数同时改变候选数量，后续还需控制采样规模，不能把一组结果当通用最佳设置。'),
            para(f'逐项核对{len(common)}个同实例同种子组合，{same_routes}组最终路线完全相同；两档分别{first_choices[0]}、{first_choices[1]}次选中首张热图。后续候选从未更短，说明本组保留全部中间预测时，首张已决定输出，后续计算仅增加成本；更难点集或更大规模是否仍冗余，尚无证据。'),
            para(f'实例级配对差的百分之九十五重采样区间为[{steps_pair.ci_low:.2f}, {steps_pair.ci_high:.2f}]个百分点，负值表示十六步更好。{interval_comment}这里按实例重采样，没有把同一点集的三个种子作为三个独立问题；跨实例标准差也包含问题难度，不能误读为模型随机稳定性。'),
            para(f'实测设备为{environment["gpu"]}，PyTorch {environment["packages"]["torch"]}、CUDA {environment["cuda"]}；模型加载{jobs["load_seconds"]:.3f}秒，独立点集预热{jobs["warmup_seconds"]:.3f}秒，均未摊入表5。图6把主要阶段拆开，若反复求解可复用加载成本；单次调用则应考虑冷启动。本组串行逐实例计时，没有实际测量批量加速。'),
            para('时间包含输入、GPU预测、CPU解码与局搜，硬件差异不能推出算力效率。离线训练由既有权重承载，本项目未测训练成本；同规模均匀点集尚未验证结构化分布与跨规模。进一步应保持解码与评分再改变分布，不能引用论文成绩代替本机结果。'),
            fig('postprocess', '图5 统一2-opt收益与额外时间；误差线为实例级改善量标准差', 'frontier_compare'),
            fig('steps', '图6 四步与十六步的实例级质量及分阶段成本', 'frontier_compare')),
    ]}


def conclusion(frontier):
    s16, p16, nn = [front_stat(frontier, m) for m in ['DEITSP16', 'DEITSP16+2opt', 'NN+2opt']]
    return {'title': '第六章 总结、局限与改进方向', 'blocks': [
        para('本研究把访问次序转化为统一的合法排列与闭环评价，完成课程搜索、神经能量、进化群智能及表格学习的实际比较。最明确的搜索证据是十二城MST与零启发保持同一最优值，扩展由11265降至54。合理下界能够节约搜索，但不消除指数规模限制；很小且要求最优的应用应优先利用精确验证，而非仅选一次最短的随机路线。'),
        para('混合优化取决于资源分配。五十城局搜遗传在共同计数下较差，在固定时间下改善；一百城旧配置未完成初始化，扩大预算后仍只给少量完整候选。结果支持调整局搜份额，不能支持二边交换本身有害。实际应保留充分全局探索，再比较低频精英局搜与最终后处理，并将新增时间计入收益，不能靠增加计算量宣布方法更好。'),
        para('网络与学习表明，可行性和质量必须分开。Hopfield提高约束惩罚能改善原始合法率，合法排列仍可能次优；Q学习六城成功并不保证固定回合适应更大集合状态空间。下一步优先记录约束违反与状态动作覆盖，再调整惩罚或探索，不以能量下降、训练回报提高或完成率代替路线质量。'),
        para(f'前沿拓展完成真实权重推理。DEITSP在{frontier["n_instances"]}个TSP20上平均Gap为{s16.mean_gap_pct:.4f}%，统一2-opt后{p16.mean_gap_pct:.4f}%，最近邻2-opt为{nn.mean_gap_pct:.2f}%。四步与十六步质量相同，后者耗时更长，说明额外推理未必值得；简单2-opt仍是毫秒级基线。预训练、候选解码及局搜共同参与，不能把收益全归网络或只引用前向时间。'),
        para('主要限制是经典主组多为固定点集的种子重复，新增组仅覆盖少量同规模均匀实例，尚未测训练成本。CPU与GPU比较提供工程取舍，未实现等算力。后续优先扩充独立实例与结构化分布，再检验局搜频率和时间质量曲线，最后扩规模与真实批量推理。每步保持统一评分、完整失败记录和实例级配对，检验本次解释能否迁移。'),
        para('课程实践的收获是建立从问题表示、更新机制到可检验结论的链条；选择方法时，应同时回答输出是否可行、质量依据是什么、成本由谁承担。负结果只有在机制真正执行且比较口径清楚时，才能成为后续改进的可靠起点。'),
    ]}


def references():
    return [
        '[1] Croes G A. A Method for Solving Traveling-Salesman Problems. Operations Research,1958,6(6):791–812. DOI:10.1287/opre.6.6.791.',
        '[2] Kirkpatrick S, Gelatt C D, Vecchi M P. Optimization by Simulated Annealing. Science,1983,220:671–680. DOI:10.1126/science.220.4598.671.',
        '[3] Held M, Karp R M. A Dynamic Programming Approach to Sequencing Problems. J SIAM,1962,10(1):196–210. DOI:10.1137/0110015.',
        '[4] Hart P, Nilsson N, Raphael B. A Formal Basis for the Heuristic Determination of Minimum Cost Paths. IEEE TSSC,1968,4(2):100–107. DOI:10.1109/TSSC.1968.300136.',
        '[5] Hopfield J J, Tank D W. “Neural” computation of decisions in optimization problems. Biological Cybernetics,1985,52:141–152. DOI:10.1007/BF00339943.',
        '[6] Watkins C J C H, Dayan P. Q-Learning. Machine Learning,1992,8:279–292. DOI:10.1023/A:1022676722315.',
        '[7] Holland J H. Adaptation in Natural and Artificial Systems. University of Michigan Press,1975.',
        '[8] Dorigo M, Maniezzo V, Colorni A. Ant system: optimization by a colony of cooperating agents. IEEE TSMC B,1996,26(1):29–41. DOI:10.1109/3477.484436.',
        '[9] Stützle T, Hoos H H. MAX–MIN Ant System. Future Generation Computer Systems,2000,16:889–914. DOI:10.1016/S0167-739X(00)00043-1.',
        '[10] Kennedy J, Eberhart R. Particle swarm optimization. ICNN’95,1995,4:1942–1948. DOI:10.1109/ICNN.1995.488968.',
        '[11] Wang M, Zhou Y, Cao Z, et al. An Efficient Diffusion-based Non-Autoregressive Solver for Traveling Salesman Problem. KDD 2025 V.1:1469–1480. DOI:10.1145/3690624.3709343. 官方代码：https://github.com/DEITSP/DEITSP （访问日期2026-11-21）.',
        '[12] Reinelt G. TSPLIB95. https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/ （访问日期2026-11-21）.',
        '[13] 《人工智能基础》课程课件，第1讲Introduction2026，PDF第44—59、63页，本地教学资料，2026.',
        '[14] 《人工智能基础》课程课件，第3讲Artificial Neural Network2026，PDF第71—74、83—91页，本地教学资料，2026.',
        '[15] 《人工智能基础》课程课件，第4讲Search and Problem Solving2026，PDF第14—15、50—51、59—65页，本地教学资料，2026.',
        '[16] 《人工智能基础》课程课件，第5讲Evolutionary Computation 2026，PDF第42—57、71—76页，本地教学资料，2026.',
        '[17] 《人工智能基础》课程课件，第6讲Swarm Intelligence2026，PDF第28—40、46—51页，本地教学资料，2026.',
        '[18] 《人工智能基础》课程课件，第7讲Nouvelle AI2026，PDF第23—32页，本地教学资料，2026.',
    ]


def build_content(root=ROOT):
    frontier = load_frontier_data(root)
    summary = pd.read_csv(root / 'results/full/summary.csv')
    paired = pd.read_csv(root / 'results/full/paired.csv')
    good = [r for r in read_records(root / 'results/full') if r['status'] == 'ok']
    def stat(instance, algorithm, group='main_eval'):
        return summary[(summary.instance == instance) & (summary.algorithm == algorithm) & (summary.group == group)].iloc[0]
    def runs(instance, algorithm, group='main_eval'):
        return [r for r in good if r['instance'] == instance and r['algorithm'] == algorithm and r['group'] == group]
    def pair(instance, before, after, group='main_eval'):
        return paired[(paired.instance == instance) & (paired.before == before) & (paired.after == after) & (paired.group == group)].iloc[0]
    env = json.loads((root / 'results/full/environment.json').read_text(encoding='utf-8'))
    chapters = [introduction(), methods_chapter(), design_chapter(frontier, env),
                results_chapter(stat, runs, pair, good), frontier_chapter(frontier), conclusion(frontier)]
    return dict(title='旅行商问题的课程人工智能方法与预训练模型实测',
                cover_title='旅行商问题的课程人工智能方法\n与预训练模型实测',
                subtitle='人工智能基础课程期末实践报告 2026—2027学年第一学期',
                author='学号：待填写    姓名：待填写', chapters=chapters, references=references())


def body_counts(content):
    counts = {}
    for chapter in content['chapters']:
        blocks = chapter.get('blocks', []) + [b for s in chapter.get('sections', []) for b in s['blocks']]
        counts[chapter['title']] = sum(len(re.findall(r'[\u4e00-\u9fff]', b['text'])) for b in blocks if b['type'] == 'paragraph')
    counts['total'] = sum(counts.values())
    return counts


def compose():
    content = build_content()
    counts = body_counts(content)
    if not 5000 <= counts['total'] <= 6000:
        raise ValueError(f'正文汉字数{counts["total"]}超出5000—6000，暂不覆盖正式报告')
    texts = []
    for chapter in content['chapters']:
        blocks = chapter.get('blocks', []) + [b for s in chapter.get('sections', []) for b in s['blocks']]
        texts.append(chapter['title'] + '\n\n' + '\n\n'.join(b['text'] for b in blocks if b['type'] == 'paragraph'))
    (ROOT / 'report/content.json').write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding='utf-8')
    (ROOT / 'report/正文.txt').write_text('\n\n'.join(texts), encoding='utf-8')
    (ROOT / 'report/word_count.json').write_text(json.dumps(counts, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(counts, ensure_ascii=False))
    return content


if __name__ == '__main__':
    compose()
