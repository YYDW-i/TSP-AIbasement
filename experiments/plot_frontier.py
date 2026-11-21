"""读取同实例前沿实测，生成三张300dpi中文图，不运行求解。"""
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

from experiments.analyze import setup_fonts

ROOT = Path(__file__).resolve().parents[1]
METHODS = ['NN', 'NN+2opt', 'DECODE', 'DECODE+2opt', 'GA_E', 'GA_E+2opt',
           'AS', 'AS+2opt', 'DEITSP4', 'DEITSP4+2opt', 'DEITSP16', 'DEITSP16+2opt']
LABEL = {'NN': '最近邻', 'NN+2opt': '最近邻+2-opt', 'DECODE': '无学习解码',
         'DECODE+2opt': '无学习解码+2-opt', 'GA_E': '精英遗传', 'GA_E+2opt': '精英遗传+后处理',
         'AS': '经典蚁群', 'AS+2opt': '经典蚁群+后处理', 'DEITSP4': 'DEITSP 4步',
         'DEITSP4+2opt': 'DEITSP 4步+2-opt', 'DEITSP16': 'DEITSP 16步',
         'DEITSP16+2opt': 'DEITSP 16步+2-opt'}


def load_data(directory):
    summary = pd.read_csv(directory / 'summary.csv').set_index('method')
    instances = pd.read_csv(directory / 'instance_summary.csv')
    raw_path = directory / 'raw.jsonl.gz'
    if raw_path.exists():
        with gzip.open(raw_path, 'rt', encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    else:
        with (directory / 'raw.jsonl').open(encoding='utf-8') as stream:
            records = [json.loads(line) for line in stream if line.strip()]
    runs = pd.DataFrame(records)
    missing = set(METHODS) - set(summary.index)
    if missing: raise ValueError(f'缺少正式方法：{sorted(missing)}')
    if not np.isfinite(summary.loc[METHODS, ['mean_gap_pct', 'mean_elapsed']].to_numpy(float)).all():
        raise ValueError('图表输入含非有限结果')
    if not runs.valid.astype(str).str.lower().isin(['true', '1']).all():
        raise ValueError('存在非法路线，请先完成审计')
    return summary, instances, runs


def _color(method):
    if method.startswith('DEITSP'): return '#3b71a4' if '+2opt' not in method else '#80a9cc'
    if method.startswith('DECODE'): return '#b58b57'
    if method.startswith('AS'): return '#3f8b6d'
    if method.startswith('GA'): return '#8570a4'
    return '#797979'


def plot_frontier(directory=None, output=None):
    directory = Path(directory) if directory is not None else ROOT / 'results/frontier_compare'
    output = Path(output) if output is not None else ROOT / 'figures/frontier_compare'
    summary, instances, runs = load_data(directory)
    output.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    def save(figure, name):
        figure.savefig(output / f'{name}.png', dpi=300, facecolor='white')
        plt.close(figure)

    # 每实例先平均种子；误差线描述实例难度差异，不是随机种子稳定性。
    figure, axes = plt.subplots(1, 2, figsize=(10.8, 5.4), gridspec_kw={'width_ratios': [1.35, 1.]})
    y = np.arange(len(METHODS))
    means = summary.loc[METHODS, 'mean_gap_pct'].to_numpy(float)
    deviations = summary.loc[METHODS, 'std_gap_pct'].to_numpy(float)
    colors = [_color(m) for m in METHODS]
    axes[0].barh(y, means, xerr=deviations, color=colors, capsize=2)
    axes[0].set_yticks(y, [LABEL[m] for m in METHODS])
    axes[0].invert_yaxis()
    axes[0].set_xlim(left=0)
    axes[0].set_xlabel('最优Gap均值（%，误差线为跨实例标准差）')
    axes[0].set_title('同实例求解质量')
    times = summary.loc[METHODS, 'mean_elapsed'].to_numpy(float)
    if (times <= 0).any(): raise ValueError('对数坐标要求端到端时间为正')
    axes[1].scatter(times, y, c=colors, s=42)
    axes[1].set_xscale('log')
    # 用普通数字显示对数刻度，避免中文字体缺少mathtext负号。
    axes[1].xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    axes[1].set_yticks(y, [LABEL[m] for m in METHODS])
    axes[1].invert_yaxis()
    axes[1].set_xlabel('端到端平均秒数（对数轴）')
    axes[1].set_title('本机在线成本；CPU/GPU异构')
    for axis in axes: axis.grid(axis='x', alpha=.18)
    save(figure, 'quality_time')

    # 基础输出与它自己的后处理结果配对，不混同于群体内局搜。
    bases = ['NN', 'DECODE', 'GA_E', 'AS', 'DEITSP4', 'DEITSP16']
    pivots = instances.pivot(index='instance', columns='method', values='mean_gap_pct')
    improvements = [pivots[m] - pivots[m + '+2opt'] for m in bases]
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.0))
    axes[0].bar(np.arange(len(bases)), [x.mean() for x in improvements],
                yerr=[x.std(ddof=1) for x in improvements], capsize=3, color=[_color(m) for m in bases])
    axes[0].axhline(0, color='black', linewidth=.6)
    axes[0].set_ylabel('后处理降低Gap（百分点）')
    axes[0].set_title('同一路径的2-opt收益')
    added = [summary.loc[m + '+2opt', 'mean_postprocess_seconds'] for m in bases]
    axes[1].bar(np.arange(len(bases)), added, color=[_color(m) for m in bases])
    axes[1].set_ylabel('后处理额外平均秒数')
    axes[1].set_title('局部修整的实际成本')
    for axis in axes:
        axis.set_xticks(np.arange(len(bases)), [LABEL[m] for m in bases], rotation=30, ha='right')
        axis.grid(axis='y', alpha=.18)
    save(figure, 'postprocess')

    # 灰细线是实例配对，粗线为实例均值；右图显示端到端成本构成。
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    for position, methods, color, title in [
        (0, ['DEITSP4', 'DEITSP16'], '#3b71a4', '解码输出'),
        (3, ['DEITSP4+2opt', 'DEITSP16+2opt'], '#3f8b6d', '统一2-opt后'),
    ]:
        x = np.array([position, position + 1])
        paired = pivots[methods].to_numpy(float)
        for row in paired: axes[0].plot(x, row, color=color, alpha=.16, linewidth=.7)
        axes[0].plot(x, paired.mean(axis=0), '-o', color=color, linewidth=2, label=title)
    axes[0].set_xticks([0, 1, 3, 4], ['4步', '16步', '4步+2-opt', '16步+2-opt'], rotation=20)
    axes[0].set_ylabel('每实例种子平均Gap（%）')
    axes[0].set_title('推理步数与后处理的交互')
    axes[0].legend(fontsize=8)
    selected = ['DEITSP4', 'DEITSP16', 'DEITSP4+2opt', 'DEITSP16+2opt']
    bottom = np.zeros(len(selected))
    fields = [('input_seconds', '输入准备', '#c8d7e6'), ('inference_seconds', 'GPU推理', '#3b71a4'),
              ('decode_seconds', 'CPU解码', '#bc935d'), ('postprocess_seconds', '统一2-opt', '#3f8b6d')]
    for field, label, color in fields:
        values = [float(pd.to_numeric(runs.loc[runs.method == m, field], errors='coerce').fillna(0).mean()) for m in selected]
        axes[1].bar(np.arange(len(selected)), values, bottom=bottom, label=label, color=color)
        bottom += np.asarray(values)
    total = summary.loc[selected, 'mean_elapsed'].to_numpy(float)
    if np.any(bottom > total + 1e-5):
        raise ValueError('阶段计时之和超过端到端时间，请核对是否重复计时')
    axes[1].bar(np.arange(len(selected)), np.maximum(total-bottom, 0), bottom=bottom,
                label='其余计时开销', color='#b9b9b9')
    axes[1].set_xticks(np.arange(len(selected)), ['4步', '16步', '4步+2-opt', '16步+2-opt'], rotation=20)
    axes[1].set_ylabel('平均秒数')
    axes[1].set_title('预测、解码与局搜分别计时')
    axes[1].legend(fontsize=8)
    save(figure, 'steps')
    return [output / f'{name}.png' for name in ['quality_time', 'postprocess', 'steps']]


if __name__ == '__main__':
    print('\n'.join(str(path) for path in plot_frontier()))
