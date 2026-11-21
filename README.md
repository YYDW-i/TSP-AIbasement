# 对称旅行商问题的多范式人工智能实验

《人工智能基础》2026—2027学年第一学期期末实践。统一实现符号搜索、连续神经优化、进化计算、群智能和表格强化学习，重点是可追溯实验、双预算消融及中文科学分析。

## 交付位置

- `report/学号待填写+姓名待填写+实践作业.docx` 与同名 PDF：正式报告。提交前填写真实学号姓名并重命名。
- `results/full/`：正式实验，`raw.jsonl.gz` 保留全部原始轨迹，`summary.csv` 为统计，`paired.csv` 为配对比较。
- `results/validation/`：由初始化预算不足触发的事后补充验证，不混入主组。
- `results/interrupted/`：修复截止时间问题前的中断原始记录，不参与正式统计。
- `figures/full/`：300dpi 中文图表；`data/manifest.json`：官方数据来源、最优路径、SHA256。
- `docs/sources.md` 与 `frontier/README.md`：参考来源和前沿集成状态；`docs/code-review.md`：独立审查。

## 安装与运行

推荐Python 3.12，支持3.10以上。经典实验无需Torch或GPU。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 test
.\run.ps1 quick
.\run.ps1 full
.\.venv\Scripts\python.exe -m experiments.validate_mechanisms --eval-budget 20000 --repeats 10
.\run.ps1 report
```

通用入口为 `python -m experiments.run quick|full|report`。`full --config experiments/full.json` 调整种子重复数、评价上限及秒数。正式模式从头写结果；保存旧实验请先复制目录。`--resume` 仅允许源码哈希和任务列表一致，配置或代码改变会拒绝续跑。计时批次串行执行，请避免并发计算负载。固定时间组会随硬件、负载改变；固定种子的评价预算组更适合逐值复现。

本机缺失依赖位于 `.venv/packages`，文档库使用 Codex bundled Python；`run.ps1` 优先选择仓库虚拟环境，再选本机runtime，最后回退PATH Python。算法不依赖本机绝对路径。实际环境及源码哈希保存在各组 `environment.json`，依赖版本快照见 `results/dependencies.txt`。

`requirements-lock.txt` 是本次 Python 3.12 环境的实际直接及传递依赖版本。中文绘图需要 SimHei 或 Noto Sans CJK SC 字体。本仓库已附正式数据；若重新执行补充验证，需要先将旧 `results/validation` 另存至新目录，避免默认防覆盖检查拒绝写入。

补充验证在主计时批次结束后运行，默认拒绝覆盖已有结果：

```powershell
python -m experiments.validate_mechanisms --eval-budget 20000 --repeats 10
python data/verify.py
```

`report`读取已有真实数据重生成统计、图表和文档，不重跑算法。亦可分步生成：

```powershell
python -m report.compose
python report/build.py
powershell -NoProfile -File report/export_word.ps1 -InputDocx 'report/学号待填写+姓名待填写+实践作业.docx' -OutputPdf 'report/学号待填写+姓名待填写+实践作业.pdf'
```

本次PDF由同一DOCX经隐藏Microsoft Word导出，公式保留可编辑OMML。Windows重导PDF需安装Word，其他系统可用LibreOffice导出后验排版。本机无LibreOffice，packaged renderer尝试日志保留，实际采用Word→PDF→Poppler PNG逐页检查。报告改动后应重导PDF。

## 实验口径

测试实例生成种子 `20261121+n`，独立调参实例 `20260000+n`，均为单位正方形均匀坐标。6/8/10/12城以Held–Karp得到最优值；20/50/100城未知最优，不把实测最好值称为全局最优。TSPLIB eil51/berlin52/kroA100逐边 `floor(d+0.5)`，官方最优路线复算426/7542/21282；浮点欧氏与取整欧氏不混用。

常规随机方法20个配对种子，神经/调参/补充组10个，确定性基线一次。主组2000次评价，另一组0.2秒时间预算。完整路径评价和2-opt增量候选各计1，实际成本不同，故同时报告时间。初始化、修复、构路、局搜、诊断均计入elapsed；输出后的独立合法性复算不计搜索次数。时间截止允许一个原子操作收尾。Q训练回合与最终评估分别计费；Hopfield更新独立记录，不算作路径评价。

GA/GA_E/GA_L/GA_EL分别表示基础/精英/局搜/二者同时；AS/MMAS为全蚂蚁沉积与历史最优沉积加边界截断，后缀_L为局搜。默认种群30、蚂蚁20、PSO粒子30，每条路线局搜最多n个候选；全部具体参数见源码默认值和原始metadata。**100城2000预算的混合遗传可能未完成初始化，混合蚁群可能只有一次末尾更新**，因此另有20k补充组。MMAS同时改变沉积对象与上下界，差异不能唯一归于边界。

置信区间和检验条件于固定实例，种子不是独立问题样本。配对差值“改进后−改进前”，负值更好；Holm校正覆盖所有主组预定配对。确定性一次结果的相同区间端点是占位，不估计时间方差。蚁群第0步entropy=1是初始化常数，分析概率集中只用实际构路后的值。

## 结构与限制

`core/`统一模型；`algorithms/`基础和课程算法；`improved/`改进封装；`experiments/`运行统计绘图；`tests/`正确性测试；`report/`报告源和生成器。内部route为n城市排列，闭环边隐式加入。

DEITSP完成正式论文、官方仓库、MIT代码许可证、权重入口与依赖预检，**未运行模型推理**。物理GPU存在，但现有Torch为CPU构建；完整兼容环境、权重与官方测试集未就绪。无DEITSP实测成绩，未混入论文指标。`python frontier/preflight.py` 未就绪退出码2。代码许可不能自动替代未观察到单独条款的权重许可。

保留原仓库Apache-2.0 LICENSE；第三方数据、论文、证据保留原来源及条款，项目许可证不替代其条款。
