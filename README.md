# 旅行商问题的课程人工智能实践

《人工智能基础》2026—2027学年第一学期期末实践。依据七讲课件及绪论PDF第63页的实践作业要求，报告围绕表示与可行性、局部搜索成本、预训练模型的同实例推理展开。

## 最新交付

- `report/学号待填写+姓名待填写+实践作业.docx` 与同名PDF：当前修订报告。提交前填写真实学号姓名，并按课程要求重命名。
- `docs/course-alignment.md`：652页课件的课程概念—实现—报告证据对应及准确PDF页码。原PDF保留本地，不将百兆课件重复提交代码仓库。
- `results/frontier_compare/`：新20实例TSP20基准、560条实测、MILP最优证书、实例级汇总及配对统计。
- `results/full/` 与 `results/validation/`：初版2664次主实验及40次补充验证原始数据；保留真实负结果，不与新组预算混算。
- `figures/frontier_compare/`：新增前沿中文图；实际报告图路径以 `report/content.json` 为准。
- `docs/revision-scientific-review.md`：当前报告独立科学审查；原 `docs/final-scientific-review.md` 是初版快照。

## 重建报告与运行经典测试

推荐Python3.12；经典算法不需要GPU或Torch。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\run.ps1 test
.\run.ps1 quick
.\run.ps1 report
```

仓库附全部正式结果，`report`从真实数据重建图表与报告，不重跑算法。首次经典大批量复现用 `run.ps1 full`；约两千六百次，不是完成当前小规模对比的前置条件。

此电脑经典绘图依赖在 `.venv/packages`，文档库使用Codex bundled Python；`run.ps1`优先项目虚拟环境，再选择已知runtime，最后回退PATH Python。`requirements-lock.txt`记录经典环境；环境与源码哈希随各组数据保存。

当前PDF使用隐藏Word实例从同一DOCX导出。Windows重导出需安装Word；其他系统可用LibreOffice。生成器 `report/build.py --export-pdf`还会栅格化每页做视觉检查。本机无LibreOffice，packaged renderer失败日志后采用实际Word导出，没有另行生成内容不一致的PDF。

## 已完成的真实GPU前沿实验

本轮已下载、严格加载官方TSP20预训练权重，在RTX4050上运行DEITSP；不再停留于预检。独立Python3.12+PyTorch2.5.1+cu121环境安装方式：

```powershell
.\frontier\setup.ps1
# 指定3.12解释器也可以：
.\frontier\setup.ps1 -Python 'C:\Path\To\Python312\python.exe'
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.\.venv-frontier\Scripts\python.exe -m experiments.frontier_compare --repo frontier/vendor/DEITSP --checkpoint frontier/checkpoints/tsp20.ckpt --out results/frontier_compare-new --device cuda --steps 4 16
```

已有输出拒绝覆盖，重新运行请选择空目录。源代码及权重是官方固定版本，未放入Git大文件；setup会下载并验证权重SHA256、官方源Git blob及真实CUDA推理。详细兼容适配、依赖锁定和来源见 `frontier/README.md`、`assets-manifest.json`、`requirements-inference-lock.txt`。

实验使用20个独立均匀TSP20，其中编号0与旧test20坐标完全相同，其余19个为独立种子；不是官方测试集。HiGHS二元边MILP加子回路切割给出最优参考，只有认证成功才计算Gap。NN、相同解码器的恒定热图控制、GA_E、AS和DEITSP使用同一批坐标。随机方法3个种子先在实例内平均，再对20个实例配对；不把60次运行当60个问题。

GA/AS共用1秒CPU软上限，独立调参实例先检查至少10个完整代/轮；DEITSP比较4/16步GPU推理，硬件与训练先验不同，不能声称等算力。加载与预热另列，GPU同步后计时，包含输入、网络及CPU解码。官方采样返回5/17张候选热图，本次保存候选质量和选择索引。官方模型/扩散不改，解码用官方NumPy函数，绕开旧Lightning训练器和Linux Cython导入；不声称复现旧完整训练栈或论文耗时。

所有方法的最终路径再统一首改进2-opt到完整局部停止，保存前后路径、检查次数及新增时间；这不是旧GA_EL群体内混合。模型训练没有重跑，训练成本不混同推理成本。权重独立许可证声明未观察到，代码MIT不自动替代权重再分发条款，所以权重不提交。

## 历史实验口径与验证

旧主组随机方法20配对种子，神经/调参/补充10个；2000次候选计数与0.2秒软时间分开。完整评价与2-opt增量各计1但计算成本不同，100城混合方法在小预算下机制未展开。20k补充组仍有预算分配混杂，报告不把负结果推广为局搜无效。

随机实例是浮点欧氏距离；TSPLIB eil51/berlin52/kroA100逐边 `floor(d+0.5)`，官方最优路线复算426/7542/21282。原始压缩/解压字节及来源哈希保留。历史未运行前沿状态在 `frontier/history/v1-*`，仅描述初版当时状态。

```powershell
python data/verify.py
python -m experiments.audit
```

审计检查原始路径/长度/Gap、预算、20个最优证书、560条新记录、统一2-opt完整局部停止、实例级汇总、正文汉字和最终PDF章节与哈希。测试与审计记录在 `results/`。

项目保留原Apache-2.0 LICENSE；第三方数据、论文、课件及官方MIT代码各自条款保留，不由项目许可证替代。
