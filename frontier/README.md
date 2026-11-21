# DEITSP真实GPU推理与小规模配对实验

当前状态：**已经实际加载官方TSP20预训练权重，在RTX4050上完成推理。**
结果位于 `results/frontier_compare/`；20个独立TSP20实例、3种子、4/16步及统一2-opt后处理，共560条记录。最优参考由HiGHS MILP和子回路切割认证，全部闭环与误差均可复算。

## 实际采用的实现

- 官方仓库：https://github.com/DEITSP/DEITSP ，固定提交 `d6f128b6d94835f6da8eec2a4d55a540af32aeb2`，代码MIT许可证。
- 模型：官方未修改的 `TmEncoder`，6层、256隐藏维、5,125,122参数；官方未修改的 `CategoricalDiffusion`，1000训练扩散步、linear噪声、pow推理计划。
- 权重：作者README指定Drive目录内 `tsp20.ckpt`，61,138,225字节；SHA256 `77a65b3a38f18c42aa2bf25b3607cd48aa0cff0808ab2f2d2742ca075a2a03fe`。实际使用 `weights_only=True` 加载和 `strict=True` 参数核对，没有用随机网络替代。
- 运行环境：独立Python3.12.14、PyTorch2.5.1+cu121、CUDA12.1、NumPy1.26.4、SciPy1.17.1。CUDA矩阵运算、预训练推理和同种子路线重复性均已真实验证。
- 兼容适配：绕开旧Lightning训练器和Linux Cython扩展；网络与扩散源码Git blob逐项匹配。解码用官方文件中的原样 `numpy_merge` 函数，以AST只提取函数，未伪装本机有Cython扩展。
- 官方采样会返回全部中间预测及最后热图，4/16步分别对应5/17个解码候选。本次保留这一语义，选择解码长度最短者。记录 `candidate_lengths` 与 `chosen_candidate`，没有把多候选成本隐去。
- **没有沿用官方默认的逐候选批量2-opt。** 先保存不含局搜的模型输出，再对NN、无学习解码、GA、AS、DEITSP最终路线施加同一个项目首改进2-opt至完整局部停止，新增时间与检查数单列。这个后处理不同于旧群体内混合GA/ACO。

这是官方预训练模型的兼容推理实验，不是完整旧训练栈或论文硬件耗时的逐项复现。训练没有重跑。当前Torch线程快照在模型构造前采集；适配器在加载时将Torch CPU线程设为4，设置CuBLAS确定性环境并关闭TF32。源代码哈希在实验environment中记录。

## 复现

保留原经典实验环境，安装在 `.venv-frontier`：

```powershell
.\frontier\setup.ps1
# 如不能自动找到3.12：
.\frontier\setup.ps1 -Python 'C:\Path\To\Python312\python.exe'
```

源码和权重目录被Git忽略，setup脚本从核验的官方来源下载并核对哈希。已有环境可用 `-SkipInstall` 验证，仍会执行CUDA实际算子和5项适配测试。

```powershell
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
.\.venv-frontier\Scripts\python.exe -m experiments.frontier_compare --repo frontier/vendor/DEITSP --checkpoint frontier/checkpoints/tsp20.ckpt --out results/frontier_compare-new --device cuda --steps 4 16
```

默认20实例×3种子，GA/AS共同1秒CPU软预算；另一个调参实例先验证至少10个完整代/轮，不足才统一升为2秒。模型加载与预热独立计时，不算入每次稳态推理。输出目录已存在时拒绝覆盖。

## 数据、计时与解释边界

20个点集为程序生成的单位正方形均匀欧氏实例，**不是官方测试数据集**。编号0与原test20完全同坐标，其余19个种子独立；数据和精确参考随结果保存。每个实例先平均3个随机种子，再在20个实例上配对，不能把60次运行当60个独立问题。

GPU计时在开始/结束同步；输入、网络采样与CPU解码分段计时，完整端到端时间全部保留。经典方法在CPU，神经模型在GPU，不能称等硬件或等训练成本。NN+2-opt明显更快但质量误差较高，模型的适用性需由质量要求、GPU可用性、加载成本和使用次数共同决定。

原始预检阶段的“未运行”状态在 `history/v1-*` 中保留；`preflight.py` 仍是官方旧训练环境的严格检查，不能用于否定这个已通过运行验证的兼容推理环境。当前状态与资产指纹见 `status.json`、`assets-manifest.json`。官方未观察到独立权重许可证声明；不将代码MIT自动解释为权重再分发授权，因此权重不提交仓库。
