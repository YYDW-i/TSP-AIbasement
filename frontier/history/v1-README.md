# DEITSP：官方实现核验与运行预检

核验日期：2026-11-21。**本目录没有 DEITSP 实测求解结果。** `status.json` 保存静态核验结论，`preflight-current.json` 保存本机实际探测输出。论文中的质量、耗时和泛化指标属于作者实验，不能填入本项目实验结果表。

## 论文、代码、权重

Mingzhao Wang, You Zhou, Zhiguang Cao, Yubin Xiao, Xuan Wu, Wei Pang, Yuan Jiang, Hui Yang, Peng Zhao, Yuanshu Li. *An Efficient Diffusion-based Non-Autoregressive Solver for Traveling Salesman Problem*. Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1, 1469–1480, 2025. [正式 DOI](https://doi.org/10.1145/3690624.3709343)、[作者机构存档](https://ink.library.smu.edu.sg/sis_research/10543/)、[arXiv 作者版本](https://arxiv.org/abs/2501.13767)。作者版本注明 Accepted at KDD2025，且直接链接下列官方代码。

- 官方仓库：[DEITSP/DEITSP](https://github.com/DEITSP/DEITSP)。本次核验提交：`d6f128b6d94835f6da8eec2a4d55a540af32aeb2`。
- 官方代码许可证：MIT，Copyright (c) 2025 DEITSP；原文保存在 `evidence/LICENSE`。
- [作者 README 指定的预训练权重文件夹](https://drive.google.com/drive/folders/1YqensFpeH1Sep0yXS6T-jkL5RPPgc_1s?usp=sharing)。本次实际取得其公开 HTML 列表，确认有 `tsp20.ckpt`、`tsp50.ckpt`、`tsp100.ckpt`；**未下载或加载权重**，因此没有权重 SHA256，也没有确认权重内容、精度或推理表现。Drive 列表未观察到单独的权重许可证，不能把代码 MIT 自动解释为独立权重授权。
- `evidence/` 是少量官方原文件与元数据快照，**不是完整可运行副本**。下载 URL、时间、字节数及 SHA256 见 `evidence/download-log.json`。

## 本机可观测条件

`python frontier/preflight.py --output frontier/preflight-current.json` 是标准库预检，子进程有超时，只检查环境和文件，不联网、不下载、不安装、不运行模型。当前运行返回码为 2，表示所列前置条件尚未满足。

| 项目 | 本次实际观测 | 官方固定条件 |
| --- | --- | --- |
| 系统 / Python | Windows 11 / 3.13.3 | README 指定 Python 3.7.16 |
| PyTorch | 2.13.0+cpu；导入与小张量计算成功 | requirements 指定 1.12.1+cu113 |
| NumPy | 2.5.2 | 1.21.6 |
| SciPy / Lightning / Cython / wandb | 当前解释器没有这些发行包 | 1.7.3 / 1.7.7 / 0.29.33 / 0.13.11 |
| 物理 GPU | `nvidia-smi` 返回 RTX 4050 Laptop GPU，6141 MiB | 不应据当前 CPU 包断言机器没有 GPU |
| 当前 Torch 的 CUDA | `cuda_available=false`、`cuda_build=null`、device_count=0 | 当前安装是 CPU 构建 |
| 工具 | `conda`、`cl` 不在 PATH；`gcc` 在 PATH | 不等于已证明工具从未安装 |

兼容性阻碍有原始元数据支持：官方固定的 NumPy 1.21.6 在 [PyPI](https://pypi.org/pypi/numpy/1.21.6/json) 声明 `Requires-Python: >=3.7,<3.11`；[Torch 1.12.1 的 PyPI 文件列表](https://pypi.org/pypi/torch/1.12.1/json) 中 CPython wheel 为 cp37–cp310，没有 cp313。本次没有尝试把旧依赖装入当前解释器，也没有创建旧环境或声称完成安装失败测试。

官方还要求构建 `utils/cython_merge`。仓库树自带的是 Linux CPython 3.7/3.10 的 `.so` 与构建产物，不能当作本机 Windows 3.13 的可用扩展。本次仅记录源文件与目录树，没有进行 Cython 编译。

据这些观测，低成本、保持官方实现的 CPU 推理条件尚不齐备：缺少依赖、完整工作副本、官方 checkpoint 和官方测试数据；迁移到新版本或创建旧运行环境并非本次已完成工作。因此未执行模型推理、未输出学习模型路线，未使用随机初始化模型代替预训练模型。

## 官方测试数据入口

官方 README 指向以下来源，而非本项目的三个 TSPLIB 文件：

1. TSP20/50/100：[chaitjo/learning-tsp](https://github.com/chaitjo/learning-tsp#installation)。数据来源仓库给出的 [Concorde 数据归档](https://drive.google.com/uc?id=152mpCze-v4d0m9kdsCeVkLdHFkjeDeF5)。本次只核对指引，没有下载归档；网页工具不能完成其下载重定向，不能据此断言归档永久失效。
2. TSP200/500/1000：[Spider-scnu/TSP 的 Dataset 节](https://github.com/Spider-scnu/TSP#dataset)，其对应 [测试归档链接](https://drive.google.com/file/d/10vIDikHjvJ4WjpU3VXrIshhl6iVwohIh/view?usp=sharing)。网页工具本次取得 404，故此下载入口可达性尚未确认。

小规模先选官方 `tsp20_test_concorde.txt` 和同规模 `tsp20.ckpt`。官方 `tsp_data.py` 读取的是每行 `x1 y1 ... xn yn output 城市序号...` 的文本，城市编号从 1 开始并包含回到起点；不是 TSPLIB `.tsp` 格式。官方构造函数即使只测试也读取 training/validation/test 三个文件，准备验证时须给三个有效路径。

官方 `utils/tsp_utils.py::TSPEvaluator` 使用 `scipy.spatial.distance_matrix` 的实数欧氏距离，未作 TSPLIB `EUC_2D` 整数化。若后续把神经模型用于 TSPLIB，须声明坐标归一化/输入适配方案，最终路线统一用原始坐标的 TSPLIB 整数矩阵重新评分；目前没有这一步的实测。

## 受控接入步骤

下列是供未来完成环境准备后运行的指引，**本次未执行**。

1. 在独立环境准备 Python 3.7.16，取官方仓库并切到上述提交。解释器由环境工具管理；`requirements.txt` 中 `Python==3.7.16` 这一行不应当作普通 pip 包安装。Torch 的 CPU/CUDA 构建安装入口查 [PyTorch 官方旧版安装说明](https://pytorch.org/get-started/previous-versions/)。若采用 CPU 构建，应记录它偏离 `+cu113` 的事实；不能直接声称复现 GPU 论文耗时。
2. 按官方要求，在该环境下进入 `utils/cython_merge`，执行 `python setup.py build_ext --inplace`。不复用其他操作系统或 ABI 的扩展。
3. 从上面的官方 Drive 文件夹手动选择单个 `tsp20.ckpt`；不批量下载整个文件夹。获取官方 TSP20 数据，记录其来源、下载时间与校验和。权重与数据的本地路径由使用者明确提供给预检。不要使用同名未知来源 checkpoint。
4. 在项目根目录用准备好的解释器执行：

```powershell
python frontier/preflight.py --repo "E:/path/to/DEITSP" --checkpoint "E:/path/to/tsp20.ckpt" --data "E:/path/to/tsp20_test_concorde.txt" --output frontier/preflight-prepared.json
```

预检会生成文件 SHA256；通过也只表示完成所列检查，不保证扩展 ABI 或整套程序可运行。CPU 构建会被严格版本比较标为官方版本偏差，需保留该记录。

5. 在官方仓库目录，设置 `WANDB_MODE=offline` 后执行官方 `train.py --do_test`。以下是缩小数据时的启动模板，应把 `<TEST_FILE>` 替换为按原顺序取出的少量官方 TSP20 测试记录，并在实验清单记录原文件 SHA256、记录范围及提取方法：

```text
python -u train.py --wandb_logger_name test20_local --do_test
  --training_split <TEST_FILE> --validation_split <TEST_FILE> --test_split <TEST_FILE>
  --num_workers 1 --validation_examples 1 --inference_schedule pow
  --inference_diffusion_steps 16 --ckpt_path <TSP20_CHECKPOINT> --resume_weight_only
```

上方多行仅为参数展示，执行时合为一行。`num_workers=1` 降低开销且保留官方 DataLoader 的 `persistent_workers=True` 要求；零 worker 不能直接用于该设置。官方 Trainer 显式使用 DDPStrategy 和自动加速器，CPU/Windows 的实际兼容性仍需整套烟雾运行验证，不能由张量探测推断成功。

完成后记录环境、种子/随机状态、checkpoint 与测试数据 SHA256、命令、stdout/stderr、样本数、解码/2-opt 设置、质量与实测时间，才可新增 DEITSP 实验行。
