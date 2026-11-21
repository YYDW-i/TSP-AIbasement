# 可核验资料与数据来源

核验/下载日期：2026-11-21（Asia/Shanghai）。优先采用原论文、出版社、作者机构、官方代码和 TSPLIB 维护机构；DOI 指向原始文献，不将综述或二手实现当作原始算法。下列书目信息仅列已核对字段。

## TSPLIB 数据及评分规则

维护者 Gerhard Reinelt 的 [TSPLIB95 官方首页](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/)、[官方文档](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/tsp95.pdf) 第 6 页（PDF 第 6 页，印刷页 6）§2.1 指定 `EUC_2D`：先逐边计算欧氏距离，再用 `nint(x) = (int)(x+0.5)` 取整。本项目写为 `floor(sqrt(dx²+dy²)+0.5)`。闭环长度包含最后城市返回起点的边，不能先累计浮点距离再取整。官方 [FAQ](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSPFAQ.html) 特别提示不要错误采用浮点目标。

| 实例 | 城市数 | 距离类型 | 官方已知最优值 | 原始实例 | 官方最优路线 |
| --- | ---: | --- | ---: | --- | --- |
| eil51 | 51 | EUC_2D | 426 | [eil51.tsp.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/eil51.tsp.gz) | [eil51.opt.tour.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/eil51.opt.tour.gz) |
| berlin52 | 52 | EUC_2D | 7542 | [berlin52.tsp.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/berlin52.tsp.gz) | [berlin52.opt.tour.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/berlin52.opt.tour.gz) |
| kroA100 | 100 | EUC_2D | 21282 | [kroA100.tsp.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/kroA100.tsp.gz) | [kroA100.opt.tour.gz](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/kroA100.opt.tour.gz) |

三个最优值来自维护者的 [Optimal solutions for symmetric TSPs](https://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/tsp/TSP-BEST.html)，并用本次下载的官方最优路线逐边复算为 426、7542、21282。每个城市恰出现一次。原始压缩字节与只经 gzip 解压的文本保存在 `data/`；原坐标、编号和文本没有重写。来源、精确下载时间、压缩与解压文件 SHA256、节点数和复算结果见 `data/manifest.json`。运行 `python data/verify.py` 可复查字节和闭环结果。该路线验证依赖官方已知最优值，不是本项目重新给出全局最优性的证明。

数据原始贡献者信息保留在 `.tsp` 的 COMMENT 字段。TSPLIB 官方下载页未观察到标准化许可证声明，本项目代码许可证不自动替代第三方数据条款。官方文档原 PDF 和最优值页面快照亦保留在 `data/`。

## 经典算法原始文献

### Held–Karp 动态规划（1962）

Michael Held; Richard M. Karp. **A Dynamic Programming Approach to Sequencing Problems.** *Journal of the Society for Industrial and Applied Mathematics*, **10**(1), 196–210, March 1962. DOI: [10.1137/0110015](https://doi.org/10.1137/0110015)。[SIAM 出版社原始条目](https://epubs.siam.org/doi/abs/10.1137/0110015) 可核对作者、期刊、卷期、页码和年份。出版社显示的 2006 年上线日期不是论文年份。本项目涉及的状态压缩精确 DP 对应此类方法；不要与后来称为 Held–Karp bound 的 1-tree 下界混淆。

### A* 搜索（1968）

Peter Hart; Nils Nilsson; Bertram Raphael. **A Formal Basis for the Heuristic Determination of Minimum Cost Paths.** *IEEE Transactions on Systems Science and Cybernetics*, **4**(2), 100–107, 1968. DOI: [10.1109/TSSC.1968.300136](https://doi.org/10.1109/TSSC.1968.300136)。[原始 IEEE 条目](https://ieeexplore.ieee.org/document/300136)；IEEE 页面本次要求 JavaScript，卷期页码以 [出版者登记到 Crossref 的元数据](https://api.crossref.org/works/10.1109/TSSC.1968.300136) 核对，快照在 `frontier/evidence/TSSC.1968.300136.json`。原论文是通用最短路搜索理论；具体 TSP 状态定义和启发式应另行描述，不能把本项目 TSP 适配声称为原论文逐字实现。

### Hopfield–Tank 神经优化（1985）

J. J. Hopfield; D. W. Tank. **“Neural” computation of decisions in optimization problems.** *Biological Cybernetics*, **52**, 141–152, July 1985. DOI: [10.1007/BF00339943](https://doi.org/10.1007/BF00339943)。[Springer 原论文页面](https://link.springer.com/article/10.1007/BF00339943) 核对书目及 TSP 网络优化主题。该连续神经动力学方法可能给出不可行或次优状态，实验报告须交代离散化、可行性检查与修复，不能把能量最小化等同于最优 TSP 保证。

### Ant System（1996，ACO 经典原始方法）

M. Dorigo; V. Maniezzo; A. Colorni. **Ant system: optimization by a colony of cooperating agents.** *IEEE Transactions on Systems, Man, and Cybernetics, Part B (Cybernetics)*, **26**(1), 29–41, February 1996. DOI: [10.1109/3477.484436](https://doi.org/10.1109/3477.484436)。[原 IEEE 记录](https://ieeexplore.ieee.org/document/484436)；本次 IEEE 页面要求 JavaScript，正式页码按 [出版者 Crossref 元数据](https://api.crossref.org/works/10.1109/3477.484436) 核对（本地 `frontier/evidence/3477.484436.json`）。这是 Ant System，不应把后来的 Ant Colony System（ACS）或 MAX–MIN Ant System 的更新规则错误归到同一篇论文。

### Q-learning（1992）

Christopher J. C. H. Watkins; Peter Dayan. **Technical Note: Q-Learning.** *Machine Learning*, **8**, 279–292, May 1992. [Springer 原始条目 DOI 10.1023/A:1022676722315](https://doi.org/10.1023/A:1022676722315) 与 [Dayan 作者机构原文 PDF](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf) 可核对作者和书目。该文给出在明确条件下的表格 Q 学习收敛论证；TSP 的状态/动作表示、奖励和训练次数属于具体适配，不能把有限训练或只按当前城市表示的实现套用为原论文的全状态收敛保证。

### 遗传算法基础

John H. Holland. **Adaptation in Natural and Artificial Systems: An Introductory Analysis with Applications to Biology, Control, and Artificial Intelligence.** 原版：University of Michigan Press, 1975；[Smithsonian 的原版馆藏记录](https://www.si.edu/object/adaptation-natural-and-artificial-systems-introductory-analysis-applications-biology-control-and%3Asiris_sil_63236) 核对书名、作者和年份。可直接访问的 [MIT Press 出版社版本](https://mitpress.mit.edu/9780262581110/adaptation-in-natural-and-artificial-systems/) 出版于 1992，ISBN 9780262581110；不能把该重印版误写成 1975 年 MIT Press。该书提供遗传算法理论基础，不是特定的 TSP 顺序交叉算子论文。

### 粒子群优化（PSO，1995）

J. Kennedy; R. Eberhart. **Particle swarm optimization.** *Proceedings of ICNN'95 – International Conference on Neural Networks*, vol. **4**, 1942–1948, IEEE, 1995. DOI: [10.1109/ICNN.1995.488968](https://doi.org/10.1109/ICNN.1995.488968)。[原 IEEE 条目](https://ieeexplore.ieee.org/document/488968)、[原论文扫描件](https://www.lia.deis.unibo.it/Courses/SistInt/articoli/pso.pdf)、[出版者 Crossref 元数据](https://api.crossref.org/works/10.1109/ICNN.1995.488968)。IEEE 页面本次要求 JavaScript；本地登记元数据快照为 `frontier/evidence/ICNN.1995.488968.json`。原 PSO 面向连续非线性函数；交换序列等离散 TSP 粒子表示是后续适配，须说明与原连续公式的区别。

## 前沿方法 DEITSP（KDD 2025）

Mingzhao Wang; You Zhou; Zhiguang Cao; Yubin Xiao; Xuan Wu; Wei Pang; Yuan Jiang; Hui Yang; Peng Zhao; Yuanshu Li. **An Efficient Diffusion-based Non-Autoregressive Solver for Traveling Salesman Problem.** *Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1*, 1469–1480, 2025. DOI: [10.1145/3690624.3709343](https://doi.org/10.1145/3690624.3709343)。[SMU 作者机构记录](https://ink.library.smu.edu.sg/sis_research/10543/) 核对正式发表、完整作者和页码；[作者 arXiv 2501.13767](https://arxiv.org/abs/2501.13767) 注明 Accepted at KDD2025 并链接 [官方实现](https://github.com/DEITSP/DEITSP)。ACM 页面本次网页抓取返回 403，正式书目另以出版者 Crossref 元数据交叉核对。

当前实测与来源详见 `frontier/README.md`、`frontier/status.json` 及 `frontier/assets-manifest.json`。初版当时未执行推理；本轮已安装独立Python3.12、PyTorch2.5.1+cu121环境，严格加载官方TSP20权重，在RTX4050完成20实例、560条真实对比记录。原系统CPU版Torch不代表当前独立推理环境。官方源码Git blob、权重SHA256与运行设备随结果保存，论文指标不替代本机结果。旧状态单独存于 `frontier/history/v1-*`。
