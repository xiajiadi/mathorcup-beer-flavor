# 候选方法研究图谱

以下是可独立检验的候选组合。样本规模以官方 250 款、低/无醇 8 款为约束。输入均依赖[字段字典](DATA_DICTIONARY.csv)和测量状态，实验对照见[验证协议](EVALUATION_RESEARCH.md)。

| 方向 | 原理、输入 → 输出 | 当前采用条件与判别实验 |
| --- | --- | --- |
| 精确/粗化匹配与分层描述 | 用事先核实的分组和少数前置信息比较同层均值或秩，输出效应和匹配分母 | Q1 首要条件是两组重叠。两套现有键均无重叠。核实底层风格才重试；不同参照只作条件描述，保留未匹配 |
| Welch/Hedges g、Cliff δ、受限置换 | 差/合并尺度/rank 解读，按酒款重抽或可交换结构置换 | Q1 n=8 主要看效应范围、删一和测量编码。零和缺失分别分析，多个化学候选控制检验族。交换性无依据时停用置换 P 值 |
| 化学类别与稳定模块 | 领域分组或折内稳健秩相关聚类，模块综合分与原字段并列 | Q1 判别组间差异，Q2 低维表征。对总量/组成重叠、风格混杂和边对缺失设敏感性。8 款不单拟网络，边在重抽不稳时退回预先定义化学组 |
| Ridge/Elastic Net 和正则多项 logistic | 以二次或 L1+L2 惩罚降低 p≈n 的方差，使用训练中位数加缺失指示，输出风格概率或独立分数 | 低成本可解释线性对照，按折缩放。在交互很强时可能欠拟合。看各档缺失下与无信息、PLS、树法差距及系数稳定性 |
| PLS2/低秩多响应 | PLS 提取 X 与 Y 共变方向，低秩回归约束系数矩阵的共享维数，输出多分数 | 少量潜变量有助 p 高或 40 输出。基于训练折选分量，稀疏归因随相关变化。标签可靠与尺度可比，缺失指示/插补另有协议，比较独立 Ridge 和每维误差 |
| CatBoost 及浅树基线 | 梯度提升在训练时为 NaN 试分支，单头或多输出时用对应目标函数 | 非线性和交互候选。训练样本很小，限定深度和预算。在同掩码上对比中位数+指示，分类少例看校准，重要性需要折外稳定性 |
| 共享变量或分层任务 | 多任务 Elastic Net 用 `Σ_i ||B_i||₂` 共享特征选择。分层可以经折外预测风格概率，进感官模型 | 主要用于同尺度感官目标。联合风格/缺陷需定义多任务损失和稀有标签规则。比较对单一端点的负迁移或风格误传，若无一致增益退回独立任务 |
| 图正则与条件恢复 | 用 `βᵀLβ` 让相邻字段系数以给定符号或权重平滑，或用收缩协方差给缺测维条件均值 | 训练折估图，离线预先登记外部结构来源。全图与折内图分开比较；此前相关不是因果图。边打乱、无图、隐藏值重建和预测劣化一起检验。密集图或整个模态缺失时收益可能为负 |
| 缺失增强和多重插补 | 训练时在可见格造相同机制的缺失，直接学习带掩码输入。可多次插补来传播测量不确定性 | 中位数/缺失指示需先做基线。迭代或随机插补均只拟合训练折。插补平均、概率平均、统计推断合并规则不同。不依靠推断机制解决 MNAR；部署机制变更另做压力验证 |
| 二分类/联合风险模型 | 风险已定义后用收缩逻辑模型拟联合阳性或分项，联合依赖不足时列边际界限 | 标签条件完整才谈五类概率。稀少类别看正例数、Brier、PR 与校准。不能直接用同定义数据字段给隐藏端点泄漏，缺果断证据时保留未知 |
| 分割共形、CQR、权重共形 | 用独立校准残差分位构造单目标或联合集合，CQR 允许宽度随输入，权重法适应确定类型的协变量偏移 | 样本少时简单区间更易校准。每种缺失的可交换性、覆盖层次、m 和宽度均要核验。无法估密度比或组校准样本不足时权重/分层保证不可直接引用 |
| 深多头、GNN、广搜 | 多任务深层学习共享非线性表示或使用图消息；连续调参搜索可提高拟合灵活性 | 工程与解释成本高，250 酒不足以支持大模型和大量试验。若低容量对照与结构消融均不稳，停止投入；合成结果只验证接口和行为 |

## 工程复杂度与可查实现

- 低成本核心为 SciPy 与 scikit-learn，现有 Windows CPU 环境已覆盖 np/scipy/sklearn。折内预处理、Ridge、LogisticRegression、PLSRegression、MultiTaskElasticNet、矩阵分解、缺失标记和校准都有标准实现。两者均为 BSD-3-Clause。[SciPy 许可证](https://github.com/scipy/scipy/blob/main/LICENSE.txt) · [scikit-learn 许可证](https://github.com/scikit-learn/scikit-learn/blob/main/COPYING) · [PLS 接口](https://scikit-learn.org/stable/modules/generated/sklearn.cross_decomposition.PLSRegression.html) · [多任务接口](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.MultiTaskElasticNet.html)
- CatBoost 用已安装版本做对照，运行成本取决于树数、目标维数与折数。若原生缺失损失无法公平实现某一多头目标，按多个单任务训练并披露预算。Apache-2.0。[缺失处理官方文档](https://catboost.ai/docs/en/concepts/algorithm-missing-values-processing) · [许可证](https://github.com/catboost/catboost/blob/master/LICENSE)
- 网络用已有 SciPy 稀疏或 NetworkX 实现。图收缩/带惩罚估计要把图与损失的比例、符号和正定性记录在报告里。NetworkX 为 BSD-3-Clause。[NetworkX 许可证](https://github.com/networkx/networkx/blob/main/LICENSE.txt) · [图正则原论文](https://doi.org/10.1093/bioinformatics/btn081) · [收缩协方差回归](https://doi.org/10.1111/j.1467-9868.2009.00699.x)
- 匹配、风险逻辑和 split conformal 的关键公式可以独立实现。候选论文复现仓库可阅读算法。未核实复现仓库许可证时，暂按引用方法、自行实现方式处理。[缺失下共形代码](https://github.com/mzaffran/ConformalPredictionMissingValues) · [小样本校准工具](readiness_tools.py)

当前优先比较有明确假设、最小实施成本并能回答消融问题的方法。模型选定应看同折验证和区间，在明确不能构造真值的任务上报告阶段限制。

