# Beer Flavor Lab · 啤酒风味建模

**MathorCup 2026 大数据竞赛 A 赛道 · 初赛与复赛 · MCB2603302**

[初赛论文](submissions/preliminary/AMCB2603302.pdf) · [复赛终稿](submissions/semifinal/AMCB2603302.pdf) · [逐行复算 Notebook](examples/walkthrough.ipynb) · [运行示例](#运行示例) · [实验复现](docs/reproduce.md) · [原始提交与模型下载](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/tag/v1.0.0) · [English](docs/English.md)

如果实验室只测了三成化学指标，还能判断一款啤酒的风格吗？

我们把 250 款啤酒的化学测量与品评记录配对。初赛从成分预测风味，再反过来寻找可能改变风味的化合物。复赛追问两个现实问题：低醇啤酒的酒体和余味差在哪里？检测项目不全时，哪些预测还值得相信？

![复赛研究框架，从数据校准到低醇诊断与缺测预测](semifinal/figures/final/f01_framework.png)

[编辑这张图](semifinal/figures/final/f01_framework.drawio) · [浏览 40 组复赛图件](semifinal/figures/final) · [查看初赛技术路线](solution/figures/fig36_technical_route.png)

## 从一款酒读起

打开[完整输入](semifinal/data/examples/full_input.csv)和[预测结果](semifinal/results/inference_examples/predict_v4_default/style_risk.csv)，对照第一行。模型读到了 225 项指标，给出的风格是 **Brut**。再打开[感官表](semifinal/results/inference_examples/predict_v4_default/sensory.csv)，第一项麦芽香气的预测均分是 **2.20**，对应区间为 **0.00–5.73**。点估计告诉我们模型猜了多少，区间提醒我们这次预测有多不确定。

想自己算一次，可以打开[带输出的 Notebook](examples/walkthrough.ipynb)。从 12,500 条初赛评分算起，再改变低醇参照的权重，最后用复赛逐条预测重算风格宏 F1。

这五款酒用于演示输入和输出。评估模型要看训练时留出的酒款，下面的表格来自重复留出实验。

## 主要结果

### 复赛 · 遮掉七成读数之后

在已有缺失的基础上，再随机遮掉一部分可用读数。风格宏 F1 给每类风格相同的权重，越高越好。感官平均绝对误差以原评分为单位，越低越好。

| 新增随机缺失 | 风格宏 F1 ↑ | 感官平均绝对误差 ↓ | 40 项同时落入区间的比例 |
| ---: | ---: | ---: | ---: |
| 0% | 0.447 | 0.433 | 92.8% |
| 30% | 0.444 | 0.435 | 93.1% |
| 50% | 0.444 | 0.438 | 92.7% |
| 70% | 0.401 | 0.445 | 92.1% |

[逐场景原表](semifinal/results/baselines/v3/degradation.csv) · [各代模型](semifinal/results/baselines/v3/generations.csv) · [同折对照](semifinal/results/baselines/v3/frontier_metrics.csv) · [V4 候选方案](semifinal/results/main/v4_summary.csv)

这里固定使用主分区的 V3 条件区间路线。每档有 750 条预测，来自同一批 250 款酒。70% 遮盖下，直接使用 CatBoost、TabICL 和加上缺测恢复的 TabICL，宏 F1 分别为 0.039、0.180 和 0.368。输入怎样处理，足以改变对模型表现的判断。论文摘要中的 **91.2%** 对应另分区的容许上界区间，[复现说明](docs/reproduce.md)列出了筛选条件。

### 复赛 · 低醇啤酒少了什么

8 款低醇酒缺少同粗风格的全醇对照。我们把 Blond 与 Pils/Lager 两组的均值等权合成商业参照。低醇组的酒体平均低 **0.739 分**，余味低 **0.867 分**。化学模型分别重构出约 57% 和 70% 的差距。要判断脱醇本身造成了多少变化，还需要同一基酒的对照和盲品。

[样本构成](semifinal/results/main/q1_scope.json) · [缺口与拟合](semifinal/results/main/q1_gaps.csv) · [分解代码](semifinal/src/mechanism.py)

### 初赛 · 从预测到风格迁移

| 模型 | 宏平均 R² ↑ | 等级完全命中 ↑ | 等级相差不超过一级 ↑ |
| --- | ---: | ---: | ---: |
| ExtraTrees | 0.2345 | 58.79% | 95.99% |
| CatBoost | **0.2444** | 58.80% | **96.25%** |
| 自适应集成 | 0.2409 | **59.14%** | 96.20% |

[完整模型比较](solution/tables/q1_model_comparison.csv) · [逐项表现](solution/tables/q1_target_metrics.csv) · [逐酒预测](solution/tables/q1_all_scores.csv)

- **找候选成分。** 在[每项感官属性的前三名](solution/tables/q2/q2_top3_50x3.csv)中，乙酸辛酯在麦芽香气这一项排第一。但重新抽样后，它只有 21% 的次数进入前三。可以用这个例子理解为什么要同时看排名和稳定性。初赛终稿另做了边际关联与多证据融合对照。
- **尝试改变风格。** 从 Pils/Lager 向 Tripel 迁移时，两次随机种子实验中，稀疏 Copula 方法各让 11 款酒中的 9 款更接近目标。这里的距离由模型计算，实际酿造效果仍需试验。[258 个搜索任务的汇总](solution/optimization_cross_style_final/analysis/method_comparison.csv) · [约束和失败案例](solution/optimization_cross_style_final/RESEARCH_CONCLUSIONS.md)

## 运行示例

使用 Python 3.12。两轮推理权重随仓库提供，无需另行训练或下载对照模型。只加载来源可信的模型文件。

```bash
git clone --depth 1 https://github.com/xiajiadi/mathorcup-beer-flavor.git
cd mathorcup-beer-flavor
uv venv --python 3.12
uv pip install -r semifinal/requirements.txt
uv run --python .venv python scripts/demo.py --verify
```

每次运行在 `runs/` 下创建独立目录。初赛输出 250 行，复赛完整输入、重缺测输入和代表折研究模型各输出 200 行感官结果。加上 `--verify` 会从 20 万条逐酒任务记录重算 240 行指标，并检查 144 组预算掩码和 24 行预算结果。已有 Python 环境可直接运行 `python scripts/demo.py --verify`。

## 找到你需要的材料

| 想做什么 | 初赛 | 复赛 |
| --- | --- | --- |
| 对照赛题和数据 | [题面与 8 份附件](data/preliminary) | [题面与 8 份附件](data/semifinal) |
| 阅读提交材料 | [335 页论文](submissions/preliminary/AMCB2603302.pdf) · [结果表](submissions/preliminary/AMCB2603302计算结果.xlsx) · [源码包](submissions/preliminary/AMCB2603302附件.zip) | [151 页终稿](submissions/semifinal/AMCB2603302.pdf) · [结果表](submissions/semifinal/AMCB2603302计算结果.xlsx) · [支撑包](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/download/v1.0.0/semifinal-support.zip) |
| 理解建模过程 | [联合预测](solution/q1.py) · [归因](solution/q2.py) · [风格搜索](solution/optimization_cross_style_final) | [字段字典](history/semifinal/official_research/DATA_DICTIONARY.csv) · [模型](semifinal/src/models.py) · [选测](semifinal/src/measure_v4.py) |
| 接入新样本 | [初赛入口](solution/run_all.py) · [样例](examples/preliminary.csv) | [默认推理](semifinal/src/predict.py) · [模型清单](semifinal/models/README.md) |
| 回看迭代过程 | [早期讲义](history/preliminary/讲义) · [初赛复核](history/semifinal/audit/INITIAL_ROUND_AUDIT.md) | [复赛研究笔记](history/semifinal/official_research) · [版本与档案](docs/archive.md) |

## 数据与引用

基础研究来自 Schreurs 等人的 [Predicting and improving complex beer flavor through machine learning](https://doi.org/10.1038/s41467-024-46346-0)。初赛使用 [Zenodo v4](https://zenodo.org/records/23624915)，复赛补充数据的版本、用途和来源见[数据说明](semifinal/data/README.md)。竞赛材料、第三方数据和模型保留原有权利与许可。引用本项目时请注明 MathorCup 2026 大数据竞赛 A 赛道、队伍 MCB2603302 和版本号。

**Built with PriorLabs-TabPFN** · [TabPFN 许可](docs/licenses/TabPFN_model_LICENSE.txt) · [TabICL 许可](docs/licenses/TabICL_LICENSE.txt) · [资料范围与使用说明](docs/archive.md)
