# 版本与研究档案

[返回首页](../README.md) · [下载 v1.0.0](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/tag/v1.0.0) · [校验值](SHA256SUMS) · [完整路径索引](archive.json)

## 哪一版是提交稿

| 阶段 | 依据 | 其他版本 |
| --- | --- | --- |
| 初赛 | [335 页 PDF](../submissions/preliminary/AMCB2603302.pdf)、结果表与源码包来自 2026-10-29 正式上传目录。前 30 个物理页为正文部分，其后为结果、图表和程序附录 | [分卷和 Word 文件](../submissions/preliminary/earlier)来自较早的终审目录。初版[讲义和脚本](../history/preliminary)留作过程记录 |
| 复赛 | [151 页 PDF](../submissions/semifinal/AMCB2603302.pdf)来自队伍确认的最终润色稿。结果表、ZIP、RAR 来自本地复赛提交目录 | [较早 PDF 和 Word](../submissions/semifinal/earlier)与最终 PDF 是不同文件。支撑包中的“30 页”描述指当时整理的版本 |

初赛平台回执和签署件未在项目里找到。规则目录保留空白模板，初版 AI 说明的队号仍为空，无法据此确认实际提交的披露内容。原始脚本中保留了 AI 辅助标记和历史说明。竞赛复盘请以论文及相应结果表为准。

## 如何下载

主仓库已经包含两轮赛题、原始附件、论文、计算结果、默认模型和示例。只运行示例时不必下载额外档案。Release 里的每个实验 ZIP 都可独立解压。相同内容只存一次，因此还原完整路径时请使用下方脚本。

| 文件 | 用途 |
| --- | --- |
| [preliminary-original.zip](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/download/v1.0.0/preliminary-original.zip) | 初赛目录压缩快照，含当时的上传说明与校验清单 |
| [semifinal-support.zip](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/download/v1.0.0/semifinal-support.zip) · [RAR](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/download/v1.0.0/semifinal-support.rar) | 原始复赛支撑包两种本地存档。可直接浏览的 [semifinal](../semifinal) 对应 ZIP |
| [comparison-weights.zip](https://github.com/xiajiadi/mathorcup-beer-flavor/releases/download/v1.0.0/comparison-weights.zip) | TabICL 与 TabPFN 的对照权重、下载版本、哈希及许可 |
| preliminary-experiments-01 至 38 | 初赛外折模型、训练中间结果、重采样长表、候选搜索、论文演变与制图材料 |
| semifinal-experiments-01 至 08 | V1 到 V4 的研究代码、对照模型、实验结果、图件与论文修订材料 |

在仓库根目录使用 GitHub CLI 下载分包。全部恢复需要额外数 GB 空间。脚本只读仓库和 ZIP，逐项检查 SHA-256 后写入新目录，不会覆盖已有目录。

```bash
gh release download v1.0.0 --pattern "*-experiments-*.zip" --dir runs/assets
python scripts/restore.py runs/assets runs/restored
```

只看复赛时，将匹配式改为 `semifinal-experiments-*.zip`，恢复命令末尾加 `--stage semifinal`。初赛同理使用 `preliminary`。完整恢复包含 6,459 条相对路径。索引每项依次记录 SHA-256、来源和来源中的相对路径，git 表示使用仓库中已有的相同文件。请搭配同一版本的仓库和附件。

## 研究路线

- 初赛先看[模型比较](../solution/tables/q1_model_comparison.csv)，再读[候选稳定性](../solution/tables/q2/q2_bootstrap_top3_compounds.csv)。终稿的跨风格搜索见[逐源酒结果](../solution/optimization_cross_style_final/analysis/per_source_results.csv)。恢复后进入 `solution/optimization_cross_style_final/results/` 可以查看种子、风格对和约束判定。
- 复赛恢复后进入 `semifinal/autonomous_solution_v4/`，从 `V1_V2_V3_V4_COMPARISON.md`、`PROTOCOL_V4.md` 和 `REPRODUCTION.md` 开始。默认模型沿用 V3，V4 保存了代表折权重和逐酒记录。部分历史文档仍引用原机器的临时目录或旧版压缩包。
- 归档按 A 赛道研究范围整理。未纳入无关项目、B 赛道、往年参考论文库、私人聊天、凭据、软件环境、临时渲染图和重复压缩副本。历史材料可能包含已被后续实验修正的结论。

## 来源和使用范围

[原研究补充材料](../references/Schreurs-2024)含 Schreurs 等人的独立模型和分析代码，保留原 README，Notebook 去除了运行输出。请同时参考[原论文](https://doi.org/10.1038/s41467-024-46346-0)及[补充数据出处](../semifinal/data/README.md)。第三方模型与竞赛训练模型分开存放。

**Built with PriorLabs-TabPFN** · [TabPFN 权重来源](licenses/checkpoint_pfn.json) · [Prior Labs 许可](licenses/TabPFN_model_LICENSE.txt) · [TabICL 权重来源](licenses/checkpoint_icl.json) · [BSD 许可](licenses/TabICL_LICENSE.txt)

本仓库公开用于研究与学习，未给整套材料统一授予再许可。引用、再分发或用于其他用途时请分别核对原数据、竞赛材料和模型的使用条款。
