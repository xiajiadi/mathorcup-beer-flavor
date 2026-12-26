# 专项文献与数据出处

检索截至 2026-12-04。沿用赛前的[53 项文献与数据索引](../research/LITERATURE_DATABASE.csv)、[22 项精读记录](../research/CORE_READING_NOTES.md)和其中 28 份公开全文/预印本。此次重点追正式数据的版本、低醇风味实验、观测研究可识别性、缺失、模型结构和覆盖。Exa、Parallel 和 Consensus 提供相关条目发现，Firecrawl 用于限定范围的公开来源查找，TinyFish 核对作者归档，最终以下述期刊、正式会议、机构库、DataCite/Zenodo 与本地原件为证。标题、DOI 和证据位置列在下面；“查摘要”或“指定段落”只支持注明的结论。

## 源研究与发布追踪

| 证据 | 本轮读取位置与核查结果 | 采用范围 |
| --- | --- | --- |
| Schreurs 等，Nature Communications 15:2368，2024 | 读取原文主要数据、化学测量、面板、模型及实验验证方法。250 款产品、226 化学属性、约 18 万条公开消费者评论与训练面板是不同统计层。作者归因及其后受控加料的证据性质不同 | 附件溯源、术语和化学解释。本队和作者很大程度同源，比分不能当独立复现。[原文 DOI 10.1038/s41467-024-46346-0](https://www.nature.com/articles/s41467-024-46346-0) · [本地 PDF](../references/literature/B01.pdf) |
| 2024 归档的公开后续版本 | 概念 DOI 注册清单连到 2024 初版记录与 2026 v4、v5。v5 展示更正说明和公开校验值。v5 的原始分及本地初赛 v4 原始分逐格比过，全部编号更正。v5 补充工作簿的发布 MD5 与本地既存补充表一致 | 用 v5 ID 做可直接核对的外部原始评分连接。附件 4 的标准分和上游评分的 12 个复算差异仍保留。记录不作为任何私人联络的证明。[概念 DOI](https://doi.org/10.5281/zenodo.10441668) · [v5](https://zenodo.org/records/23765927) · [版本交叉表](evidence/PANEL_ID_CROSSWALK.csv) |
| Schreurs 等，Nature Communications 17:12004，2026-12-01 | 阅读全文 pp.2、5–11、Methods pp.11–15，另核对补充 Fig. S8–S13、Table S1–S3。174 商业酒覆盖 12 类，224 化学参数，78 面板输出及另 3 项 RateBeer。可取得有独立研究编号的 v7 公开表，RateBeer 分数依其数据条款未包含。2026 模型在研究内做 7×7 嵌套验证。抽样、感官词汇与量表校正方案不同于 2024 | 独立研究，能支撑机制和实验设计。产品身份没有可验证的跨数据对照，禁止据此当无重叠的外部竞赛测试。归档标签有 38 条 NABLAB，公开 ABV 严格小于 0.5 的是 37 条，样本 322 写为 Blond、0.615。此差异保留原样，阈值/类别不能相互替代。[DOI 10.1038/s41467-026-79234-w](https://www.nature.com/articles/s41467-026-79234-w) · [Zenodo v7](https://zenodo.org/records/23353985) · [本地全文](evidence/followup_fulltext.pdf) · [补充材料](evidence/followup_supplement.pdf) · [数据核查](evidence/FOLLOWUP_ARCHIVE_CHECK.json) |

2026 论文将甘油/糊精同选定无醇基酒、乙醇对照和盲评连接起来，可为酒体和甜感的大方向提供受控证据。组合的香气或暖感因基质而异，研究者在结果和讨论中报告原酒与处理酒的喜好并未处处改善。少数基酒的加标结果说明某种感官干预有希望。作为生产条件变更或跨风格阈值，需要额外验证。引用文献里的商业无醇定义时保留其研究设定。[2026 原文 Fig. 4–6 和 Discussion](https://www.nature.com/articles/s41467-026-79234-w)

## 化学与感官

| 原始来源 | 证据与使用条件 |
| --- | --- |
| Piornos 等，J. Agric. Food Chem. 68:10088–10096，2020 | 读取公开全文实验方法、重组/省略评定、Table 2 与结果讨论。冷接触发酵样品经 GC–MS 识别并定量 27 个活性香气物，用 10 位训练品评员和模拟基质比较省略组；methional、3-methylbutanal、(E)-β-damascenone、phenylacetaldehyde 等对特定样品麦汁/蜂蜜气味有证据。这里推断来自添加/省略实验，向其他工艺和基质迁移需复测。[DOI 10.1021/acs.jafc.0c03902](https://centaur.reading.ac.uk/92873/) · [本地 PDF](evidence/piornos_2020.pdf) |
| Ramsey 等，Food Chemistry: X 10:100121，2021 | 阅读全文的材料、QDA、表格和讨论。小试 RO 用 lager 和 stout 两种基酒（原约 5% ABV，处理后约 0.5%），12 位训练面板，多个处理重复。脱醇伴随挥发物与感官变化，麦芽感更弱，效应依基质和处理。适合支持同一基酒前后与不同工艺分开对照。[DOI 10.1016/j.fochx.2021.100121](https://pmc.ncbi.nlm.nih.gov/articles/PMC8220173/) |
| Ramsey 等，Food Chemistry: X 9:100114，2021 | 阅读全文方法 2.1–2.4 和结果；18 款商业无醇 lager，10 位训练员描述性评估，子集 11 款做消费者口味测试。成品化学/感官变异不足以只用标签工艺解释，原料与处理可能混杂。支持保留多参照和工艺证据。[DOI 10.1016/j.fochx.2021.100114](https://www.sciencedirect.com/science/article/pii/S259015752100002X) |
| Meilgaard 等的感知阈值原始论文和术语 | 查阅两篇可见摘要和数据方法摘要。1978 的外加二乙酰阈值随啤酒中内源浓度而变，不同面板 DMS 敏感度明显不同。1993 感官阈值报告 2-nonenal 约 0.1 µg/L，折算 0.0001 mg/L，可作为文献敏感性点，尚缺本题基质与异构体对应验证。IUPAC LOD 定义是分析方法的检出能力，不能由感知阈值或半最小值倒推。[DOI 10.1094/ASBCJ-36-0073](https://www.tandfonline.com/doi/abs/10.1094/ASBCJ-36-0073) · [DOI 10.1016/0950-3293(93)90158-3](https://www.sciencedirect.com/science/article/pii/0950329393901583) · [IUPAC 10.1351/goldbook.L03540](https://goldbook.iupac.org/terms/view/L03540) |
| Piornos 等的低/无醇综述，2022 | 阅读关于啤酒风味醛、麦汁味、受限发酵与脱醇的章节。用于整理化学相互作用和各工艺的候选差异，工艺效应仍以具体原始实验为据。[DOI 10.1111/1541-4337.13068](https://doi.org/10.1111/1541-4337.13068) |

## 方法证据

| 来源 | 阅读与本题含义 |
| --- | --- |
| Stuart，Statistical Science 25:1–21，2010 | 公开全文 §§2–5，匹配的设计阶段、平衡、支持域和目标人群。匹配依赖已观察混杂与重叠。本题粗类无对照，先限定问题能够在哪些人群研究。[DOI 10.1214/09-STS313](https://doi.org/10.1214/09-STS313) · [本地全文](evidence/stuart_2010.pdf) |
| Li & Li，Bioinformatics 24:1175–1182，2008；Witten & Tibshirani，JRSS B，2009 | 核对前者网络惩罚 §2 的 Laplacian、后者方法与逆协方差收缩。原任务不是啤酒，迁移需要无图和替换图的同折消融。训练折图、先验图和全数据图各有不同统计条件。[DOI 10.1093/bioinformatics/btn081](https://doi.org/10.1093/bioinformatics/btn081) · [DOI 10.1111/j.1467-9868.2009.00699.x](https://doi.org/10.1111/j.1467-9868.2009.00699.x) |
| Le Morvan 等，NeurIPS 34，2021 | 公开全文 §§2–5，带缺失回归的 Bayes 问题、插补后学习与模拟。渐近结果不能当 250 样本的实测结论。简单插补+缺失指示具备低成本对照价值。[会议全文 2106.00311](https://proceedings.neurips.cc/paper_files/paper/2021/hash/5fe8fdc79ce292c39c5f209d734b7206-Abstract.html) · [本地全文](evidence/le_morvan_2021.pdf) |
| Lei 等，JASA 113:1094–1111，2018；Romano 等，NeurIPS 32，2019 | 读取既存 Lei 全文的 split conformal 与假设。核对 CQR §2–3 量化异方差和校准方法。适用于定义清楚的单响应与预先构造的一次联合分数，但保留校准样本不足时无限宽的可能。[DOI 10.1080/01621459.2017.1307116](https://arxiv.org/abs/1604.04173) · [Lei 本地全文](../references/literature/U01.pdf) · [CQR 会议全文](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5103c3584b063c431bd1268e9b5e76fb-Abstract.html) |
| Zaffran 等，ICML PMLR 202:40578–40604，2023；Tibshirani 等，NeurIPS 32，2019 | 读前者 §§2–6 和定理条件，插补后总体覆盖与某个缺失图样覆盖分开；读后者的协变量偏移和权重条件，稳定条件分布、正重叠与可信权重是关键。严重缺失和新厂/线有可能破坏这些条件。[ICML 原文](https://proceedings.mlr.press/v202/zaffran23a.html) · [本地全文](evidence/zaffran_2023.pdf) · [偏移论文 1904.06019](https://arxiv.org/abs/1904.06019) |

任务对照优先用容易复核的原文结论。作者或方法论文的外部样本、公开特征重要性、模型或补充分数都不会自动成为本赛道的独立训练/验证数据。当前公开登记中未找到比 2024 数据归档 v5 更新的同概念 DOI 版本。这一结论的范围是可见公开记录，私人更正或未索引版本仍无法核查。

