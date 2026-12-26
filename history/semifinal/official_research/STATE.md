# 2026 MathorCup A 赛道复赛科研准备

2026-12-04 · **CONDITIONAL READY（有条件就绪）**。当前资料可以支持团队独立开始酒款层建模。题面同粗类对照、五缺陷统一真风险、真实批次验证分别受数据支持范围限制。集中阅读[建模就绪总报告](MODELING_READINESS_REPORT.md)。

## 研究交付

| 文件 | 内容 |
| --- | --- |
| [PROBLEM_ANALYSIS.md](PROBLEM_ANALYSIS.md) | 正式题面对应、要求与解释、初赛三问继承 |
| [DATA_AUDIT.md](DATA_AUDIT.md) | 9 份正式附件、作者 v5 更正、两套类别、尺度和泄漏 |
| [DATA_DICTIONARY.csv](DATA_DICTIONARY.csv) | 来源、角色、尺度、阈值参考及字段统计 |
| [Q1_RESEARCH.md](Q1_RESEARCH.md) | 低/无醇效应识别、对照支持和工艺机制 |
| [Q2_RESEARCH.md](Q2_RESEARCH.md) | 三模态、多任务、缺失、联合风险与共形 |
| [METHOD_ATLAS.md](METHOD_ATLAS.md) | 方法原理、输入输出、适用性、对照、停止条件与实现 |
| [LITERATURE_REVIEW.md](LITERATURE_REVIEW.md) | 原文定位、来源辨析、实证与方法范围 |
| [EVALUATION_RESEARCH.md](EVALUATION_RESEARCH.md) | 外折、缺失模拟、泄漏检查、概率和覆盖指标 |
| [ENGINEERING_READINESS.md](ENGINEERING_READINESS.md) | 环境、资产、运行命令和实测 |
| [MODELING_READINESS_REPORT.md](MODELING_READINESS_REPORT.md) | 状态判定和需队员锁定的决策 |

AI 使用记录按最后的任务要求，由参赛队员自行完成。

## 原始与复核证据

- [题面四页提取文字](evidence/OFFICIAL_PROMPT_EXTRACT.txt) · [附件版本清单](evidence/ATTACHMENT_SHA256.csv) · [初赛冻结件复查](evidence/INITIAL_ASSETS_RECHECK.json)。
- [字段聚合统计](evidence/DATA_AUDIT_RESULTS.json) · [70 个字段尺度复查](evidence/TRANSFORM_RECHECK.csv) · [品评卡公式与目标](evidence/CARD_FIELD_MAP.csv) · [旧通用检查器输出](evidence/CHECK_DATASET_CLI.json)。
- [v5 逐人发布表](evidence/zenodo_v5_raw_sensory.csv) · [逐款 ID 对照](evidence/PANEL_ID_CROSSWALK.csv) · [概念版本 DataCite 返回](evidence/datacite_original_title.json) · [新研究数据核查](evidence/FOLLOWUP_ARCHIVE_CHECK.json)。
- [2026 论文](evidence/followup_fulltext.pdf) · [补充实验](evidence/followup_supplement.pdf) · [Piornos 风味实验](evidence/piornos_2020.pdf) · [Stuart 匹配](evidence/stuart_2010.pdf) · [Le Morvan 缺失](evidence/le_morvan_2021.pdf) · [Zaffran 缺失共形](evidence/zaffran_2023.pdf)。

## 工程入口

- [官方附件审计脚本](audit_attachments.py)和[本机环境及合成检查](check_readiness.py)。
- [通用接口](readiness_tools.py)和[实验登记模板](EXPERIMENT_RECORD.md)。
- [自动检查结果](evidence/ENGINEERING_CHECK.json)和[交付复核](evidence/FINAL_QA.json)。
