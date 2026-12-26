# 工程准备与实测范围

本轮文件和测试输出位于 `semifinal/official_research`。系统为 Windows，直接使用项目隔离环境的 Python 3.12.13。13 项初赛 Python 固定依赖成功导入且版本匹配，包括 numpy 2.5.4、pandas 3.1.0、scipy 1.18.1、scikit-learn 1.9.1、CatBoost 1.2.10、openpyxl 3.1.5、pypdf 6.21.2。该检查覆盖本机运行；全新机器安装、CUDA、Word/Excel 导出及完整旧训练尚未在本轮复测。[环境与合成检查结果](evidence/ENGINEERING_CHECK.json) · [初赛固定版本](../../solution/requirements.txt)

## 复赛附件和旧工程入口

| 资产 | 本轮检查 | 复用条件 |
| --- | --- | --- |
| 官方附件、初赛冻结件 | 9/9 官方附件与初赛/历史哈希一致。初赛本地待上传 PDF、XLSX、源码 ZIP 的 SHA-256 全与冻结清单一致。ZIP 85 项、75 个 Python 文件，CRC 通过；当前 7 份主模块语法可解析 | 平台实际提交版仍缺正式回执。资产可追溯，发布记录与本地快照分列。[旧资产复查](evidence/INITIAL_ASSETS_RECHECK.json) |
| [初赛主键与标签](../../solution/data.py) | 审阅 1/4 对齐、逐人标准化与 38 维指纹映射。重算映射能完全对上 v5 正式更正 | 复用字段对齐、原始分/标准化分分开读取及模板映射。配置切换到新原始补充后，保留版本特有 ID 和检测语义。旧 Bundle 或脚本路径不直接当复赛数据契约 |
| [初赛感官](../../solution/q1.py)与[敏感性](../../solution/q1_sensitivity.py) | 审阅外层划分、折内补值、候选集和共形量。旧保存模型回放来自赛前记录 | 可借鉴预处理和对照；新输出、风格、四档缺失和联合覆盖重新注册、校准与测评。既有全量模型只用于历史用途 |
| [初赛图与归因](../../solution/q2.py)、[生成](../../solution/q3.py) | 审阅角色与历史证据。旧排名混入全样本或同域相关结构时需逐入口核对。旧 Q3 代码和生成谱用于历史复现 | 保留图生成与约束检查思路，折内重新估计。无实测支撑时不能把优化目标、模拟缺陷、合成标签作为复赛真值 |
| [初赛总入口](../../solution/run_all.py)和旧核验器 | 本轮只读审查，原位核验器可能写回历史结果，前期已记录实例 | 复赛测试不能让旧入口在原始目录生成输出。复现旧研究时隔离运行目录和缓存 |

## 在项目目录运行

```powershell
.\.venv\Scripts\python.exe -X utf8 -B semifinal/official_research/audit_attachments.py
.\.venv\Scripts\python.exe -X utf8 -B semifinal/official_research/check_readiness.py
.\.venv\Scripts\python.exe -X utf8 -B semifinal/infrastructure/check_dataset.py '2026年MathorCup大数据挑战赛-赛道A复赛/附件/1.csv' --reference '2026年MathorCup大数据挑战赛-赛道A复赛/附件/4.csv' --output 'semifinal/official_research/evidence/CHECK_DATASET_CLI.json' --fail-on-issues
```

第一项生成附件/字典/映射与聚合数据审计，无模型训练。读取已有 v4 与本轮保留的 v5 和 2026 公开补充表，校验文件摘要。在输入版本不符时停止。第三项通用数据检查器已实际对 1.csv、4.csv 执行，返回 0，只核验结构、共享列及来源语义，附带每字段缺失和异常统计。[通用数据检查输出](evidence/CHECK_DATASET_CLI.json)

## 通用接口和合成检查

| 接口 | 断言内容 |
| --- | --- |
| `nested_mcar_masks(observed, rates, seed)` | 任意合法 2D 可见矩阵，仅遮原本可见格，四档共用同一个随机顺序、确保嵌套。自动测试重复种子、格数、原有缺失、非法率、空可遮场景 |
| `validate_partition(partitions, n_rows, groups)` | 拒绝行重叠、漏行、越界及同一酒跨折。校准和测试显式命名 |
| `union_status(events)` | 三态任一事件逻辑，在不完备标签中保留未知。调用方传入已按事前口径验证的状态 |
| `conformal_rank(calibration_size, alpha)` | 给一基阶数，无法有限校准时返回空。演示 90%/95% 小样本和 40 维 Bonferroni 边界 |
| `directional_change(…)` | 定义分数越高或误差越低两类退化，按正基线的最小分母规则允许报告相对变化 |

本机六项合成检查全部运行并通过，工具未用比赛真实样本拟合模型。合成已覆盖接口行为，尚未验证具体模型在 MAR/MNAR、成组遮盖、五类不完全真值或真实新批次上的性能。[接口](readiness_tools.py) · [测试](check_readiness.py) · [实验记录模板](EXPERIMENT_RECORD.md)

