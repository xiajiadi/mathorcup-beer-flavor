# MathorCup A：啤酒风味研究与复现

> 当前论文使用排版修订流程，正文/完整版及三级目录、公式、页脚的复现入口见 `paper_v2/修订版复现说明.md`。模型、数值和原35幅科学图保持不变；新增第36幅全文技术路线图。

本目录是AI参与生成和实际运行的研究材料，包含三问实现、结果、模型、35幅科学图及论文源稿。正式竞赛要求核心建模、算法设计、求解与分析由队员独立完成；本技术包及AI披露不能替代该要求。队伍采用前应独立研究、确认并如实记录人工工作。

## 输入与环境

已验证：Python 3.12.13、requirements.txt所列版本，Windows 11 / PowerShell 7，CPU计算。新建隔离环境（不要全局安装）：

```powershell
uv venv --python 3.12.13 .venv
uv pip install --python .venv\Scripts\python.exe -r solution\requirements.txt
```

官方附件不重复分发。将包含1.csv、2.csv、3.xlsx、4.csv、5.csv、6.csv、7.csv、8.xlsx的目录设为：

```powershell
$env:MATHORCUP_DATA_DIR = (Resolve-Path '<官方附件目录>').Path
```

作者原始评分为公开Zenodo v4（2026-10-24）：https://zenodo.org/records/23624915。使用以下数据下载/校验工具，或自行下载后设置MATHORCUP_RAW_SENSORY：

```powershell
.venv\Scripts\python.exe -X utf8 solution\acquire_raw_data.py
$env:MATHORCUP_RAW_SENSORY = (Resolve-Path 'references\zenodo_v4_2026-10-24\Raw sensory data anonymized.csv').Path
```

文件SHA256为78525c8cbbbd498578c451b06641969a20ada87d0fe4c67fe1e634ad34569628。下载器只接收该已核验版本，不执行远程代码；版本变化会明确失败。匿名beer_name通过38维数值指纹映射；另外12维的源标准化处理仍未完全确认。

## 直接使用保存模型

模型推断不需要重新训练或原始评分文件。输入CSV的化学列名与官方1.csv一致；缺列作为NaN插补，完全无已知化学列则报错。

```powershell
.venv\Scripts\python.exe -X utf8 solution\run_all.py --predict '<新样本CSV>' --output 'solution\results\new_predictions.csv'
```

输出含原始均值、均值共识等级及预测区间。区间保证不自动延伸到合成/反事实配方。joblib仅加载本交付的可信模型，不加载未知来源pickle。

## 从原始数据完整复现

在包含solution文件夹的项目根目录依次执行：

```powershell
.venv\Scripts\python.exe -X utf8 solution\run_all.py --stages data
.venv\Scripts\python.exe -X utf8 solution\run_all.py --stages q1 benchmark
.venv\Scripts\python.exe -X utf8 solution\q1_sensitivity.py
.venv\Scripts\python.exe -X utf8 solution\weight_solver_audit.py
.venv\Scripts\python.exe -X utf8 solution\run_all.py --stages q2 q3 design
.venv\Scripts\python.exe -X utf8 solution\extra_evidence.py
.venv\Scripts\python.exe -X utf8 solution\q1.py --plots-only
.venv\Scripts\python.exe -X utf8 solution\publication_visuals.py --scope all --migration-view exploratory
.venv\Scripts\python.exe -X utf8 solution\verify_submission.py --artifacts-only
```

为复现最终图29的独立全数据探索，主Q3完成后运行`.venv\Scripts\python.exe -X utf8 solution\q3_feasible_design.py`进行残差锚定的稀疏方向候选搜索，再运行`solution\verify_q3_extension.py`独立核对50维源/后画像、约束、非零改动和目标距离；结果写入独立`q3_feasible_design*`文件，不覆盖主Q3迁移表或任何外层验证。

Q1需三外折及全量预测器全部完成，Q3才会生成最终感官画像、对应外折迁移和三问联表。完整Q1是多小时的CPU任务，模型推断远快于训练。Q2包含450个CatBoost拟合及5000个40树ExtraTrees重采样模型；100轮抽样索引、完整重要性长表均保存。其他随机种子的划分文件不代表已执行重复嵌套训练。

## 缓存与重绘

支撑包不含q1_cache或data_bundle.npz。新环境从data阶段构建；Q1缓存身份绑定X/Y原始行序、特征语义、模型训练AST、种子、参数族及依赖版本。身份不一致或无身份旧缓存不会自动复用；请先备份/重命名旧缓存再重训。本次已独立回放验证的历史缓存可用`q1.py --record-verified-cache-identities`迁移，该命令要求核心核验和权重审计先通过。

Q1重绘：`q1.py --plots-only`。Q2重绘：`q2.py --plots-only`（保留新网络图，更新16—22），其`--postprocess`会从已保存OOF/Bootstrap重建完整摘要。Q3绘图在其统一运行末尾生成。最后运行`publication_visuals.py --scope all --migration-view exploratory`统一生成14/15/26/29/33—35，不应在其后重跑旧绘图覆盖。35幅科学图均提供PNG（300 dpi）、PDF和SVG。论文图号与源fig编号映射见tables/paper_figure_index.csv。

## Word、PDF及工作簿

文档导出是独立于科学训练的可选工具链：Node.js、docx@9.6.1；三份结果XLSX作者工具使用Codex运行时提供的@oai/artifact-tool@2.8.106。该SDK不保证在普通公共npm源可得；已导出的四份XLSX及所有CSV无需SDK即可审查。SDK不可用不影响Python建模、模型推断或CSV结果复算。MATHORCUP_NODE可指定Node可执行文件，MATHORCUP_NODE_MODULES可指定文档依赖根目录。

在具备上述导出环境、Microsoft Word/Excel及Poppler时：

```powershell
.venv\Scripts\python.exe -X utf8 solution\export_results.py --only q1 q2 q3 cards
pwsh -NoProfile -File solution\verify_workbooks.ps1
.venv\Scripts\python.exe -X utf8 solution\assemble_paper.py
node solution\build_docx.mjs
pwsh -NoProfile -File solution\render_paper.ps1
.venv\Scripts\python.exe -X utf8 solution\render_review.py
```

附件3采用openpyxl直接编辑原模板，避免SDK导入时既有行高减半；独立核验所有12卡行高、600输出格与summary公式。其余工作簿导出不调用该SDK的render，以避开当前Windows原生渲染器清理故障；改用Excel独立重算/预览。render_review.py只渲染所有页面和编号拼图，不伪造目检结论。实际检查后方可记录与PDF SHA256绑定的paper_visual_review.json，再运行verify_submission.py和package_submission.py。AI使用详情按用户要求留给队伍自行汇总，不由本流程生成。

## 主要结果和证据边界

- Q1：tables/q1_all_scores.csv为250×50长表，分实测原始均值、折外验证与全量设计；标准化预测NPZ、作者GBR四配置基线及配对比较分开保存。作者四配置不是完整原论文网格，发表的不同目标及协议成绩不直接作为本任务对照。
- Q2：tables/q2/q2_top3_50x3.csv含150条候选，完整模型231字段、候选身份与数量按feature_dictionary.csv的top3_eligible审定；低R²或低入选频率只作探索。1,265,000行Bootstrap长表留在CSV，避免超Excel行上限。
- Q3：artifacts/q3_generated.csv含360个完整化学谱；正式迁移表66行。五项目标的Q1均值与上界双重保护使66个迁移组合均回退原源谱，所以“约束通过”不代表完成了非零风格迁移。另有不覆盖主结果的探索性q3_feasible_design.csv，在6600个候选中为3/11源酒找到满足化学、感官、目标距离和实际改动门槛的设计；它是全数据设计探索，不是留出成绩。源酒28、119二乙酰缺失，约束只相对训练中位数填充值，不保证未知真实浓度不增。
- 附件3正式副本修正12处Barnyard误链接AG76→AG90；官方原始文件未修改。卡上两项未连入summary的乙醛栏无对应专家标签，均明确标“无标签”，不保留模板默认0分。
- 核验：verify_core.py回放模型并复算指标/约束；verify_q2.py从字典审定候选重排完整Bootstrap核对频率；verify_submission.py检查工作簿、图、Word/PDF与版面记录。检查通过是技术证据，不是队员独立完成或组委会认可的证明。

config中的报名编号用于最终文件命名。身份材料与签名由队员本人核对，未自动上传、联系第三方或代签。AI工具使用详情说明PDF由队伍另行编写并补入最终提交材料；正文相应图表和源码已经注明AI参与。
