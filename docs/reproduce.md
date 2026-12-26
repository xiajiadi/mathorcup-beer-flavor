# 复现实验

[返回首页](../README.md) · [提交版本与档案](archive.md)

## 先验证环境

在仓库根目录用 Python 3.12 创建虚拟环境。以下两种安装方法任选其一。首次运行只需要 CPU。

```bash
uv venv --python 3.12
uv pip install -r semifinal/requirements.txt
uv run --python .venv python scripts/demo.py --verify
```

没有 uv 时，Windows PowerShell 可直接使用 Python 3.12。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r semifinal/requirements.txt
.\.venv\Scripts\python.exe scripts/demo.py --verify
```

以下命令假设已激活虚拟环境。示例运行器会打印输出目录，重复运行时保留上次结果。

| 输出 | 如何阅读 |
| --- | --- |
| `preliminary.csv` | 5 款 × 50 项。原始均分、共识等级和区间，逐行对照[预期输出](../examples/preliminary_expected.csv) |
| `default/` | 5 款完整输入。风格与三档风险在 style_risk.csv，40 项感官评分在 sensory.csv |
| `heavy/` | 同一默认模型使用重缺测输入，检查行数。比较 n_measured 与 total_missing 可看到实际还剩多少读数 |
| `research/` | 代表折 r0_f0 的研究结果，包含联合区域参数。与[随包研究样例](../semifinal/results/inference_examples/predict_v4_heavy)对照 |
| `workspace/` | 根据输入文件的 SHA-256 校验结果重建的工作区，保留模型反序列化所需模块路径 |

运行器会比较初赛、复赛完整输入和研究模型的 CSV。浮点比较使用相对容差 1e-6、绝对容差 1e-7。加上 `--verify` 还会独立复算复赛汇总数据。这个步骤无需重新训练全部模型。

## 换成自己的化学测量

初赛可照[这份 CSV](../examples/preliminary.csv)准备列名。复赛请从[复赛 CSV](../semifinal/data/examples/full_input.csv)复制表头，核对[单位和变换](../history/semifinal/official_research/DATA_DICTIONARY.csv)。两轮的目标和字段不同。缺测值留空，不要填零。至少保留一项有效测量。

```bash
python solution/run_all.py --predict examples/preliminary.csv --output runs/my_scores.csv
python semifinal/src/prepare_workspace.py --out runs/lab --official data/semifinal
cd runs/lab/autonomous_solution_v4
python predict.py reference/v3/demo/heavy_input.csv --mechanism mcar --rate 0.7 --out my_beers
```

`runs/lab` 必须是新目录。把最后一条命令中的 CSV 换成自己文件的绝对路径。参数选择校准场景，不会自动遮掉输入。可用场景为随机缺失 `mcar`、按来源缺失 `by_origin` 和低值更易缺失 `mnar_low`，新增缺失率为 0、0.3、0.5、0.7。若实际检测方式不匹配，区间表现也可能不同。

`panel_any_gt_1` 表示五项指定品评均分中至少一项超过 1 的估计概率。这个标签来自品评记录，不能作为工厂实测缺陷率。整酒联合命中要求一款酒的 40 个实际均分同时落入区间。

## 复核论文数字

在[候选结果表](../semifinal/results/baselines/v3/candidate_metrics.csv)里固定 `mechanism=mcar`、`rate=0.7`、`task=interval`，再比较以下记录。

| 数据划分 | 区间方法 | 整酒命中 | 用途 |
| --- | --- | ---: | --- |
| paired | conditional | 92.1% | 首页退化曲线，750 条预测 |
| paired | tolerance_upper | 93.7% | 默认推理的区间方法，750 条预测 |
| alternate | tolerance_upper | 91.2% | 终稿摘要和第 29 页，250 条预测 |

三行共享 250 款酒。另分区改变了训练与留出方式，不能当作新酒厂验证。V4 研究模型在另分区的[交集区域](../semifinal/results/main/v4_summary.csv)实际命中 86.8%，外包区间包含 91.6%，判定区域时应读取 inside。

[风险校准结果](../semifinal/results/main/v4_summary.csv)取主分区、随机新增缺失 70%、risk、v3_calibrated，Brier 为 0.2344。这个分数衡量概率预测与真实事件的平方误差，越低越好。对照表里缺失的指标代表未报告，不能按 0 计入排名。

## 重训与研究

复赛在上面建立的工作区中运行。第一条命令只核算，接下来的命令写入工作区副本。

```bash
python verify_numeric.py --with-official
python mechanism.py
python research.py --fold r0_f0 --save-example
python research.py
python measure_v4.py
python diagnostics_v4.py
```

初赛请在仓库的独立副本根目录运行。下面按阶段重建基础实验，完整训练可能耗时数小时。终稿的跨风格搜索和重采样对照是后续实验，需结合[研究档案](archive.md)中的配置和中间结果查看。单次运行基础流水线不会重建所有论文修订版。

```powershell
$env:MATHORCUP_DATA_DIR = (Resolve-Path 'data/preliminary/附件').Path
$env:MATHORCUP_RAW_SENSORY = (Resolve-Path 'references/zenodo_v4_2026-10-24/Raw sensory data anonymized.csv').Path
python solution/run_all.py --stages data
python solution/run_all.py --stages q1 benchmark
python solution/run_all.py --stages q2 q3 design
```

[初赛原始说明](../solution/README.md)和[复赛原始说明](../semifinal/README.md)保留各自交付时的路径与版本。公开仓库已提供两轮赛题数据。历史排版脚本可能依赖 Windows、Word、Node.js 和原工作目录，使用训练或预测功能时无需运行它们。
