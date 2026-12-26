# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Prepare typed workbook payloads from completed research tables (AI-assisted).

Python reads and calculates; build_results_xlsx.mjs authors the workbooks.
No original workbook or official attachment is modified.
"""

from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"
TAB = HERE / "tables"
OUT = HERE / "results"


def frame(path):
    return pd.read_csv(path).replace([np.inf, -np.inf], np.nan)


def data_sheet(name, title, df, notes="", formulas=None):
    for column in df.select_dtypes(include=["object", "str"]).columns:
        lengths = df[column].dropna().astype(str).str.len()
        if len(lengths) and lengths.max() > 32767:
            raise ValueError(f"Excel cell text limit exceeded: {name}/{column}; normalize to rows")
    # pandas.to_json gives valid JSON nulls, actual numbers, and no NaN tokens.
    return {
        "name": name,
        "title": title,
        "notes": notes,
        "headers": df.columns.tolist(),
        "rows": json.loads(df.to_json(orient="values", force_ascii=False)),
        "formulas": formulas or {},
    }


def overview(rows):
    rows = list(rows) + [
        [
            "AI参与",
            "代码、分析与本表由OpenAI Codex（GPT-6.1-sol）参与生成；不能据此代替队员独立完成，详见AI工具使用详情说明。",
        ]
    ]
    return data_sheet(
        "说明",
        "结果使用与证据边界",
        pd.DataFrame(rows, columns=["项目", "说明"]),
        "250款独立啤酒；所有成绩采用留出啤酒，设计输出另行标记。",
    )


def q1_payload():
    scores = frame(TAB / "q1_all_scores.csv")
    names = list(dict.fromkeys(scores.target))
    beers = list(dict.fromkeys(scores.beer))
    wide = (
        scores.pivot(index=["beer", "style"], columns="target", values="fullfit_raw_mean")
        .reindex(columns=names)
        .reset_index()
    )
    grades = wide.copy()
    grades.iloc[:, 2:] = np.nan
    formulas = {}
    from openpyxl.utils.cell import get_column_letter

    for j in range(2, len(wide.columns)):
        col = get_column_letter(j + 1)
        formulas[f"{col}5:{col}{4 + len(wide)}"] = [
            [f"=MAX(0,MIN(6,ROUND('全量设计均值'!{col}{i + 5},0)))"] for i in range(len(wide))
        ]
    comparison = frame(TAB / "q1_model_comparison.csv")
    author = frame(TAB / "q1_author_family_metrics.csv")
    sheets = [
        overview(
            [
                ["任务", "问题一：250款×50项评分、均值共识等级及留出性能"],
                ["全量设计", "全数据拟合结果，用于给定样本评分和设计；不代表泛化成绩"],
                ["折外验证", "每款酒仅由未见过该酒的外层模型预测；与全量设计分开"],
                ["等级", "0—6，floor(均值+0.5)，恰半分向上；不是单个品评员或众数"],
                ["区间", "独立split conformal，名义95%逐属性边际区间；新配方不自动满足覆盖"],
                ["基线", "作者GBR参数族四配置的逐目标嵌套重训；并非原文全部网格复现"],
                ["来源", "官方1/4/8及作者Zenodo v4；细节见论文、字典和来源校验表"],
            ]
        ),
        data_sheet(
            "全量设计均值",
            "全量拟合：原始0—6评分均值",
            wide,
            "按官方beer键；该表不是外层性能评价。",
        ),
        data_sheet(
            "全量设计等级",
            "均值共识等级（公式由均值计算）",
            grades,
            "公式链接“全量设计均值”；整数输出限制0—6。",
            formulas,
        ),
        data_sheet(
            "折外与全量长表", "完整250×50预测与实测均值对照", scores, "oof=留出；fullfit=全量设计。"
        ),
        data_sheet("模型比较", "共同外层划分的模型比较", comparison),
        data_sheet("逐目标性能", "50项属性×模型的留出性能", frame(TAB / "q1_target_metrics.csv")),
        data_sheet("强GBR基线", "作者参数族四配置基线：逐属性", author),
        data_sheet(
            "缺失噪声压力", "留出样本上的缺失与测量扰动", frame(TAB / "q1_stress_tests.csv")
        ),
        data_sheet("权重敏感性", "预设收缩强度的敏感性", frame(TAB / "q1_sensitivity_lambda.csv")),
        data_sheet(
            "聚合敏感性", "原始评分标签定义的影响", frame(TAB / "q1_sensitivity_aggregation.csv")
        ),
    ]
    return {
        "kind": "q1",
        "sheets": sheets,
        "expected_beers": len(beers),
        "expected_targets": len(names),
    }


def q2_payload():
    root = TAB / "q2"
    dictionary = frame(TAB / "feature_dictionary.csv")
    n_candidates = int(dictionary.top3_eligible.astype(str).str.lower().eq("true").sum())
    mapping = [
        ("完整Top3", "50项×3个具体化合物", "q2_top3_50x3.csv"),
        (
            "重采样频率",
            f"{n_candidates}化合物×50项的真实100轮重采样汇总",
            "q2_bootstrap_top3_compounds.csv",
        ),
        ("模型性能", "逐项解释器的折外成绩", "q2_target_model_metrics.csv"),
        ("排名一致性", "不同原理方法Top-3集合的一致性", "q2_cross_method_jaccard_by_target.csv"),
        ("风格内关联", "风格内秩相关的方向核验", "q2_spearman_style_adjusted.csv"),
        ("重采样集合稳定性", "各项Top-3集合的一致性", "q2_bootstrap_jaccard_by_target.csv"),
        ("网络模块稳定性", "模块入选的重采样稳定性", "q2_bootstrap_module_stability.csv"),
    ]
    sheets = [
        overview(
            [
                [
                    "候选范围",
                    f"完整231字段模型中，审定的{n_candidates}个具体化学实体可入选Top-3；单位不作为身份判断规则",
                ],
                ["筛选规则", "按留出样本平均绝对TreeSHAP排序；风格调整模型为主"],
                ["稳定性", "100轮风格分层有放回重采样，每轮真实重训50个ExtraTrees模型"],
                ["频率含义", "算法和当前样本条件下的Top-3入选频率，不是因果概率"],
                ["低可预测属性", "R²低或频率低的候选仅供探索；见完整表的标记与正文"],
                ["完整记录", "超100万行重采样长表保存在支撑包CSV，避免超过Excel行上限"],
            ]
        )
    ]
    for name, title, file in mapping:
        path = root / file
        if not path.exists():
            raise FileNotFoundError(path)
        sheets.append(data_sheet(name, title, frame(path)))
    return {"kind": "q2", "sheets": sheets}


def q3_payload():
    sheets = [
        overview(
            [
                ["任务", "Tripel/Kriek/Lambic各120个完整231字段设计，Pils/Lager向Tripel迁移"],
                ["设计含义", "经验化学尺度上的候选谱，不是可直接执行的酿造配方"],
                ["缺陷约束", "浓度严格不增与超阈程度不增分别列示；感官模型代理单独核验"],
                ["内标与派生", "内标固定，四个sum字段通过门槛后作统计重建，caloric保留联合"],
                ["分布评价", "66个风格×外层单元；相关样本不足时留空，不填零"],
                ["因果限制", "感官变化为Q1模型预测；没有新酒实际品评或干预实验"],
                ["主迁移结论", "66条主记录均回退源谱；不能把约束通过称为迁移成功"],
                ["探索扩展", "独立6600候选搜索为3/11源找到非零代理可行设计；未计入外层成绩"],
            ]
        )
    ]
    mapping = [
        ("生成完整化学谱", "三风格360×231完整生成谱", "q3_generated.csv"),
        ("生成感官画像", "统一Q1评分器的生成感官画像", "q3_sensory_profile.csv"),
        ("迁移完整化学谱", "11个源酒×3方法×2约束版本", "q3_migration.csv"),
        (
            "迁移完整感官画像",
            "66条迁移记录的全部50项评分与区间",
            "q3_migration_sensory_profile.csv",
        ),
        ("迁移缺陷代理核验", "66×5项模型均值与上界的最终不增核验", "q3_migration_sensory.csv"),
        ("迁移方法汇总", "目标接近度、改动与代理保护", "q3_migration_methods.csv"),
        ("逐项约束", "逐方法、约束类型及缺陷的最终核验", "q3_constraint_summary.csv"),
        (
            "源测量可用性",
            "约束基准为实测或填补值的逐项说明",
            "q3_migration_source_measurement_audit.csv",
        ),
        ("外层分布验证", "22风格×3外层单元", "q3_validation.csv"),
        ("生成对照", "独立边缘、全局与条件高斯消融", "q3_ablation.csv"),
        ("折外迁移", "源酒由对应未见该酒的Q1模型评价", "q3_migration_outer_sensory.csv"),
        (
            "折内重建器选择",
            "外层训练内部选择派生量模型的证据",
            "q3_migration_outer_derived_selection.csv",
        ),
        ("派生量诊断", "统计重建阈值与保留决定", "q3_derived_rebuild_summary.csv"),
        ("收缩敏感性", "小样本收缩参数的敏感性", "q3_sensitivity.csv"),
        ("关键成分联动", "Q2候选、Q3变化与Q1感官响应衔接", "q3_migration_key_compounds.csv"),
        (
            "主搜索网格诊断",
            "预设41点网格的逐项违反与目标距离",
            "q3_migration_proxy_alpha_diagnostic.csv",
        ),
        ("探索设计谱", "独立最终设计扩展；不覆盖主迁移结果", "q3_feasible_design.csv"),
        (
            "探索逐源汇总",
            "6600候选搜索中3个非零可行设计与8个源回退",
            "q3_feasible_design_search_summary.csv",
        ),
        (
            "探索完整画像",
            "11个探索设计全部50项source/after评分",
            "q3_feasible_design_full_sensory_profile.csv",
        ),
        ("探索感官保护", "选中设计五项均值及上界约束", "q3_feasible_design_sensory.csv"),
        ("探索化学保护", "选中设计逐项化学严格不增核验", "q3_feasible_design_constraint_audit.csv"),
    ]
    for name, title, file in mapping:
        path = ART / file
        if not path.exists():
            raise FileNotFoundError(path)
        df = frame(path)
        if not len(df):
            raise ValueError(f"Unfinished empty result: {path}")
        notes = ""
        if file == "q3_migration_methods.csv":
            # Serialized lists exceed Excel's 32767-character cell limit.
            # The same observations are normalized into dedicated sheets/CSV.
            df = df.drop(columns=["sensory_proxy_grid"], errors="ignore")
            notes = (
                "逐酒代理保护见“迁移缺陷代理核验”；完整α网格见“主搜索网格诊断”。原CSV保留完整结构。"
            )
        sheets.append(data_sheet(name, title, df, notes=notes))
    return {"kind": "q3", "sheets": sheets}


def cards_payload():
    from data import _attachment_dir

    source = _attachment_dir() / "3.xlsx"
    scores = frame(TAB / "q1_all_scores.csv")
    mapping = json.loads((TAB / "template_map.json").read_text("utf-8"))
    changes = []
    for beer in range(1, 13):
        block = scores[scores.beer == beer].set_index("target")
        if len(block) != 50:
            raise ValueError(f"Expected 50 targets for beer {beer}")
        for field in mapping["fields"]:
            target = field.get("official_attachment4_target")
            if target is None:
                continue
            value = int(block.loc[target, "fullfit_grade"])
            cell = "AG90" if target == "barnyard" else field["card_output_cell"]
            changes.append(
                {
                    "sheet": f"beer_{beer}",
                    "cell": cell,
                    "value": value,
                    "target": target,
                    "beer": beer,
                }
            )
            for selector in field.get("selector_cells_for_scores_1_to_6", []):
                changes.append({"sheet": f"beer_{beer}", "cell": selector, "value": None})
            if value > 0 and field.get("selector_cells_for_scores_1_to_6"):
                changes.append(
                    {
                        "sheet": f"beer_{beer}",
                        "cell": field["selector_cells_for_scores_1_to_6"][value - 1],
                        "value": "×",
                    }
                )
        changes.append(
            {
                "sheet": f"beer_{beer}",
                "cell": "S93",
                "value": "乙醛无标签；其余为模型共识等级。",
            }
        )
        changes.append({"sheet": f"beer_{beer}", "cell": "C3", "value": "模型评分（非实际品评员）"})
    for beer in range(1, 13):
        for item in mapping["unlinked_unmeasured_card_outputs"]:
            changes.append(
                {
                    "sheet": f"beer_{beer}",
                    "cell": item["output_cell"],
                    "value": item["export_value"],
                }
            )
    corrections = [
        {"sheet": "summary", "cell": f"AX{beer + 1}", "formula": f"=beer_{beer}!$AG$90"}
        for beer in range(1, 13)
    ]
    # Determine the barnyard summary column from the template, rather than assuming AX forever.
    barnyard = next(
        f for f in mapping["fields"] if f.get("official_attachment4_target") == "barnyard"
    )
    for beer, item in enumerate(corrections, 1):
        item["cell"] = f"{barnyard['template_summary_column']}{beer + 1}"
    return {
        "kind": "cards",
        "template": str(source),
        "changes": changes,
        "corrections": corrections,
        "sheets": [
            overview(
                [
                    ["输出含义", "12张评分卡按官方beer编号1—12填写全量模型群体均值共识等级"],
                    [
                        "与个人卡差异",
                        "子描述的群体均值可能低于总体均值，因此输出格直接写模型整数，不沿用个人勾选即继承总体强度的公式",
                    ],
                    [
                        "原模板修复",
                        "summary的barnyard错误链接AG76（Stale hops）；本副本改为AG90（实际Barnyard），12处均修复",
                    ],
                    ["原始保存", "官方3.xlsx未修改；布局及其他summary公式保留在结果副本"],
                    [
                        "可核验范围",
                        "summary的50项有专家观测；卡上另有两项未连入summary的乙醛栏，无对应标签，标明“无标签”而不保留默认0分",
                    ],
                    ["区间与验证", "全部250款的折外成绩、均值及区间在Q1完整结果工作簿"],
                ]
            )
        ],
    }


def find_node():
    configured = os.environ.get("MATHORCUP_NODE")
    if configured:
        return configured
    bundled = (
        Path.home() / ".cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe"
    )
    if bundled.exists():
        return str(bundled)
    found = shutil.which("node")
    if not found:
        raise FileNotFoundError("Node.js is needed for the documented XLSX authoring tool")
    return found


def export_preserved_cards(payload):
    """Edit the original template directly, preserving native row/column geometry.

    The SDK round-trip was measured to halve existing row heights, clipping
    the score-card text. Direct template edits avoid that import conversion.
    """
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.workbook.properties import CalcProperties

    workbook = openpyxl.load_workbook(payload["template"])
    for change in payload["changes"]:
        cell = workbook[change["sheet"]][change["cell"]]
        cell.value = change["value"]
        if change.get("target"):
            cell.font = Font(name="Arial", size=10, color="24557A", bold=True)
    for change in payload["corrections"]:
        workbook[change["sheet"]][change["cell"]] = change["formula"]
    info = workbook.create_sheet("填表说明", 0)
    info.append(["项目", "填写含义与核验依据"])
    for row in payload["sheets"][0]["rows"]:
        info.append(row)
    info.column_dimensions["A"].width = 24
    info.column_dimensions["B"].width = 96
    for row in info:
        info.row_dimensions[row[0].row].height = 43
        for cell in row:
            cell.alignment = Alignment(vertical="center", wrap_text=True)
            cell.font = Font(name="Microsoft YaHei", size=11)
    for cell in info[1]:
        cell.fill = PatternFill("solid", fgColor="24557A")
        cell.font = Font(name="Microsoft YaHei", size=11, bold=True, color="FFFFFF")
    info.freeze_panes = "B2"
    workbook.calculation = CalcProperties(calcId=191029, fullCalcOnLoad=True, forceFullCalc=True)
    workbook.save(payload["output"])
    print(
        json.dumps(
            {
                "kind": "cards",
                "completed": True,
                "template_geometry_preserved": True,
                "output": payload["output"],
            },
            ensure_ascii=False,
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["q1", "q2", "q3", "cards"],
        default=["q1", "q2", "q3", "cards"],
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    config = json.loads((HERE / "config.json").read_text("utf-8"))
    team = config.get("team_id") or "队号待填"
    manifest = []
    for kind in args.only:
        payload = globals()[kind + "_payload"]()
        payload["team_id"] = team
        labels = {
            "q1": "Q1_完整评分与验证",
            "q2": "Q2_完整Top3与稳定性",
            "q3": "Q3_风格生成与迁移",
            "cards": "Q1_附件3品评卡填写",
        }
        payload["output"] = str(OUT / f"{team}_{labels[kind]}.xlsx")
        payload_path = ART / f"workbook_payload_{kind}.json"
        payload_path.write_text(
            json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8"
        )
        if kind == "cards":
            export_preserved_cards(payload)
        else:
            subprocess.run(
                [find_node(), str(HERE / "build_results_xlsx.mjs"), str(payload_path)],
                check=True,
                cwd=HERE,
            )
        manifest.append(
            {"kind": kind, "file": Path(payload["output"]).name, "sheets": len(payload["sheets"])}
        )
    (ART / "workbook_export_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
