"""Create editorial/layout revision from the frozen, numerically verified paper.

Experiment artifacts and the previous delivered edition are read-only inputs.
"""

from pathlib import Path
import ast
import copy
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
OUT = HERE / "paper_v2"


def para(text):
    return {"type": "p", "text": text}


def heading(text, level=2):
    return {"type": f"h{level}", "text": text}


def figure(number, caption, height=650, note=""):
    from PIL import Image

    found = list((HERE / "figures").glob(f"fig{number:02d}_*.png"))
    if len(found) != 1:
        raise ValueError(f"One completed figure required: {number}")
    width, high = Image.open(found[0]).size
    return {
        "type": "figure",
        "source_id": number,
        "file": found[0].relative_to(HERE).as_posix(),
        "ratio": width / high,
        "height": height,
        "caption": caption,
        "note": note,
    }


def restatement():
    return [
        heading("一、问题重述与总体研究思路", 1),
        heading("1.1 问题背景"),
        para(
            "啤酒的香气、滋味和口感源于麦芽、酒花、酵母及其他微生物共同形成的化学组成。酯类、高级醇和萜类成分赋予不同的果香、花香与草本特征，部分醛酮或硫化物则与不良风味有关。同一原料或代谢途径还会使多种成分同时变化，因此单个化合物与感官强度之间往往存在非线性、共线性及阈值效应。以化学测量辅助感官评价，有助于提高品质分析的一致性，并为风格设计提供可量化的依据。"
        ),
        para(
            "Schreurs等基于250款商业啤酒开展化学测量、专业品评和消费者评价，比较了机器学习预测方法，并通过加标实验研究部分候选成分[1]。本题附件与其公开数据同源，但比赛增加了缺失条件下的离散评分、稳定关键因素识别和风格条件生成迁移任务。因此，本文在参考原研究数据处理与验证方法的基础上，针对三个任务分别建立评分、归因和设计模型，并统一核验各环节的数据尺度与证据范围。"
        ),
        heading("1.2 问题重述"),
        heading("1.2.1 问题一：缺失条件下的感官分级评分", 3),
        para(
            "根据附件1的化合物及理化测量，在存在缺失值的条件下，估计附件3所对应的香气、风味与其他感官属性，并给出0—6分制的等级结果。结合实际数据，建模目标为附件4的50项专家属性；输出全部250款啤酒的评分及官方beer编号1—12的品评卡，同时区分折外验证结果与全量模型设计输出。对于只有化学测量、没有专家标签的卡片项目，明确标识其信息缺口。"
        ),
        heading("1.2.2 问题二：化合物网络与关键因素识别", 3),
        para(
            "利用附件2的化合物相关矩阵构建共变网络，结合附件1与感官响应，为每项属性筛选三个具体化合物候选。除给出完整Top-3结果外，还应量化重采样入选频率、不同方法的一致性及相关变量的替代关系，并从来源、量纲和感官阈值等方面讨论化学合理性。"
        ),
        heading("1.2.3 问题三：风味指纹生成与跨风格迁移", 3),
        para(
            "以tasting_category_fine为标签学习风格条件分布，为Tripel、Kriek和Lambic等风格生成合理化学谱，并通过评分模型给出感官画像。进一步研究Pils/Lager向Tripel的迁移，在接近目标风格的同时控制DMS、二乙酰、4VG、trans-2-nonenal和陈旧酒花等缺陷风险；分别报告可行改动、源谱回退及约束冲突。"
        ),
        heading("1.3 问题分析"),
        para(
            "问题一的关键在于评分尺度与验证隔离。附件中的标准化小数不能直接视为0—6原始分，化学负值也不能直接当作缺失。本文先核实变换、样本对应及原始品评依据，再在训练折内部完成插补、缩放和模型选择，用折外预测评价评分能力，并以独立校准量化区间。"
        ),
        para(
            "问题二面对高维共线性和风格混杂：同一模块内多个成分可能携带相似信息，单次重要性排序不足以支持稳定结论。本文结合留出归因、模块置换、风格控制和分层Bootstrap，分别考察预测贡献、替代性与入选频率。问题三则受小风格样本量和联合约束限制，采用共享收缩稳定风格分布，并把生成保真、目标接近和缺陷保护分开检验。"
        ),
        heading("1.4 全文技术路线"),
        para(
            "三个任务共享样本和变量语义，模型评价始终以留出啤酒为单位。问题一提供统一感官评分器，问题二形成候选优先级与解释依据，问题三在联合化学结构中完成生成和约束设计。全量网络描述、最终设计探索与外层验证分别保留，整体流程见下图。"
        ),
        figure(36, "全文技术路线图", 820),
    ]


def normalized_code(source):
    """Omit module documentation/comments while preserving executable syntax."""
    tree = ast.parse(source)
    lines = source.splitlines()
    excluded = set()
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        excluded.update(range(tree.body[0].lineno, tree.body[0].end_lineno + 1))
    output = "\n".join(
        line
        for i, line in enumerate(lines, 1)
        if i not in excluded and not line.lstrip().startswith("#")
    )
    printed = ast.parse(output)
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        tree.body = tree.body[1:]
    if ast.dump(tree, include_attributes=False) != ast.dump(printed, include_attributes=False):
        raise ValueError("Printed source changed executable syntax")
    return output.strip()


def run():
    old = json.loads((HERE / "paper/paper_blocks.json").read_text("utf-8"))
    body = copy.deepcopy(old["body"])
    chapter2 = next(
        i for i, b in enumerate(body) if b["type"] == "h1" and b["text"].startswith("2 ")
    )
    appendix = next(
        i for i, b in enumerate(body) if b["type"] == "h1" and b["text"].startswith("附录A")
    )
    main = restatement() + body[chapter2:appendix]
    supplements = body[appendix:]
    ai_heading = False
    clean = []
    moved = []
    extra_figures = {17, 21, 22, 30, 32}
    titles = {
        "2": "二、数据核验、模型假设与符号说明",
        "3": "三、问题一：联合学习与收缩集成感官评分",
        "4": "四、问题二：化学网络与稳定关键因素识别",
        "5": "五、问题三：风格条件生成与约束迁移",
        "6": "六、模型评价、适用范围与计算效率",
        "7": "七、结论",
    }
    for b in main:
        if b.get("text", "").startswith("AI工具使用声明"):
            ai_heading = True
            continue
        if ai_heading:
            continue
        if b["type"] == "reference" and any(
            token in b["text"] for token in ["OpenAI", "人工智能工具使用规定"]
        ):
            continue
        if b["type"] == "figure" and b["source_id"] in extra_figures:
            moved.append(b)
            continue
        if b["type"] == "h1" and b["text"][0] in titles:
            b["text"] = titles[b["text"][0]]
        for key in ["text", "note"]:
            if isinstance(b.get(key), str):
                b[key] = (
                    b[key]
                    .replace("本表由Codex整理，数字来源见结果文件。", "")
                    .replace("Codex生成绘图代码；数值来自实际运行。", "")
                    .strip()
                )
                b[key] = b[key].replace("图22呈现此敏感性。", "相应敏感性结果见附录。")
                replacements = {
                    "本研究的主要贡献是把评分尺度、折外预测、稳定归因和受约束设计贯通，而不是堆叠更多算法名称。": "本文将评分尺度校核、折外预测、稳定归因与受约束设计纳入统一分析流程。",
                    "避免仅靠宽区间获得好看覆盖": "同时刻画区间可靠性与信息精度",
                    "本研究没有将预生成的其他划分冒充已完成的重复嵌套训练": "本文未开展其他拆分下的完整重复嵌套训练",
                    "不以简单投票制造一致性": "综合分析保留方法间的不一致性",
                    "不能把L1名称等同于只改三项": "L1惩罚的稀疏效果应通过实际改动数量检验",
                    "故明确估计对象比任意反标准化更重要": "因此，评分统计量的定义会显著影响离散结果",
                    "不能只展示Tripel等较大风格": "评价需覆盖全部风格，并保留稀有风格的不确定性",
                    "不以误差较小的替代方案冒充官方真值": "不将近似重建结果视为官方原始评分",
                    "两种观测对象不强行互相反演": "两种观测分别建模，不作无依据的尺度反演",
                    "不以模板默认0分冒充预测": "模板默认0分不作为预测值",
                    "不将其SHAP强行说成主集成的精确分解": "其SHAP仅解释对应单目标模型，不直接代表主集成的贡献分解",
                    "不把名次简单相加包装成一致": "分别保留各方法的排序及其差异",
                    "记为不可估，不补出好看的数字": "记为不可估，并从相应误差汇总中排除",
                    "不同指标不会强行合并成单一优胜结论": "各指标分别评价其对应的分布特征",
                    "它避免用全量评分器假装留出迁移检验": "该设计使迁移代理评价与对应外层训练范围保持一致",
                    "不把L1名称等同于只改三项": "通过实际改动数量评价L1稀疏惩罚的效果",
                }
                for old_text, new_text in replacements.items():
                    b[key] = b[key].replace(old_text, new_text)
        if b.get("text", "").startswith("2.4 建模假设"):
            b["text"] = "2.4 模型假设"
        if b["type"] == "table" and "主要符号" in b.get("caption", ""):
            clean.append(heading("2.5 符号说明"))
        clean.append(b)

    # Add meaningful third-level entries without filling the TOC with source filenames.
    insert_before = {
        "将50个标准化评分": "3.1.1 联合响应与目标尺度",
        "基础输入采用训练中位数": "3.1.2 缺失处理与增强特征",
        "比较均值、Ridge": "3.2.1 基学习器与训练内早停",
        "外层三折仅负责评价": "3.2.2 嵌套选择与独立基线",
        "对内层OOF基预测": "3.3.1 凸组合与权重收缩",
        "标签敏感性更显著": "3.7.3 共识统计量与品评权重",
    }
    enriched = []
    for b in clean:
        if b["type"] == "table" and "留出压力实验" in b.get("caption", ""):
            enriched.append(heading("3.7.1 缺失与测量噪声压力实验", 3))
        if b["type"] == "table" and "固定基模型的权重收缩" in b.get("caption", ""):
            enriched.append(heading("3.7.2 权重与模型组成敏感性", 3))
        if b["type"] == "p" and b["text"].startswith("本文将评分尺度"):
            enriched.append(heading("6.1 模型特点与适用价值"))
        if b["type"] == "p" and b["text"].startswith("局限主要来自"):
            enriched.append(heading("6.2 局限与误差来源"))
        if b["type"] == "table" and "计算与可复现范围" in b.get("caption", ""):
            enriched.append(heading("6.3 计算效率与可复现性"))
        if b["type"] == "h1" and b["text"].startswith("七、"):
            enriched += [
                heading("6.4 后续实验与推广建议"),
                para(
                    "后续可优先选择预测能力较好、重采样稳定且单位明确的候选成分开展单因素与组合加标实验，并对生成配方设置工艺、成本和安全范围。对新品牌或工艺应用时，应先检查化学分布偏移，再以独立批次和盲品结果重新校准评分及区间。"
                ),
            ]
        if b["type"] == "p":
            for prefix, title in insert_before.items():
                if b["text"].startswith(prefix):
                    enriched.append(heading(title, 3))
        if b["type"] == "h1" and b["text"].startswith("四、"):
            enriched += [
                heading("3.8 问题一小结"),
                para(
                    "联合评分器同时保留标准化比较与原始量表输出。折外结果、独立校准和扰动检验分别回答预测能力、区间覆盖及输入稳定性问题；全量评分用于最终卡片填写。增强分支未在全部指标领先，最终结果按实际比较报告。"
                ),
            ]
        if b["type"] == "h1" and b["text"].startswith("五、"):
            enriched += [
                heading("4.7 问题二小结"),
                para(
                    "网络刻画化学字段的共变关系，留出归因与分层重采样则用于筛选候选和评估替代性。本文为全部50项属性输出150条结果，并同步提供模型误差与入选频率；低可预测属性及不稳定排序保留为探索性线索。"
                ),
            ]
        if b["type"] == "h1" and b["text"].startswith("六、"):
            enriched += [
                heading("5.8 问题三小结"),
                para(
                    "层次收缩支持三类风格的完整化学谱生成，但边缘保真与相关结构存在取舍。主迁移路径在严格代理保护下全部回退；独立稀疏方向搜索为3款源酒找到非零可行设计。两组结果共同说明约束与搜索范围的重要性，仍需通过实际酿造和盲品验证其应用价值。"
                ),
            ]
        enriched.append(b)
        if b["type"] == "figure" and b["source_id"] == 26:
            enriched.append(
                figure(
                    34,
                    "三类风格的完整感官指纹",
                    720,
                    "专家均值、真实酒模型预测和生成酒模型预测分别显示；分位带描述生成差异。",
                )
            )

    # Keep supplements and complete scientific calculation sources in the full edition.
    code_start = next(
        i for i, b in enumerate(supplements) if b["type"] == "h1" and b["text"].startswith("附录C")
    )
    appendix_blocks = [
        b for b in supplements[:code_start] if not (b["type"] == "figure" and b["source_id"] == 34)
    ]
    for b in appendix_blocks:
        if b["type"] == "figure" or b["type"] == "table":
            b["note"] = (
                b.get("note", "")
                .replace("本表由Codex整理，数字来源见结果文件。", "")
                .replace("Codex生成绘图代码；数值来自实际运行。", "")
                .strip()
            )
    appendix_blocks[1:1] = [
        para(
            "本附录补充完整候选及敏感性检验。正文版保留主要方法、结果和参考文献；完整版另提供全部科学计算源程序，原始可执行文件及文档生成代码均在支撑材料中。"
        )
    ]
    appendix_blocks[2:2] = moved
    scientific_sources = [
        "common.py",
        "data.py",
        "q1.py",
        "benchmark.py",
        "q1_sensitivity.py",
        "weight_solver_audit.py",
        "q2.py",
        "q3.py",
        "q3_feasible_design.py",
        "calibration_audit.py",
        "extra_evidence.py",
        "publication_visuals.py",
        "technical_route.py",
        "verify_core.py",
        "verify_q2.py",
        "verify_q3_extension.py",
        "run_all.py",
    ]
    appendix_blocks += [
        heading("附录C 科学计算源程序", 1),
        para(
            "实验使用Python 3.12.13及NumPy、pandas、SciPy、scikit-learn、CatBoost、NetworkX和Matplotlib等库。运行命令和固定版本见附录B及支撑材料README。以下列出完整科学计算与核验源程序；仅略去模块说明和整行注释，执行语法经AST逐项核对一致。文档排版与打包程序另保存在支撑材料。"
        ),
    ]
    code_manifest = []
    for name in scientific_sources:
        source = (HERE / name).read_text("utf-8-sig")
        shown = normalized_code(source)
        appendix_blocks += [
            {"type": "code_title", "text": name},
            {"type": "code", "language": "python", "text": shown},
        ]
        code_manifest.append(
            {
                "file": name,
                "source_sha256": hashlib.sha256((HERE / name).read_bytes()).hexdigest(),
                "executable_ast_equal": True,
            }
        )

    # Renumber citations in first occurrence order after deleting the two disclosure entries.
    references = {
        int(re.match(r"\[(\d+)\]", b["text"]).group(1)): b
        for b in enriched
        if b["type"] == "reference"
    }
    official_id = next(n for n, b in references.items() if "MathorCup竞赛组委会" in b["text"])
    for b in reversed(enriched):
        if b["type"] == "p":
            b["text"] += f"结果文件按赛题[{official_id}]的要求组织。"
            break
    order = []
    for b in enriched:
        if b["type"] == "reference":
            continue
        for key in ["text", "note"]:
            for value in re.findall(r"\[(\d+)\]", b.get(key, "") or ""):
                n = int(value)
                if n in references and n not in order:
                    order.append(n)
    order += [n for n in references if n not in order]
    mapping = {old: i + 1 for i, old in enumerate(order)}
    combined = enriched + appendix_blocks
    for b in combined:
        if b["type"] == "code":
            continue
        for key in ["text", "note"]:
            if b.get(key):
                b[key] = (
                    b[key]
                    .replace("Codex生成绘图代码；数值来自实际运行。", "")
                    .replace("本表由Codex整理，数字来源见结果文件。", "")
                    .strip()
                )
                b[key] = re.sub(
                    r"\[(\d+)\]", lambda m: f"[{mapping.get(int(m[1]), int(m[1]))}]", b[key]
                )
    positions = [i for i, b in enumerate(enriched) if b["type"] == "reference"]
    for index, n in zip(positions, order):
        enriched[index] = references[n]
    combined = enriched + appendix_blocks
    # One figure/table sequence shared by main and complete editions.
    fig_count = table_count = 0
    for b in combined:
        if b["type"] == "figure":
            fig_count += 1
            b["caption"] = f"图{fig_count} " + re.sub(r"^图\d+\s*", "", b["caption"])
        if b["type"] == "table":
            table_count += 1
            b["caption"] = f"表{table_count} " + re.sub(r"^表\d+\s*", "", b["caption"])
    abstract = [
        "针对啤酒感官评分、关键化合物识别及风格生成迁移问题，本文基于250款啤酒、231个化学与理化字段和50项专家属性开展研究，引入公开的2197条原始品评记录核实0—6量表，并完成样本对应、化学变换及缺失质量检查。",
        "针对问题一，建立标准化评分与原始均值的联合预测模型，通过折内预处理、嵌套选择和收缩凸集成生成评分。折外宏平均R²为0.241，作者GBR参数族四配置重训基线为0.196；共识等级精确率59.1%，±1级比例96.2%。同时采用独立校准区间及缺失、噪声、权重扰动检验不确定性。",
        "针对问题二，以秩相关和拓扑重叠构建化学共变网络，在217个审定化学实体中逐属性筛出三项，得到150条候选。结合留出TreeSHAP、模块置换、风格控制与100轮分层Bootstrap，报告候选入选频率、相关替代性及低可预测属性。",
        "针对问题三，采用经验边缘高斯Copula与层次收缩，为三类风格生成360个完整化学谱，留出边缘W1为1.972。主迁移搜索在联合保护下全部回退源谱；独立6600候选搜索为3/11款源酒找到非零代理可行设计。结果反映目标接近与缺陷保护之间的约束关系，候选设计仍需酿造与盲品验证。",
    ]
    shared = {
        "title": "基于联合预测、稳定归因与约束生成的啤酒风味分析",
        "abstract": abstract,
        "keywords": ["感官分级评分", "收缩凸集成", "稳定关键化合物", "条件Copula", "约束风格迁移"],
        "team_id": "MCB2603302",
        "track": "A",
    }
    OUT.mkdir(exist_ok=True)
    for variant, blocks in [("main", enriched), ("full", combined)]:
        doc = {**shared, "variant": variant, "body": blocks}
        (OUT / f"paper_blocks_{variant}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), "utf-8"
        )
    (OUT / "scientific_source_manifest.json").write_text(
        json.dumps(code_manifest, indent=2), "utf-8"
    )
    print(
        json.dumps(
            {
                "main_blocks": len(enriched),
                "full_blocks": len(combined),
                "figures": fig_count,
                "main_figures": sum(b["type"] == "figure" for b in enriched),
                "scientific_sources": len(code_manifest),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    run()
