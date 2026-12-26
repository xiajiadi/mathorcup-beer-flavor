"""Assemble the revised scientific manuscript from verified, saved evidence."""

from pathlib import Path
import ast
import copy
import hashlib
import json
import re

import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
BASE = HERE / "optimization_v3"
OUT = BASE / "paper"
Q2 = BASE / "q2"
Q3 = BASE / "q3"
VIS = BASE / "visuals"


def read_json(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def h(text, level=2):
    return {"type": f"h{level}", "text": text}


def p(text):
    return {"type": "p", "text": text}


def eq(latex):
    return {"type": "equation", "latex": latex, "text": latex}


def table(caption, headers, rows, widths=None):
    return {"type": "table", "caption": caption, "headers": headers,
            "rows": [[str(v) for v in row] for row in rows], "widths": widths or [1] * len(headers), "note": ""}


def fig(file, caption, height=400, key=None):
    file = Path(file)
    with Image.open(file) as im:
        ratio = im.width / im.height
    return {"type": "figure", "file": file.relative_to(HERE).as_posix(),
            "ratio": ratio, "height": height, "caption": caption,
            "source_key": key or file.stem, "note": ""}


def newfig(stem, caption, height=405):
    return fig(VIS / "figures" / f"{stem}.png", caption, height)


def fmt(v, places=3):
    return f"{float(v):.{places}f}" if np.isfinite(float(v)) else "不可估"


def section(body, start, end):
    i = next(i for i, b in enumerate(body) if b.get("text", "").startswith(start))
    j = next(k for k in range(i + 1, len(body)) if body[k].get("text", "").startswith(end))
    return copy.deepcopy(body[i:j])


def q2_body(summary):
    top = pd.read_csv(Q2 / "q2_top3_consensus.csv")
    stab = pd.read_csv(Q2 / "q2_stability_by_target.csv")
    perf = pd.read_csv(Q2 / "q2_oob_target_performance.csv")
    grades = top.evidence_grade.value_counts().to_dict()
    all_grade = "、".join(f"{k}级{grades.get(k, 0)}条" for k in "ABCD")
    network = next((HERE / "figures").glob("fig14_*.png"))
    body = [
        h("四、问题二：同模型证据融合与稳定化合物识别", 1),
        h("4.1 化学网络与变量资格"),
        p("在231项完整字段上重算Spearman相关矩阵，核验其与附件2一致。采用带符号软阈值及拓扑重叠TOM描述共变结构[6]，社区刻画化学变量的替代关系。网络描述覆盖全部字段，候选选择则严格限制为字典审定的217个具体化学实体，排除颜色、pH、内标及汇总派生量。来源标签来自附件字典，不以模块的多数来源推断每个分子的真实来源。"),
        eq(r"a_{jk}=((1+\rho_{jk})/2)^6,\qquad TOM_{jk}=\frac{\sum_u a_{ju}a_{uk}+a_{jk}}{\min(k_j,k_k)+1-a_{jk}}"),
        fig(network, "化学共变网络及来源分布", 445),
        p("完整网络是给定数据的描述性结构；原三折训练内网络保存用于检查模块的跨折保留程度。重采样证据表将候选映射到固定完整网络模块，衡量的是给定分区下的替代性，不能等同于每次重新发现网络后的结构置信度。模块稳定与单个实体稳定分别报告。"),
        h("4.2 同一拟合模型的三类证据"),
        h("4.2.1 分风格Bootstrap与袋外解释", 3),
        p("按原有风格样本量进行200次有放回重采样，每个复本、每个感官属性独立拟合40棵极端随机树，叶节点最少2样本、最大特征比例0.8。缺失值仅以该复本训练样本估计的中位数填补；风格哑变量参与控制，但不进入217实体候选。每款袋外啤酒未出现在对应训练抽样中。"),
        p("对同一棵树集合同时读取不纯度减少量MDI、袋外平均绝对TreeSHAP[7]和袋外置换误差增量。置换仅在袋外同风格样本内进行，重复3次，使风格构成及风格指示变量保持不变。风格内只有1个袋外样本时该层无法形成有效置换，结果保留此信息限制。"),
        eq(r"I^{perm}_{jt}=\frac{1}{3}\sum_{r=1}^{3}\{MSE_t(X^{perm(j,r)})-MSE_t(X)\}"),
        p("高度相关变量可互相替代，单列置换增量较低不能证明该分子与感官无关[11]。因此同时保留整模块置换、风格调整关联与折外单目标模型的原始诊断，作为不同层次的交叉证据，而不把不同模型的归因当成同一预测器的精确贡献。"),
        h("4.2.2 统一排序与最终Top-3", 3),
        p("三类重要性先在217个合法候选内分别排序，再对名次取等权平均。每个复本按融合分数选前三项，最终按200个复本的平均融合名次选出每属性三项。确定性并列规则使用字典顺序。原纯MDI选择器在完全相同的拟合模型、抽样和候选集合上独立给出Top-3，作为公平基线。"),
        eq(r"S_{bjt}=\frac{R^{MDI}_{bjt}+R^{SHAP}_{bjt}+R^{perm}_{bjt}}{3},\qquad \bar S_{jt}=\frac{1}{200}\sum_b S_{bjt}"),
        newfig("v3_q2_evidence", "同模型归因、预测可信度与候选证据等级"),
        h("4.3 稳定性与证据等级"),
        h("4.3.1 实体、模块与抽样误差", 3),
        eq(r"\hat\pi_{jt}=\frac{1}{200}\sum_b 1\{j\in Top3_{bt}\},\qquad J_t=\frac{2}{200\times199}\sum_{b<c}\frac{|A_{bt}\cap A_{ct}|}{|A_{bt}\cup A_{ct}|}"),
        p("报告实体入选频率及其Wilson区间；该区间仅反映给定数据及选择协议下有限200次抽样的Monte Carlo误差，不代表新批次总体置信区间。模块频率按同复本Top-3映射后的模块集合去重计算。两两Jaccard包含共享复本，不能将19900对视为19900个独立样本。这里采用Bootstrap稳定性描述，不套用经典稳定选择的错误发现率保证[8]。"),
        h("4.3.2 可预测性门控及解释边界", 3),
        p("候选证据等级结合融合入选频率、至少两类解释器的支持及目标可预测性。置换名次较高但误差增量不为正时，不计为该解释器的正支持。风格已能解释的响应成分和化学变量的增量作用分别核查；对预测不可信或缺少风格内增量证据的属性降低解释等级。A、B级表示在本数据与模型内较稳定的关联候选，C级为探索性候选，D级仅供统计定位，均不等同于加标实验所证明的因果驱动。"),
        h("4.4 同协议稳定性结果"),
        table("200次同模型重采样选择器比较", ["指标", "纯MDI", "三证据融合"], [
            ["平均两两Top-3 Jaccard", fmt(summary["mean_mdi_pairwise_jaccard"]), fmt(summary["mean_consensus_pairwise_jaccard"])],
            ["复本数", 200, 200], ["每属性候选实体数", 217, 217],
        ], [2, 1, 1]),
        p(f"融合相对纯MDI的逐目标平均差为{fmt(summary['mean_paired_target_gain'])}。50项感官属性相关，逐目标差值及感官家族汇总用于说明差异范围，不能据其数量直接构造50次独立实验的推断。最终150条候选中，{all_grade}；全表同时提供每个候选的三类证据、频率、区间、模块及目标性能。"),
        newfig("v3_q2_stability", "纯MDI与融合选择器的实体及模块稳定性"),
        h("4.5 化学合理性、敏感性与效率"),
        p("乙醇、4-乙烯基愈创木酚等具有明确感官语义的候选用于核对名称、测量尺度与方向；其余候选结合来源及阈值判断化学可解释性。高相关模块中的替代变量保留共同候选身份，不能仅因单分子名次靠前就排除其他成员。原研究通过添加化合物组合进行实际验证[1]，本研究的预测归因仍需相同层次的干预验证。"),
        p("以50、100、150、200个复本的前缀检查频率与排序收敛，比较纯MDI与融合选择器的差异；保留原三折模块保留、网络参数及风格控制诊断。追加复本主要降低抽样计算误差，不保证稳定性指标必然提高。运行时间、工作进程、模型种子和每轮抽样索引均保存，既有100轮证据与新缓存逐项核对。"),
        h("4.6 问题二小结"),
        p("本问形成217实体、50感官属性和150条最终候选的完整证据体系，将模型归因、抽样稳定性、相关替代和可预测性分开。统一选择协议消除了使用一种模型的Top-3却搭配另一选择器频率的解释错位；最终结论以实测稳定性和证据等级为准。"),
    ]
    return body, top


def q3_body(old):
    result = pd.read_csv(Q3 / "q3v3_summary.csv")
    ends = pd.read_csv(Q3 / "q3v3_endpoints.csv")
    body = [h("五、问题三：风格条件生成与严格受约束设计", 1)]
    gen = section(old, "5.1 经验", "5.3 最优")
    body += gen
    body += [h("5.3 生成保真与多样性的外层验证")]
    gen_result = section(old, "5.5 风格", "5.6 迁移")
    for b in gen_result:
        if b["type"] == "h2":
            continue
        # One representative landscape plus complete sensory fingerprint remain
        # in the main text; detailed error plots are preserved in the appendix.
        if b["type"] == "figure" and b.get("source_id") in {23, 24}:
            continue
        body.append(b)
    body += [
        h("5.4 迁移目标、保护规则与搜索预算"),
        h("5.4.1 目标分布和最优传输锚点", 3),
        p("源风格为Pils/Lager，目标风格为Tripel。对应训练折估计经验边缘、目标均值与收缩协方差，以高斯Monge映射得到每款源酒自身的目标锚点[9]。源酒的同一观测化学谱和缺失填补基准在全部对照方法之间保持一致。全数据设计使用最终评分器，折外设计仅使用相应q1_outer模型。"),
        eq(r"z_{OT}=\mu_T+A(z-\mu_S),\qquad d_T(z)=\{(z-\mu_T)^T\Sigma_T^{-1}(z-\mu_T)\}^{1/2}"),
        h("5.4.2 逐项保护与非零设计定义", 3),
        p("DMS、二乙酰、4VG及反式-2-壬烯醛四个化学字段均不得高于源值；内标固定。对DMS、二乙酰、4VG、t2n及stale_hops五个感官风险代理，预测原始均值与上界均不得增加。派生量采用训练内重建加源残差锚定，使零位移准确还原源谱；重建后重新检查化学约束。源缺陷浓度缺失时只可相对训练折中位填充值保护，表中逐项标识。"),
        eq(r"\hat y_j(x')\le\hat y_j(x),\quad U_j(x')\le U_j(x),\qquad j\in D"),
        eq(r"m(x',x)=\frac{1}{p}\sum_{j=1}^p\frac{|x'_j-x_j|}{s_j}\ge0.01,\qquad d_T(x')<d_T(x)"),
        p("尺度s取训练集max(IQR，0.1倍标准差)，退化字段另作数值保护。严格主分析取零容忍，1e-8仅用于浮点比较；目标距离也须下降超过1e-8。原样保留是安全回退，绝不计为非零迁移成功。每方法每源酒评价600个候选，源基准推断及最终重放另列，不把600写成底层函数调用次数。"),
        h("5.5 等预算的方向空间与补偿搜索"),
        h("5.5.1 三方向稀疏对照", 3),
        p("对照保留源酒各自的完整OT锚点、稀疏OT及均值平移三个方向，按原有确定种子生成非负凸组合、正步长及随机坐标遮罩。首三个候选为三个完整方向，每四个候选保留单方向抽样。所有投影、缺陷保护和最终评价与新方法完全一致。该对照扩展为每源600候选，区别于原先41点直线路径搜索。"),
        h("5.5.2 有符号模块与局部可行性修复", 3),
        p("在训练化学谱上构建相关社区，按标准化目标风格差异选择最多12个非退化模块。模块方向由训练Tripel与Pils/Lager的中位差构成，各坐标截于±1.5倍训练尺度；正负系数允许目标方向移动与反向补偿同时发生。"),
        eq(r"x'=x+\sum_{k=1}^{K}a_kd_k,\qquad -1\le a_k\le1,\quad K\le12"),
        p("完整保留512个扰动Sobol点[12]，后88个评价用于正负轴点、可行性排序与局部修复。排序先比较是否严格可行，再依次比较感官违例数、化学违例数、最大及累计正违例和目标距离。局部响应近似仅用于提议候选，发布结果必须通过真实冻结评分器复核，绝不以近似风险替代硬约束。"),
        h("5.6 折外验证与辅助风格检验"),
        p("原三折中，每款源酒只在其测试折被设计一次。插补、社区、方向、派生重建及分布参数全部来自对应训练折；全量监督Q2候选不用于折外模块选择。另一条标准化—PCA—正则Logistic风格判别器及10维训练PCA中的Ledoit–Wolf高斯W2只作辅助评价，均不进入搜索目标[13]。判别概率是模型判据，并非感官实测的目标风格概率。"),
        table("同600候选预算的完整迁移比较", ["范围", "方法", "严格非零/源酒", "平均距离改善"], [
            ["折外" if str(r.scope) == "outer_oof" else "全数据设计", "三方向稀疏" if "legacy" in str(r.method) else "有符号模块",
             f"{int(r.n_strict_nonzero)}/{int(r.n_source_beers)}", fmt(r.mean_distance_gain)]
            for r in result.itertuples()
        ], [1, 1.5, 1.4, 1.5]),
        newfig("v3_q3_comparison", "等预算迁移的严格可行率与独立风格评价"),
        p("成功率以源酒为单位给出Wilson区间；11款源酒的小样本使区间较宽。全部候选、失败原因、逐项约束和最终谱保留，600次搜索不扩充成功率的样本量。不同折的PCA坐标与W2只在各自训练坐标系内比较，不直接拼成同一个总体几何距离。"),
        newfig("v3_q3_search", "目标改善与感官风险的候选几何及预算前缀"),
        h("5.7 事后探索、敏感性与失败信息"),
        p("有符号系数提供了反向补偿能力，但模块内共享方向也限制自由度。为检验这一点，另将每款源酒自身的训练折Monge位移按社区拆分，单列为事后探索；每源仍为600候选。其结果不覆盖预定比较，也不将搜索失败解释为不存在可行配方。随后通过局部坐标风险响应和可行锥近似检查更细粒度的补偿方向，所有新增设计仍用原始严格约束重放。"),
    ]
    post = Q3 / "source_module_lp_exploratory/q3v3_summary.csv"
    if post.exists():
        postdf = pd.read_csv(post)
        rows = [[r.method, int(r.n_strict_nonzero), int(r.n_source_beers), fmt(r.mean_distance_gain)] for r in postdf.itertuples()]
        body += [table("源酒专属模块方向的事后探索", ["方法", "严格非零", "源酒数", "平均距离改善"], rows, [2.4, 1, 1, 1.4])]
    coordinate = Q3 / "coordinate_cone_exploratory"
    cs = pd.read_csv(coordinate / "q3v3_summary.csv").iloc[0]
    ce = pd.read_csv(coordinate / "q3v3_endpoints.csv")
    strict = ce[ce.strict_nonzero.astype(str).str.lower().eq("true")]
    improved_style = int((strict.discriminator_p_after > strict.discriminator_p_source).sum())
    body += [
        h("5.7.1 坐标可行锥及真实回溯", 3),
        p("进一步按源酒自身OT锚点的训练尺度位移选择64个可调坐标，执行128个±0.03训练尺度的真实中央探针，估计十个风险响应及目标距离的局部梯度。在线性风险约束下求解方向，再用冻结评分器进行回溯与信赖域邻域检验，剩余472个候选均真实计算，总预算保持600。近似梯度不作为发布可行性的依据；所有端点均由原始非线性评分器重放。该方案是在观察模块方法表现后开发，属于事后探索。"),
        eq(r"\min_v (g_d+\delta)^T v,\qquad G_{risk}v\le0,\quad -r\le v_j\le r"),
        p(f"坐标可行锥在原三折得到{int(cs.n_strict_nonzero)}/{int(cs.n_source_beers)}个严格非零端点，同预算三方向对照为3/11。源酒级Wilson区间分别为[0.213，0.720]与[0.097，0.566]；小样本和事后开发使其不能作为显著或确认性优势。成功酒号为230、209、218、185及28；28号二乙酰源值缺失，仅相对对应训练折中位填充值保护。230、209及28来自LP解回溯，218及185来自信赖域邻域，不能将全部效果归因于LP。"),
        p(f"独立风格判别在{len(strict)}个端点中仅{improved_style}个给出目标概率增加，其余端点的方向与Mahalanobis改善不一致。因此严格代理可行并不充分证明风格语义迁移成功，应将距离改善、风险保护与外部风格一致性作为不同结论报告。"),
    ]
    if (VIS / "figures/v3_q3_posthoc.png").exists():
        body += [newfig("v3_q3_posthoc", "事后坐标搜索的折内真实轨迹与风险诊断", 445)]
    full_c = pd.read_csv(coordinate / "full_design/q3v3_summary.csv").iloc[0]
    seed_c = pd.read_csv(coordinate / "seed_20261029/q3v3_summary.csv").iloc[0]
    body += [
        h("5.7.2 冻结算法的种子与全数据复核", 3),
        p(f"冻结坐标算法后，第二随机种子的三折结果为{int(seed_c.n_strict_nonzero)}/11，两个种子有4款成功源酒相同，原种子的28号由第二种子的81号替代，表明逐酒选择仍存在随机性。全数据最终设计得到{int(full_c.n_strict_nonzero)}/11个非零端点，对照为4/11；119号二乙酰缺失，仅相对全数据填充值保护。全数据结果用于给定源谱设计，不代表折外泛化。每源坐标法实测14次predict调用、604条推断行，其中600条为候选，其余为源基准与端点重放。"),
    ]
    body += [
        p("在固定原方案下另用第二随机种子检验候选搜索稳定性，保存逐源配对结果。以50、100、200、400、600候选前缀检查搜索效率；仅对感官代理另列0.01、0.025和0.05容忍带敏感性，四项化学限制始终不变。容忍带结果不计入严格成功率。生成阶段的收缩参数、派生重建及原随机种子诊断仍独立保留。"),
        h("5.8 问题三小结"),
        p("三类风格生成完成360个完整化学谱及相应感官指纹；迁移部分提供可逐项检查的目标改善、保护规则、候选预算与安全回退。等预算和折外评价使失败与成功都可比较，事后方向探索说明自由度与风险边界的作用。所有可行结论均限于冻结评分器代理及观测尺度，工艺可执行性、批次迁移和真实缺陷变化仍需酿造与盲品检验。"),
    ]
    return body, ends


def normalize_sources():
    names = ["common.py", "data.py", "q1.py", "benchmark.py", "q1_sensitivity.py",
             "weight_solver_audit.py", "q2.py", "q3.py", "q3_feasible_design.py",
             "calibration_audit.py", "extra_evidence.py", "publication_visuals.py",
             "q2_optimize_v3.py", "verify_q2_v3.py", "q3_optimize_v3.py",
             "verify_q3_v3.py", "optimization_visuals_v3.py", "run_all.py"]
    names += [p.name for p in HERE.glob("*coordinate*cone*.py")]
    blocks = []
    manifest = []
    for name in dict.fromkeys(names):
        source = HERE / name
        if not source.exists():
            raise FileNotFoundError(source)
        text = source.read_text("utf-8-sig")
        tree = ast.parse(text)
        lines = text.splitlines()
        excluded = set()
        if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
            excluded.update(range(tree.body[0].lineno, tree.body[0].end_lineno + 1))
            tree.body.pop(0)
        printed = "\n".join(line for i, line in enumerate(lines, 1) if i not in excluded and not line.lstrip().startswith("#"))
        assert ast.dump(ast.parse(printed), include_attributes=False) == ast.dump(tree, include_attributes=False)
        blocks += [{"type": "code_title", "text": name}, {"type": "code", "text": printed}]
        manifest.append({"file": name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "executable_ast_equal": True})
    return blocks, manifest


def number_and_reference(blocks, references):
    counts = {"figure": 0, "table": 0, "equation": 0}
    cited = []
    for b in blocks:
        kind = b["type"]
        if kind in counts:
            counts[kind] += 1
            if kind == "equation":
                b["number"] = counts[kind]
            else:
                stem = re.sub(r"^[图表]\s*\d+\s*", "", b["caption"])
                b["caption"] = ("图" if kind == "figure" else "表") + str(counts[kind]) + " " + stem
        if kind != "code":
            for key in ["text", "note"]:
                if not isinstance(b.get(key), str):
                    continue
                for n in re.findall(r"\[(\d{1,2})\]", b[key]):
                    if int(n) in references and int(n) not in cited:
                        cited.append(int(n))
    mapping = {n: i + 1 for i, n in enumerate(cited)}
    for b in blocks:
        if b["type"] != "code":
            for key in ["text", "note"]:
                if isinstance(b.get(key), str):
                    b[key] = re.sub(r"\[(\d{1,2})\]", lambda m: f"[{mapping[int(m[1])]}]" if int(m[1]) in mapping else m[0], b[key])
    blocks += [h("参考文献", 1)] + [{"type": "reference", "text": f"[{mapping[n]}] " + references[n]} for n in cited]
    return counts


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    q2s = read_json(Q2 / "summary.json")
    assert q2s["status"] == "complete" and q2s["n_replicates"] == 200
    assert read_json(Q3 / "verification.json")["status"] == "passed"
    original = read_json(HERE / "paper_v2/paper_blocks_main.json")
    old = original["body"]
    prefix = section(old, "一、", "四、")
    appendix_moved = []
    main = []
    for b in prefix:
        if b["type"] == "figure" and b.get("source_id") in {8, 12, 36}:
            if b.get("source_id") != 36:
                appendix_moved.append(b)
            elif (VIS / "figures/v3_technical_route.png").exists():
                main.append(newfig("v3_technical_route", "全文技术路线图", 815))
            continue
        main.append(b)
    q2blocks, top = q2_body(q2s)
    q3blocks, ends = q3_body(old)
    main += q2blocks + q3blocks
    main += [
        h("六、模型评价与应用边界", 1), h("6.1 结果层次与可复现性"),
        p("本文在样本对齐、评分量表、预测器、归因选择和设计约束之间建立统一接口。Q1用原始三折留出及独立校准检查泛化；Q2用同模型、同抽样的双选择器比较描述关联证据；Q3以每源酒预算和逐项约束连接生成与设计。不同层次的成绩分别保存，不将训练内拟合、重采样内部估计与事后探索合并成一个泛化指标。"),
        h("6.2 局限与后续实验"),
        p("250款啤酒覆盖风格广而每风格样本少，化学特征相关且部分为未校准峰面积。感官评分含品评员差异，训练数据中的观测关联不能自动转化为因果操作。区间在原数据分布上的边际覆盖不保证优化后新配方仍有相同覆盖。源化学缺失、近似派生关系、有限搜索预算和代理模型误差均会影响可行设计。后续应优先对证据一致且单位明确的成分进行单因素及组合加标，设置可执行的原料、工艺、成本约束，再用独立批次盲品验证。"),
        h("6.3 计算效率与交付范围"),
        p(f"Q2新增200×50个40树模型及同拟合解释，运行约{fmt(q2s['runtime_seconds']/60,1)}分钟；并行运行时间受共享硬件负载影响。Q3对照逐源逐方法600候选，候选、端点、违例原因、训练索引和种子均可重算。完整支撑材料保存科学代码、冻结模型、结果CSV/XLSX、图形源数据及PNG/PDF/SVG；原始竞赛附件不重复打包。"),
        h("七、结论", 1),
        p("问题一完成250款×50项感官评分及0—6共识等级，折外宏R²为0.241，相同外折的作者GBR参数族缩减搜索基线为0.196；连续误差、等级、校准和输入扰动结果分别呈现。问题二形成统一解释协议下的150条实体候选，并以稳定性、模型支持和目标可预测性区分证据强弱。问题三提供三风格360个化学谱及严格受约束迁移对照；全部结论以逐源酒、逐项保护和实际计算结果为依据，材料按赛题及格式规范[10]组织。"),
    ]
    references = {int(re.match(r"\[(\d+)\]", b["text"])[1]): re.sub(r"^\[\d+\]\s*", "", b["text"]) for b in old if b["type"] == "reference"}
    references[11] = "Strobl C, Boulesteix A L, Kneib T, Augustin T, Zeileis A. Conditional variable importance for random forests[J]. BMC Bioinformatics, 2008, 9:307. DOI:10.1186/1471-2105-9-307."
    references[12] = "SciPy developers. scipy.stats.qmc.Sobol[EB/OL]. https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.Sobol.html，访问2026-10-28."
    references[13] = "Ledoit O, Wolf M. A well-conditioned estimator for large-dimensional covariance matrices[J]. Journal of Multivariate Analysis, 2004, 88(2):365–411. DOI:10.1016/S0047-259X(03)00096-4."
    main_counts = number_and_reference(main, references)
    abstract = copy.deepcopy(original["abstract"])
    abstract[2] = f"针对问题二，审定217个具体化学实体，以200次分风格Bootstrap统一极端随机树的MDI、袋外TreeSHAP和风格内置换证据，逐属性形成Top-3。纯MDI与融合选择器平均Jaccard分别为{fmt(q2s['mean_mdi_pairwise_jaccard'])}和{fmt(q2s['mean_consensus_pairwise_jaccard'])}，同时按可预测性与正支持分层解释150条候选。"
    abstract[3] = "针对问题三，以经验边缘Copula及层次收缩生成三风格360个完整化学谱，进行外层分布与多样性检验；以原三折、同600候选预算比较稀疏三方向与有符号模块补偿，逐项核验四化学字段及五风险均值和上界，并将后验探索与正式对照分列。可行设计限于模型代理，需要进一步酿造与盲品验证。"
    doc = {**original, "title": "基于联合评分、稳定证据融合与受约束搜索的啤酒风味分析", "abstract": abstract, "body": main, "variant": "main"}
    # All final result tables are separate from the page-limited main text.
    supplement = [h("附录A 完整结果与复现说明", 1), p("Q1完整评分与验证、Q2全部候选证据、Q3化学谱与感官画像分别见同名计算结果文档。CSV保留真实数值精度，表格显示精度不改变计算。"), h("A.1 全部感官属性的Top-3证据")]
    cols = ["target", "consensus_rank", "display_name", "evidence_grade", "consensus_top3_frequency", "mdi_top3_frequency", "module"]
    supplement += [table("50项属性的完整Top-3", ["属性", "序", "候选实体", "级别", "融合频率", "MDI频率", "模块"], [[fmt(x,3) if isinstance(x,(float,np.floating)) else x for x in row] for row in top[cols].itertuples(index=False,name=None)], [1.6,.35,2.4,.4,.8,.8,.6]), h("A.2 每源酒的完整迁移结果")]
    keep = ["scope", "method", "beer", "strict_nonzero", "distance_gain", "n_changed_features"]
    supplement += [table("源酒级设计与折外记录", ["范围", "方法", "酒号", "严格非零", "距离改善", "变化字段数"], [[fmt(x) if isinstance(x,(float,np.floating)) else x for x in row] for row in ends[keep].itertuples(index=False,name=None)], [1.4,1.9,.6,.9,.9,.9]), h("附录B 补充图表与误差诊断",1)]
    used = {b.get("file") for b in main if b["type"] == "figure"}
    full_old = read_json(HERE / "paper_v2/paper_blocks_full.json")
    oldfigs = {b.get("file"): b for b in full_old["body"] if b["type"] == "figure"}
    for path,b in oldfigs.items():
        if path not in used and b.get("source_id") != 36:
            b = copy.deepcopy(b)
            if b.get("source_id") in range(16,23):
                b["caption"] = "既有跨模型解释协议的补充诊断：" + re.sub(r"^图\d+\s*", "", b["caption"])
            supplement.append(b)
    for file in sorted((VIS / "figures").glob("v3_*.png")):
        if file.relative_to(HERE).as_posix() not in used:
            supplement.append(fig(file, file.stem.replace("v3_", ""), 650))
    source_blocks, manifest = normalize_sources()
    supplement += [h("附录C 软件环境与完整科学计算程序",1), p("科学计算使用Python3.12、NumPy、Pandas、SciPy、scikit-learn、CatBoost、SHAP与Matplotlib。入口命令和依赖版本见支撑材料运行说明。下列程序保留实际执行逻辑，纸面省略模块说明及整行注释；经抽象语法树核对与可执行文件一致。"), *source_blocks]
    # Continue numbering without touching references in the identical main prefix.
    for kind in ["figure", "table", "equation"]:
        counter = main_counts[kind]
        for b in supplement:
            if b["type"] == kind:
                counter += 1
                if kind == "equation": b["number"] = counter
                else: b["caption"] = ("图" if kind=="figure" else "表") + str(counter) + " " + re.sub(r"^[图表]\d+\s*", "", b["caption"])
    full = {**doc, "variant": "full", "body": main + supplement}
    for label, payload in [("main",doc),("full",full)]:
        (OUT / f"paper_blocks_{label}.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT / "scientific_source_manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT / "composition.json").write_text(json.dumps({"main":main_counts,"source_files":len(manifest),"shared_prefix_equal":full['body'][:len(main)]==main},ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps({"main":main_counts,"sources":len(manifest)},ensure_ascii=False))


if __name__ == "__main__":
    run()
