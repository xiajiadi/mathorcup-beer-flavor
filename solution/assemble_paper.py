# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Assemble the paper only from completed, inspectable experiment artifacts.

The Word/PDF renderer consumes paper_blocks.json; Markdown is an editable source.
No experiment number is hard-coded as a claimed result.
"""

from pathlib import Path
import json
import math
import re
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
TABLES = HERE / "tables"
ART = HERE / "artifacts"
FIG = HERE / "figures"
PAPER = HERE / "paper"
BLOCKS = []
EQ = 0
TC = 0
FC = 0


def p(text):
    BLOCKS.append({"type": "p", "text": text})


def note(text):
    BLOCKS.append({"type": "note", "text": text})


def h(text, level=1, new=False):
    BLOCKS.append({"type": f"h{level}", "text": text, "newPage": new})


def eq(text, latex=None):
    global EQ
    EQ += 1
    BLOCKS.append({"type": "equation", "text": text, "latex": latex or text, "number": EQ})


def table(caption, headers, rows, widths=None, notes=None):
    global TC
    annotation = (notes + " " if notes else "") + "本表由Codex整理，数字来源见结果文件。"
    TC += 1
    BLOCKS.append(
        {
            "type": "table",
            "caption": f"表{TC} {caption}",
            "headers": headers,
            "rows": [[str(v) for v in r] for r in rows],
            "widths": widths,
            "note": annotation,
        }
    )


def fig(number, caption, notes="", height=420):
    global FC
    height = {14: 720, 15: 700, 26: 580, 29: 700, 33: 740, 34: 740, 35: 820}.get(number, height)
    FC += 1
    files = list(FIG.glob(f"fig{number:02d}_*.png"))
    if len(files) != 1:
        raise ValueError(f"Figure {number} requires one completed image, got {files}")
    width, high = Image.open(files[0]).size
    annotation = (notes + " " if notes else "") + "Codex生成绘图代码；数值来自实际运行。"
    BLOCKS.append(
        {
            "type": "figure",
            "source_id": number,
            "file": str(files[0].relative_to(HERE)),
            "ratio": width / high,
            "height": height,
            "caption": f"图{FC} {caption}",
            "note": annotation,
        }
    )


def fmt(x, n=3):
    return f"{float(x):.{n}f}"


def pct(x, n=1):
    return f"{float(x) * 100:.{n}f}%"


def read_csv(name):
    path = TABLES / name
    if not path.exists():
        raise FileNotFoundError(f"Completed experiment table required: {path}")
    return pd.read_csv(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def candidate_count():
    metadata = read_csv("feature_dictionary.csv")
    return int(metadata["top3_eligible"].astype(str).str.lower().eq("true").sum())


def foundation():
    h("1 问题分析与研究框架")
    p(
        "啤酒的香气、滋味和口感由多种化合物及其相互作用共同决定。同一代谢途径、原料来源或酿造工艺会使多种成分共同变化，感官阈值和品评员差异又使化学浓度与评分之间呈现非线性和噪声。本题要求在缺失条件下完成评分、辨识稳定的关键化合物，并按风格生成和迁移化学谱，三个任务需要共享数据语义与验证边界。"
    )
    p(
        "Schreurs等使用250款商业啤酒的化学和感官数据比较机器学习方法，并通过加标实验验证部分候选成分[1]。经逐值核对，本题附件与该研究公开补充数据同源。其专业品评组评分与消费者评分是不同目标，消费者评分成绩不能作为本题50维专业感官任务的基准。本研究借鉴其化学变换、分层验证及SHAP解释流程，进一步引入真实原始评分、嵌套选择、重采样归因和约束生成。"
    )
    p(
        "问题一将化学谱映射为标准化感官画像、原始0—6量表的群体评分均值和整数共识等级；问题二在完整化学网络上寻找每项感官属性的三个具体化合物，并量化替代性与稳定程度；问题三学习小样本风格条件分布，以目标联合结构引导迁移，在逐项缺陷约束下尽量减少改动。生成和迁移的感官画像统一调用问题一评分器。"
    )
    p(
        "依据赛题[10]并遵循组委会“以实际数据情况为准”的回复：主体为250款啤酒、231个化学/理化字段及50项专家感官属性，附件2实际为Spearman矩阵。所有预测成绩来自留出啤酒；全量拟合只用于给定数据的评分和新样本设计，二者分别导出。本稿的方法设计、代码、运行和分析文字由Codex参与生成与调试。AI规定[12]要求核心工作由队员独立完成，本稿不据技术核验宣称已满足该独立完成要求；实际采用及人工工作须由队员如实记录。"
    )
    h("2 数据核验、评分依据与符号")
    h("2.1 数据粒度、样本对齐与缺失", 2)
    p(
        "附件1、4和7均有250行，当前beer键唯一且顺序一致。beer_id在不同CSV中的字符串精度不一致，故不以其科学计数法文本连接。附件1含73个真正缺失值，分布在9个字段、63款啤酒中，数值缺失比例约0.126%；数据层保留NaN，插补仅在训练折拟合。22种细风格的样本数为3—31，因此主验证使用风格分层三折，使每个风格在每折均有留出样本，避免机械套用五折。"
    )
    table(
        "数据来源及分析用途",
        ["来源", "结构", "本研究用途"],
        [
            ["附件1", "250×(3标识+231数值)", "化学输入，缺失原样保留"],
            ["附件2", "231×231", "完整化学共变网络与重算核验"],
            ["附件3", "12张空卡+summary", "输出字段及0—6量表定义"],
            ["附件4", "250×(3标识+50评分)", "专业品评标准化监督目标"],
            ["附件5/6", "50×50、44×50", "感官关系与交叉相关的外部对照"],
            ["附件7", "250×(3标识+186描述符)", "评论来源背景，不冒充专家评分"],
            ["附件8", "阈值、字典、70项校准等", "名称、单位、来源和变换核验"],
            ["作者公开v4", "2197条品评、16位品评员", "原始量表均值、等级与不确定性依据"],
        ],
        [1.1, 1.4, 2.4],
    )
    fig(1, "数据结构、风格样本量与字段组成")
    p(
        "将附件2、5、6的数值与原始数据独立重算，Spearman相关可逐元素复现；附件6实际为44×50。相关矩阵与名称字典共同用于描述和交叉核验，不能把已汇总的感官关联表作为评分模型的输入特征。数据中缺失与低丰度的关联只提供机制线索，无法仅凭一次显著性检验证明MNAR或识别仪器检测限。"
    )
    h("2.2 化学尺度、未检出与变量角色", 2)
    p(
        "附件1存在已变换值与其他丰度尺度。以附件8校准浓度逐列核对，70个可比较字段中37列正浓度值满足十进对数关系，最大误差为2.93×10⁻⁹；1列与原值一致，32列未通过这些简单变换检验。其余字段不能仅凭正负号宣称单位已知。经核验的负对数值表示0<C<1，仍可作逆变换；X=0对应C=1，不等同于未检出。"
    )
    eq("xᵢⱼ = log₁₀(Cᵢⱼ),     Cᵢⱼ = 10ˣⁱʲ", r"x_{ij}=\log_{10}C_{ij},\qquad C_{ij}=10^{x_{ij}}")
    p(
        "25个字段的原始零浓度对应列最小正值一半的对数替代。该替代常数是数值比对推断，仪器正式LOD仍未知；不能把替代浓度当作真实浓度，亦不能把最小正观测值当作测定检测限。对有单位、阈值且变换已核验的字段，可构造描述性对数阈值比；未知单位字段不计算OAV。"
    )
    eq(
        "qᵢⱼ = log₁₀(Cᵢⱼ / Tⱼ) = xᵢⱼ − log₁₀(Tⱼ)",
        r"q_{ij}=\log_{10}(C_{ij}/T_j)=x_{ij}-\log_{10}T_j",
    )
    p(
        "附件4有213条beer_id以较低精度科学计数法书写，均落在附件1原条码对应的舍入区间；因此条码不作精确连接键，使用唯一beer编号、风格及数值指纹核对样本。完整精度审计随表提供。"
    )
    fig(2, "已核验十进对数变换与零值替代的数值依据")
    p(
        f"变量角色按化学身份审定，不能把A.U.、v/v或PSI单位自动当成非化合物：乙醇、二氧化碳和有明确名称的GC-MS化合物仍有具体化学身份，测量单位另行保留。第二问经审定的候选数为{candidate_count()}；pH、色度、苦度类指标、非单一实体的汇总量、5个派生量和1个实验内标按字典理由排除。来源字段origin保留附件8原分类。相对丰度或压力代理不等于已校准浓度，不能直接套用OAV。派生量另作统计关系验证，内标不作为可自由调整的配方成分。"
    )
    h("2.3 原始评分的公开更新与匿名映射", 2)
    p(
        "作者于2026年10月24日公开v4匿名原始评分[2]，本研究下载文件并核对其MD5与页面一致。该表包含2197条记录、250款啤酒、16位品评员和50项0—6整数评分；单款记录数3—31、中位数8，12款酒跨日期品评。109850个评分单元中64425个为零，占58.648%。重复测量为评分精度提供信息，但不增加独立啤酒样本量。"
    )
    fig(4, "原始0—6评分分布及品评员分歧")
    p(
        "原始beer_name是匿名编码，不能直接连接附件beer。根据文献的逐品评员中心化/缩放方式，用样本标准差计算z分数，再按啤酒平均；38项属性可在10⁻⁷容差内复现附件4。使用这38维数值指纹，250个匿名名称各有且只有一个匹配，正确匹配最大误差2.83×10⁻⁸，错误候选最小最大绝对差0.5003。逐行映射留存在支撑表中。"
    )
    eq("zₜᵢⱼ = (rₜᵢⱼ − μₜⱼ) / sₜⱼ", r"z_{tij}=(r_{tij}-\mu_{tj})/s_{tj}")
    p(
        "另12项仍不能完整复现，均涉及至少一个零方差品评员—属性组合。把未定义z分数置零后，最大差仍约0.162；因此保留“处理规则无法确认”，不以误差较小的替代方案冒充官方真值。标准化任务始终直接使用附件4全部50维，原始量表任务则直接聚合作者实测评分，两种观测对象不强行互相反演。"
    )
    eq(
        "r̄ᵢⱼ = (1/nᵢ) Σₜ rₜᵢⱼ,     gᵢⱼ = ⌊r̄ᵢⱼ + 1/2⌋",
        r"\bar r_{ij}=n_i^{-1}\sum_t r_{tij},\quad g_{ij}=\lfloor\bar r_{ij}+1/2\rfloor",
    )
    p(
        "g定义为群体均值的整数共识等级，恰为半分时向上取整；它不是任一具体品评员的原始整数，也不等同于众数等级。附件3的summary把barnyard误链接到Stale hops所在AG76，而实际Barnyard在AG90；导出副本修正12处链接并保留修复记录，官方原文件不变。卡上另有未连入summary的两项乙醛栏，虽有化学测量却无对应专家评分；输出明确标“无标签”并清空未使用的Comments等级栏，不以模板默认0分冒充预测。"
    )
    h("2.4 建模假设与符号", 2)
    p(
        "研究假设同一数据版本中的化学与感官观测来自同款啤酒，且当前观测足以描述该商业样本范围内的统计关系。训练/测试按啤酒划分，同一款的所有品评记录留在同侧；现有样本不是对所有品牌、地区与新工艺的随机代表。风格条件分布采用共享结构和风格特有偏移的近似，感官与生成的置信范围只在已观测范围内解释。"
    )
    table(
        "主要符号",
        ["符号", "含义"],
        [
            ["n=250，p=231，m=50", "啤酒数、化学字段数、感官目标数"],
            ["X，Yᶻ，Yʳ", "原始化学尺度、附件标准化评分、实测原始均值"],
            ["rₜᵢⱼ，gᵢⱼ", "品评员t的原始评分、啤酒群体共识等级"],
            ["ρ，A，TOM", "秩相关、软阈邻接、拓扑重叠相似性"],
            ["wⱼ，λ", "目标j的凸集成权重、权重收缩强度"],
            ["s，κ，Σₛ", "风格、共享收缩强度、风格潜在协方差"],
            ["Tⱼ，OAVⱼ", "已确认单位的感官阈值、浓度/阈值之比"],
        ],
        [1.2, 3.8],
    )


def prediction_methods():
    h("3 问题一：缺失条件下的多目标评分")
    h("3.1 折内处理与联合目标", 2)
    p(
        "将50个标准化评分与50个原始品评均值组成联合响应，分别按每个训练集的目标均值与标准差缩放，使少数高方差属性不支配多目标损失。预测后再还原到相应尺度；标准化头保留与原文任务的可比性，原始头为0—6输出提供实际观测依据。线性与树模型的缺失填补、缩放及增强特征均只从当前训练部分拟合。"
    )
    eq(
        "L = (1/100n) Σᵢ Σⱼ [(yᵢⱼ − fⱼ(xᵢ))/sⱼ]²",
        r"L=(100n)^{-1}\sum_i\sum_{j=1}^{100}[(y_{ij}-f_j(x_i))/s_j]^2",
    )
    p(
        "基础输入采用训练中位数插补并保留缺失指示。增强分支在训练化学数据上计算Spearman相似性，通过层次聚类形成相关模块，以模块第一主成分概括共变；可确认物理单位与阈值的字段进一步按来源形成平均对数阈值比和超阈比例。增强统计量在每折重新学习，不直接使用完整数据网络给测试样本提供转导优势。"
    )
    h("3.2 基模型、早停与嵌套选择", 2)
    p(
        "比较均值、Ridge、PLS、ExtraTrees、浅层GBR、联合CatBoost和网络/阈值增强CatBoost[3]。CatBoost按香气15维、风味15维及口感扩展20维分组，每组同时预测对应标准化和原始目标。训练内部再划出20%用于早停，最多600轮、耐心45轮；确定轮数后在当前全部训练样本重拟合，外层测试标签不参与早停。Ridge正则、PLS维数、树叶规模及CatBoost深度均在内层三折比较。"
    )
    p(
        "外层三折仅负责评价：每次约166/167款训练、83/84款留出；内层三折负责选参和生成训练内OOF预测，以降低选择造成的误差估计偏倚[8]。各模型使用同一外层索引。原作者GBR参数族另独立重训：深度6/9、200棵树、学习率0.04/0.08、子采样0.4/0.8及平方/绝对损失的四组预登记组合，每个目标在外层训练集内单独选参。该缩减搜索不等于完整复现作者全部网格，也不以发表表格中的R²直接相减。"
    )
    h("3.3 收缩凸集成与评分卡一致性", 2)
    p(
        "对内层OOF基预测求非负、和为1的全局权重，再把逐目标权重收缩到全局权重，缓解小样本下为每项单独选模型的波动。权重正则在主流程预先固定，敏感性实验改变其强度但不据外层结果重新选主参数。凸组合使最终预测保留各基模型的可审计贡献，权重表逐折逐属性导出。"
    )
    eq(
        "min  Σᵢ(yᵢⱼ − Σₖwⱼₖ f̂ᵢⱼₖ)²/sⱼ² + λ‖wⱼ−w₀‖²",
        r"\min_{w_j\in\Delta_K}n^{-1}\sum_i(y_{ij}-\sum_k w_{jk}\hat f_{ijk})^2/s_j^2+\lambda\|w_j-w_0\|_2^2",
    )
    eq("wⱼₖ ≥ 0,     Σₖ wⱼₖ = 1", r"w_{jk}\ge0,\qquad\sum_k w_{jk}=1")
    p(
        "原始尺度的点预测限制在0—6，并使麦芽、酒花与酯类的子描述强度不高于其所属总体强度。标准化评分不同属性的尺度不同，不对z分数直接施加这一大小关系。正式结果同时保留实测均值、共识等级、折外预测和全量设计评分，避免把训练拟合结果用于性能报告。"
    )
    h("3.4 独立校准的预测区间", 2)
    p(
        "区间采用独立分割保形校准[5]。在每个外层训练部分内，固定结构CatBoost只使用75%的proper训练样本；其余25%校准样本的标签不进入拟合、早停或模型选择。各属性残差的有限样本顺序统计量给出名义95%区间。为使区间包含主集成点预测，只向外扩张区间；原始尺度再截到合法0—6范围。"
    )
    eq(
        "qⱼ = eⱼ,(⌈(ncal+1)·0.95⌉),     Iⱼ(x)=[f̃ⱼ(x)−qⱼ, f̃ⱼ(x)+qⱼ]",
        r"q_j=e_{j,(\lceil(n_{cal}+1)0.95\rceil)},\quad I_j(x)=[\tilde f_j(x)-q_j,\tilde f_j(x)+q_j]",
    )
    p(
        "本方法与直接把交叉验证残差套入正态公式不同：校准数据具有独立用途，实际覆盖率与区间宽度由外层测试重新核验。交换性和风格分层近似限制需要保留，不能把逐属性边际覆盖解释为每个风格都达到95%，更不能解释成50项评分卡的联合覆盖。区间包含测量与预测误差，不能当作某种配方改善的因果置信区间。"
    )


def attribution_methods():
    h("4 问题二：化学网络与稳定关键化合物")
    h("4.1 完整网络与训练折结构复核", 2)
    p(
        "利用附件2给出的完整关联数据建立化学共变网络，并以附件1独立重算核验231×231矩阵。Spearman相关对严格单调变换不变，适合混合化学测量尺度的共变分析；相关的正负符号均保留在原矩阵。网络社区采用正向软阈相似性及拓扑重叠度，避免将一条任意硬阈值边视为确定机制[6]。"
    )
    eq(
        "aᵢⱼ=[(1+ρᵢⱼ)/2]ᵝ,     TOMᵢⱼ=(Σᵤaᵢᵤaᵤⱼ+aᵢⱼ)/(min(kᵢ,kⱼ)+1−aᵢⱼ)",
        r"a_{ij}=((1+\rho_{ij})/2)^\beta,\quad\mathrm{TOM}_{ij}=\frac{\sum_u a_{iu}a_{uj}+a_{ij}}{\min(k_i,k_j)+1-a_{ij}}",
    )
    p(
        "主网络预设β=6，展示边阈值为该网络TOM第90分位且不低于0.08；当前全数据阈值为0.0857。另以β=4、6、8检验软阈值敏感性。软阈值只是连续化相似性的选择，不能用无标度拟合R²证明化学网络真实。完整附件网络用于描述和定义探索性解释组；另外在各外层训练部分独立重建网络，比较ARI、共归属Jaccard、相关矩阵相似度与大模块成员重叠，检验其对样本扰动的依赖。模块编号可置换，不以编号是否相同判断稳定。"
    )
    fig(
        14,
        "化学共变网络的社区结构与来源分布",
        "图中边表示共变相似性，不表示化合物之间的因果作用；完整计算矩阵及展示边规则见支撑材料。",
        height=510,
    )
    h("4.2 留出样本上的模型解释与风格控制", 2)
    p(
        f"对50个感官属性分别拟合单目标CatBoost解释器，使用共同的三折测试划分。全231变量模型保留pH、色度、派生量和内标等控制项；Top-3仅在字典审定的{candidate_count()}个具体化学实体中选择。乙醇、二氧化碳及以A.U.表示的有名化合物不会因单位而误被排除，单位不足只限制物理浓度与阈值解释。删掉控制项会使共变化合物承担被遗漏贡献，因此仅合格化合物模型作为敏感性对照；另加入风格虚拟变量检查风格混杂。"
    )
    p(
        "在每个外层留出啤酒上计算TreeSHAP，按平均绝对贡献汇总候选强度；图中的方向曲线仍是模型响应，不是化合物干预的因果效应[4]。共变模块的整组置换保持模块内部联合结构，以留出R²下降核验模型对该组的依赖。此处给出的模型归因属于单目标解释器，与第一问集成模型有不同分工，不将其SHAP强行说成主集成的精确分解。"
    )
    eq(
        "Iⱼₖ=(1/n) Σᵢ |φᵢⱼₖ|,     ΔR²ₘ=R²(Y,f(X))−R²(Y,f(X^(πₘ)))",
        r"I_{jk}=n^{-1}\sum_i|\phi_{ijk}|,\quad\Delta R_m^2=R^2(Y,f(X))-R^2(Y,f(X^{\pi_m}))",
    )
    fig(18, "个体SHAP与整模块置换的交叉核验")
    h("4.3 分层重采样、替代性与化学证据", 2)
    p(
        f"在每种风格内部按啤酒有放回抽样，并保持原风格样本数。100轮中每轮真实重训50个ExtraTrees模型，每模型40棵树；四个独立进程并行，每5轮保存抽样行号和重要性检查点。插补中位数只从该轮样本估计，Top-3名次在{candidate_count()}个合格化合物中计算。频率反映抽样、有限树数和相关替代的变化；它是算法条件下的稳定性证据，不是因果作用概率[7]。候选资格修订后对保留的全部重要性重新排序，不沿用旧的候选标志。"
    )
    eq(
        "π̂ⱼₖ = B⁻¹ Σᵦ 1{k∈Top3ⱼ^(ᵇ)},     J(A,B)=|A∩B|/|A∪B|",
        r"\hat\pi_{jk}=B^{-1}\sum_b\mathbf1\{k\in\mathrm{Top3}_j^{(b)}\},\quad J(A,B)=|A\cap B|/|A\cup B|",
    )
    p(
        "最终逐属性列出三项留出SHAP候选，并同时报告其重采样频率、名次中位数、所属模块、来源、单位和可确认阈值。若同一模块中若干变量交替入选，优先解释为候选组的替代，而非宣称单个名字唯一正确。进一步以风格内秩相关和风格调整的岭回归方向提供不同模型原理的核验；方法不一致时保留不确定性，不把名次简单相加包装成一致。"
    )
    p(
        "化学合理性从来源、量纲与已知感官阈值三方面讨论。只有经核验的浓度和单位匹配时才使用OAV；大量GC-MS相对丰度没有已确认浓度单位，不能为其套用mg/L阈值。易受共线性影响的排名、解释器R²较低的属性以及风格调整后消失的关联，均降级为探索性候选。原论文的加标结论不替代本研究尚未开展的品评实验。"
    )


def generation_methods():
    h("5 问题三：风格条件生成与约束迁移")
    h("5.1 经验边缘和小样本层次收缩", 2)
    p(
        "22个风格平均仅约11款啤酒，逐风格拟合自由的231维协方差会奇异且不稳定。本研究以训练集经验边缘映射到高斯潜空间，以全体样本共享相关结构，并对风格特有均值和协方差作收缩。该方法是统计分布近似，不能把未校准峰面积生成结果解释成可直接执行的酿造配方。"
    )
    eq(
        "uᵢⱼ=(rank(xᵢⱼ)−1/2)/n,     zᵢⱼ=Φ⁻¹(uᵢⱼ)",
        r"u_{ij}=(\mathrm{rank}(x_{ij})-1/2)/n,\quad z_{ij}=\Phi^{-1}(u_{ij})",
    )
    eq(
        "wₛ=nₛ/(nₛ+κ),     μ̃ₛ=wₛμₛ+(1−wₛ)μ₀",
        r"w_s=n_s/(n_s+\kappa),\quad\tilde\mu_s=w_s\mu_s+(1-w_s)\mu_0",
    )
    eq(
        "Σ̃ₛ=wₛΣ̂ₛ+(1−wₛ)Σ̂₀,     x*=F̂⁻¹(Φ(z*))",
        r"\tilde\Sigma_s=w_s\hat\Sigma_s+(1-w_s)\hat\Sigma_0,\quad x^*=\hat F^{-1}(\Phi(z^*))",
    )
    p(
        "协方差作显式正则以保证正定。κ在每个外层训练部分的内层验证选择，比较预登记的0、2、5、10、20、40。各参数使用相同随机数和足够的模拟样本量，减少小风格下蒙特卡洛噪声对选择的影响。边缘及尺度全部从训练数据估计；外层测试只计算分布误差，不反过来调κ。"
    )
    p(
        "对照包含独立条件边缘、全局模型和简单条件高斯。验证同时考察训练尺度标准化的边缘Wasserstein距离、相关结构误差、近邻距离和重复/多样性；某个风格测试样本不足以估计相关时记为不可估，不补出好看的数字。范围内率由经验逆变换机制保证的部分不当作独立验证成绩。"
    )
    h("5.2 派生量与实验控制", 2)
    p(
        "附件给出五个派生字段，但公开绘图脚本未提供其精确计算公式。将它们全部排除为自身预测的输入，比较标准化Ridge、GBR和ExtraTrees对派生字段的训练内/折外重构。仅对达到预登记误差门槛者使用统计重建，其他字段保留联合生成并说明局限；不把回归近似写成物理恒等式。实验内标固定为训练协议代理值，迁移保持源值。"
    )
    p(
        "外层生成评价中的重建选择只允许使用该折训练数据；完整数据交叉验证结果可以支持最终设计，但不能再回填成未经选择的留出成绩。生成的Tripel、Kriek和Lambic完整谱均调用第一问保存的评分器输出感官均值、等级和预测风险信息，所有设计与实测记录分别标记。"
    )
    h("5.3 最优传输锚点与稀疏联合调整", 2)
    p(
        "Pils/Lager向Tripel迁移以源、目标风格的收缩高斯参数建立联合锚点。对正定协方差采用Brenier高斯传输映射[9]，保留源样本在其风格内的相对位置。随后在潜在空间权衡接近目标、减少总改动和稀疏调整，避免在混合量纲上给所有变量减同一个常数。"
    )
    eq(
        "A=Σₛ⁻¹ᐟ²(Σₛ¹ᐟ²ΣₜΣₛ¹ᐟ²)¹ᐟ²Σₛ⁻¹ᐟ²",
        r"A=\Sigma_s^{-1/2}(\Sigma_s^{1/2}\Sigma_t\Sigma_s^{1/2})^{1/2}\Sigma_s^{-1/2}",
    )
    eq("zOT=μₜ+A(z−μₛ)", r"z_{OT}=\mu_t+A(z-\mu_s)")
    eq(
        "min  α‖z′−zOT‖²_(Σₜ⁻¹) + (1−α)‖z′−z‖² + τ‖z′−z‖₁",
        r"\min_{z'}\alpha\|z'-z_{OT}\|_{\Sigma_t^{-1}}^2+(1-\alpha)\|z'-z\|_2^2+\tau\|z'-z\|_1",
    )
    p(
        "L1项通过近端更新实现，目标协方差的非对角项鼓励相关成分协同变化。输出再映回化学尺度，检查经验可信域、派生关系和内标。均值平移和无稀疏的OT锚点保留为对照；改动数、幅度与目标接近度同时报告。外层迁移代理检验固定收缩κ=20，而全量最终设计使用其训练内部选择的κ；这两个用途的超参数来源分别记录，不合并成同一调参成绩。"
    )
    h("5.4 缺陷不恶化与反事实验证边界", 2)
    p(
        "DMS和4VG的物理浓度变换已核验，分别用19μg/L和0.2mg/L的中位感官阈值作主分析。二乙酰校准表的0.09mg/L阈值虽已找到，但241个正浓度配对中仍有3个明显不一致，其中1个跨越阈值；因此不将附件1该列视为完全校准浓度，只保守约束其模型尺度不增。trans-2-nonenal无可确认绝对阈值时亦保守不增，Stale hops使用感官代理；未知阈值不会被目标风格P95替代成物理阈值。"
    )
    eq(
        "严格不增： C′ⱼ≤Cⱼ；  超阈不增： (C′ⱼ/Tⱼ−1)₊≤(Cⱼ/Tⱼ−1)₊",
        r"C'_j\le C_j;\qquad(C'_j/T_j-1)_+\le(C_j/T_j-1)_+",
    )
    p(
        "两类约束分别输出：源值低于阈值时允许升到阈值，只能称超阈程度不恶化，不能称浓度严格不增。经核验对数列的阈值先变到模型尺度约束，再反变换逐项核验；未检出替代值标记真浓度不可精确确认，推定替代floor不是仪器LOD。源酒28和119的二乙酰字段缺失，其约束以相应训练中位数为基准，单列测量可用性审计，不能声称未知真实浓度已证明不恶化。"
    )
    p(
        "对五项感官缺陷代理，在源到候选的离散步长网格上批量评价，选取最大可行步长，再作末次核验。树模型响应不必单调，故不依赖二分搜索的单调假设；没有非零可行步长时恢复源并记录失败。使用预测上界的保护只是对代理模型的风险控制，合成或反事实样本不自动满足保形区间的分布覆盖条件，也没有真实品评实验证据。"
    )
    p(
        "全量生成画像使用全量评分器；声称外层迁移验证的源酒必须使用其对应的Q1外层模型，目标风格参数也只从该折训练酒估计。真实缺陷浓度约束、感官预测代理和实际品评改善是三个证据层级，结果表分别列示。"
    )


def prediction_results():
    comp = read_csv("q1_model_comparison.csv")
    main = comp.set_index("model").loc["Adaptive_ensemble"]
    strong = read_json(ART / "q1_strong_comparison.json")
    if strong.get("status") != "complete":
        raise ValueError("Strong baseline comparison is incomplete")
    author = strong["models"][1]
    run = read_json(ART / "q1_run_summary.json")
    tm = read_csv("q1_target_metrics.csv")
    ens = tm[tm.model.eq("Adaptive_ensemble")]
    h("3.5 留出性能与公平基线比较", 2)
    p(
        f"全部250款啤酒各留出一次后，主模型在附件4的50维标准化评分上获得宏平均R²={fmt(main.r2_macro)}、MAE={fmt(main.mae_macro)}、RMSE={fmt(main.rmse_macro)}；作者GBR参数族缩减搜索分别为{fmt(author['macro_r2'])}、{fmt(author['macro_mae'])}、{fmt(author['macro_rmse'])}。两者使用同一化学输入、同一外层掩码，并在附件4的50维标准化评分上评价；作者GBR仅训练标准化头，主模型还联合学习公开原始均值，因此差异包含训练任务、模型选择与融合的共同作用，不能单独归因于算法结构。"
    )
    labels = {
        "Mean": "训练均值",
        "Ridge": "Ridge",
        "PLS": "PLS",
        "ExtraTrees": "ExtraTrees",
        "Nature_GBR": "浅层GBR",
        "CatBoost": "联合CatBoost",
        "CatBoost_network": "增强CatBoost",
        "Adaptive_ensemble": "收缩凸集成",
    }
    rows = [
        [
            labels.get(r.model, r.model),
            fmt(r.r2_macro),
            fmt(r.mae_macro),
            fmt(r.rmse_macro),
            pct(r.grade_accuracy),
        ]
        for r in comp.itertuples()
    ]
    rows.append(
        [
            "作者GBR四配置",
            fmt(author["macro_r2"]),
            fmt(author["macro_mae"]),
            fmt(author["macro_rmse"]),
            "未训练原始头",
        ]
    )
    table(
        "相同外层划分上的模型对照",
        ["方法", "宏R²↑", "宏MAE↓", "宏RMSE↓", "共识等级精确率↑"],
        rows,
        [1.6, 0.8, 0.9, 0.9, 1.2],
        "标准化误差按50个属性等权；共识等级按12500个啤酒—属性格汇总。浅层GBR与作者参数族是两个不同对照。",
    )
    fig(6, "模型预测性能与误差权衡")
    base_model = comp.set_index("model").loc["CatBoost"]
    enhanced = comp.set_index("model").loc["CatBoost_network"]
    audit = read_json(ART / "q1_weight_solver_audit.json")
    gap = max(item["target_weights"]["objective_gap_max"] for item in audit["folds"].values())
    p(
        f"集成并非在所有指标均优于单模型：联合CatBoost的宏R²为{base_model.r2_macro:.3f}，略高于集成；集成则在当前MAE与等级精确率上较好。增强分支相对联合CatBoost的宏R²差为{enhanced.r2_macro - base_model.r2_macro:+.4f}，不支持先验/网络增强必然提升的说法。线性族存在极端外推，负R²完整保留。另以穷举63个非空单纯形面的活动集解核对权重，相同凸目标的最大差为{gap:.2e}，未发现数值求解失败导致的平均权重回退。"
    )
    boot = read_csv("q1_strong_comparison_bootstrap.csv")
    # Column naming is defined by q1_sensitivity.py; distinguish delta signs.
    delta = strong["point_differences_main_minus_author"]
    intervals = strong["style_stratified_paired_bootstrap"]["percentile_2_5_median_97_5"]
    rint = intervals["delta_r2_main_minus_author"]
    reduction = intervals["mae_reduction_author_minus_main"]
    mint = [-reduction[2], -reduction[1], -reduction[0]]
    p(
        f"相对该作者算法族基线，宏R²差为{delta['macro_r2']:+.4f}，MAE差为{delta['macro_mae']:+.4f}。按风格分层、对固定折外预测进行1000次配对Bootstrap，R²差的95%百分位区间为[{rint[0]:.4f}, {rint[2]:.4f}]，MAE差区间为[{mint[0]:.4f}, {mint[2]:.4f}]。这是对当前测试样本及固定预测的条件比较，未包含重新训练或其他拆分的算法不确定性；四配置搜索也限制了对原论文完整调参流程的外推。"
    )
    p(
        f"50项中有{int((ens.r2 > 0).sum())}项R²为正，最佳与最弱属性之间差异明显，不能用一个宏平均值代表所有风味都易于预测。总体喜好及一些低强度香气仍受品评噪声、未观测成分和样本范围限制。图中展示预先选定的总体麦芽香、酒花风味、苦味、酸度、DMS和总体喜好，完整50项及负R²均列入附录和结果表。"
    )
    fig(8, "预定代表属性的实测与折外预测", "散点每点为一款留出酒；不是全量拟合图。", height=550)
    h("3.6 真实量表评分、区间及完整输出", 2)
    p(
        f"原始0—6群体均值的折外MAE为{fmt(main.raw_mae)}；四舍五入后的共识等级精确率为{pct(main.grade_accuracy)}，相差不超过1级的比例为{pct(main.grade_within1)}，等级MAE为{fmt(main.grade_mae)}。QWK只对真值/预测合并后具有至少两个等级的属性取平均，其余属性不伪记为1。等级成绩依赖均值共识定义，并非预测个人打分准确率。"
    )
    fig(
        9,
        "等级误差、等级分布与各风格评分表现",
        "左上为行内比例及真实支持数，左下为等级分布；右侧按风格显示原始均值MAE。",
        height=530,
    )
    p(
        f"独立校准区间的整体逐属性边际覆盖为：标准化头{pct(run['interval_coverage_z'])}、原始头{pct(run['interval_coverage_raw'])}。覆盖率与区间宽度共同报告，避免仅靠宽区间获得好看覆盖。附录保留逐属性/风格检查；不能由全体平均覆盖推断稀有风格或合成配方具有同样保证。"
    )
    fig(10, "独立校准预测区间的实际覆盖与宽度")
    p(
        "正式评分工作簿提供250×50的原始均值、共识等级和折外验证长表；另列全量模型的设计评分。附件3副本填写官方beer编号1—12的50项共识输出，修正Barnyard错误链接。子描述在群体均值意义下可以低于总体强度，因此直接写入模型输出格，并在填表说明中说明与个人勾选规则的区别。"
    )
    h("3.7 缺失鲁棒性、权重和标签敏感性", 2)
    st = read_csv("q1_stress_tests.csv")
    rows = []
    for kind, label in [
        ("random_missing", "随机单元缺失"),
        ("block_missing", "整列组缺失"),
        ("measurement_noise", "测量噪声"),
    ]:
        sub = st[st.kind.eq(kind)]
        levels = sorted(sub.level.unique())
        for level in [levels[0], levels[-1]]:
            g = sub[sub.level.eq(level)]
            rows.append(
                [
                    label,
                    fmt(level, 2),
                    fmt(g.r2_macro.mean()),
                    fmt(g.r2_macro.std()),
                    pct(g.grade_within1.mean()),
                ]
            )
    table(
        "留出压力实验的端点摘要",
        ["扰动", "比例/σ倍数", "平均宏R²", "折/种子标准差", "±1级比例"],
        rows,
        [1.4, 1.1, 1, 1.2, 1.1],
    )
    fig(
        11,
        "缺失、整组失测与测量噪声的鲁棒性",
        "阴影为3外折×3随机扰动种子的经验标准差；不是置信区间。每种情景都保留同一训练模型。",
    )
    lam = read_csv("q1_sensitivity_lambda.csv")
    pooled = lam[lam["fold"].astype(str).eq("OOF_all")]
    if len(pooled) != 5:
        raise ValueError("All five complete OOF weight sensitivities are required")
    table(
        "固定基模型的权重收缩敏感性",
        ["λ", "宏R²", "宏MAE", "等级精确率", "原始均值MAE"],
        [
            [
                fmt(r.lambda_target, 2),
                fmt(r.z_macro_r2),
                fmt(r.z_macro_mae),
                pct(r.grade_accuracy),
                fmt(r.raw_mean_mae),
            ]
            for r in pooled.itertuples()
        ],
        [1, 1, 1, 1.2, 1.4],
        notes="λ=0.15为主分析；其他行仅作敏感性，不事后替换主成绩。",
    )
    agg = read_json(ART / "q1_sensitivity_label_audit.json")
    p(
        f"保持基模型与训练内OOF不变，比较λ=0、0.05、0.15、0.5、1的权重收缩；主λ=0.15预先冻结，不以外层成绩择优替换。网络/阈值增强相对原始CatBoost的逐属性差值在附录完整展示。三个扰动种子检验的是同一训练模型的输入稳定性；本研究没有将预生成的其他划分冒充已完成的重复嵌套训练。"
    )
    p(
        f"标签敏感性更显著：均值共识与中位数、最低并列众数的精确一致率分别为{pct(agg['median_vs_mean_consensus']['exact_agreement'])}和{pct(agg['mode_vs_mean_consensus']['exact_agreement'])}。先在每位评委内平均重复品评、再对评委等权，仅使{agg['rater_equal_vs_record_weighted']['consensus_grade_flip_cells']}个/12500个等级翻转。故明确估计对象比任意反标准化更重要；不能声称由z分数唯一反推出全部原始打分。"
    )
    fig(
        12,
        "集成组成与相对作者算法族基线的配对差值",
        "右图使用独立强GBR缩减搜索基线；Bootstrap只对保存的折外预测重采样。",
    )


def generation_results():
    val = pd.read_csv(ART / "q3_validation.csv")
    abl = pd.read_csv(ART / "q3_ablation.csv")
    allv = pd.concat([val, abl], ignore_index=True)
    grouped = allv.groupby("model")[
        ["w1_scaled", "corr_rmse", "unique_fraction", "near_duplicate_rate"]
    ].mean()
    h("5.5 风格生成的外层比较与多样性", 2)
    labels = {
        "hier_copula": "层次Copula",
        "global_copula": "全局Copula",
        "independent_marginal": "独立条件边缘",
        "conditional_gaussian": "条件高斯",
    }
    rows = [
        [
            labels[k],
            fmt(r.w1_scaled),
            fmt(r.corr_rmse),
            pct(r.unique_fraction),
            pct(r.near_duplicate_rate),
        ]
        for k, r in grouped.iterrows()
    ]
    table(
        "生成模型在相同外层单元上的对照",
        ["方法", "缩放W1↓", "相关RMSE↓", "唯一比例↑", "近重复比例↓"],
        rows,
        [1.5, 1.1, 1.1, 1.1, 1.1],
        "对22风格×3折等权平均。相关误差仅在可估单元计算；不同指标不会强行合并成单一优胜结论。",
    )
    corr_n = int(val.corr_rmse.notna().sum())
    p(
        f"层次模型的边缘W1为{fmt(grouped.loc['hier_copula', 'w1_scaled'])}，优于全局模型的{fmt(grouped.loc['global_copula', 'w1_scaled'])}；相关误差为{fmt(grouped.loc['hier_copula', 'corr_rmse'])}，而全局模型为{fmt(grouped.loc['global_copula', 'corr_rmse'])}，说明边缘保真与联合结构之间存在取舍。66个风格—折单元中只有{corr_n}个有足够测试样本计算相关，其余留空。小风格的单次误差波动较大，不能只展示Tripel等较大风格。"
    )
    fig(23, "各风格留出分布的边缘误差")
    fig(
        24,
        "模型之间的相关结构保真比较",
        "NaN单元不按零误差参与平均；留出样本量仅1—11款，相关检验的统计精度有限。",
    )
    p(
        "全量最终模型为Tripel、Kriek和Lambic各生成120个候选，共360个完整231维化学谱。唯一比例与近邻距离共同排查简单复制训练样本；唯一比例为1只排除精确重复，不能单独证明新颖、可酿造或感官优越。使用相同评分器得到的设计感官画像与真实风格均值并列；生成样本分位带仅反映模型输出分布，不是实测置信区间。"
    )
    fig(26, "真实与生成啤酒的化学风格景观", "设计感官指标来自Q1全量模型；没有真实新酒品评。")
    h("5.6 迁移、逐项保护与三问衔接", 2)
    methods = pd.read_csv(ART / "q3_migration_methods.csv")
    rows = []
    for r in methods.itertuples():
        rows.append(
            [
                r.method,
                fmt(r.final_strict_mean_target_mahalanobis),
                fmt(r.final_exceedance_mean_target_mahalanobis),
                fmt(r.latent_mean_abs_change),
                "-" if pd.isna(r.changed_fraction) else pct(r.changed_fraction),
            ]
        )
    table(
        "11款源酒的迁移方法比较",
        ["方法", "严格约束目标距离↓", "超阈约束目标距离↓", "潜空间平均改动", "稀疏候选改动占比"],
        rows,
        [1.6, 1.2, 1.2, 1.1, 1.1],
    )
    p(
        "Pils/Lager的11款观测均作为源酒，三种迁移方法分别输出严格不增和超阈不增两个版本，共66条完整记录。稀疏惩罚与联合结构共同作用，仍可能需要调整较多相关成分；因此如实报告改动比例和幅度，不把L1名称等同于只改三项。感官保护沿41点步长网格核验，无法获得非零可行改动时恢复源谱并记下该情况。"
    )
    p(
        "最终结果显示，66/66条主迁移记录和44/44条外层记录均选中α=0，实际化学变化及感官预测变化均为零。约束前提议可以接近目标风格，但41点直线网格中2640个正α组合均不能同时满足五项均值及上界非增，最常见瓶颈为4VG。这说明当前路径搜索与严格代理约束冲突，不能称为迁移成功，也不能据此证明整个高维可行域没有解。派生汇总预测在源点的残差会产生不连续；独立残差锚定诊断仅得到极小可行微步，未计作有效迁移。"
    )
    h("5.6.1 独立可行方向搜索的探索性修复", 3)
    p(
        "为区分路径受限与整个可行域无解，另行冻结种子20261030，每个源酒生成600个候选，共6600个。候选由三类目标方向的非负凸组合、稀疏坐标掩码及0.15—1步长构造；四项化学严格投影后，对派生字段保留源测量残差，以消除源点不连续。仅接受五项感官均值及上界均不增、目标距离下降、平均训练稳健尺度改变量至少0.01的候选，再按目标距离最小选出设计。该扩展是全量数据的最终设计探索，未改写原主搜索或外层指标。"
    )
    eq(
        "s_new = f(x_new) + [s_source − f(x_source)]",
        r"s_{new}=f(x_{new})+[s_{source}-f(x_{source})]",
    )
    exploration = pd.read_csv(ART / "q3_feasible_design_search_summary.csv")
    selected = exploration[exploration.design_status.eq("feasible_nonzero_design_found")]
    table(
        "独立搜索找到的非零代理可行设计",
        ["源酒beer", "源目标距离", "设计目标距离", "距离改善", "尺度改变量", "源缺失字段"],
        [
            [
                r.beer,
                fmt(r.source_target_mahalanobis),
                fmt(r.design_target_mahalanobis),
                fmt(r.target_distance_reduction),
                fmt(r.mean_abs_delta_training_scale),
                r.source_missing_feature_count,
            ]
            for r in selected.itertuples()
        ],
        [1, 1.2, 1.2, 1, 1.1, 1],
        "距离为训练经验高斯空间的目标Mahalanobis距离；不是分类成功率。源酒119二乙酰缺失，其化学约束仅相对填充值。",
    )
    p(
        f"独立搜索为{len(selected)}/11款源酒找到非零可行设计，其余保留原谱；所有已选设计重新调用Q1并逐值核验，五项均值与上界、四项化学约束及内标均通过。距离改善仍较有限，尤其两款仅有小幅接近；不能把3/11当成留出成功率或实验品评改善。它证明预设直线网格未找到解不等于高维邻域无可行候选，后续应进一步检验模型误差、未知真实浓度及实际工艺约束。"
    )
    fig(29, "主搜索回退与探索性可行迁移设计")
    constraints = pd.read_csv(ART / "q3_constraint_summary.csv")
    known = constraints[constraints["pass"].notna()]
    bad = known[~known["pass"].astype(str).str.lower().isin(["true", "1"])]
    p(
        f"逐项核验表包含{len(known)}个有定义的“方法×版本×缺陷”检查组，其中{len(bad)}组未通过。每组保留源酒数，完整逐值细节可独立复算；组数不是啤酒数。化学尺度与感官代理分开报告，二乙酰的单位歧义保留在标定审计中，不能把严格模型值不增说成实测浓度已验证不增。"
    )
    fig(30, "每项缺陷约束的实际通过数量", "分母按每组实际源酒数求和；代理通过不等于实际品评证明。")
    outer = pd.read_csv(ART / "q3_migration_outer_sensory.csv")
    p(
        f"外层反事实表共{len(outer)}行，源酒由对应未见过该酒的Q1外层评分器评价，风格参数也仅来自外层训练酒。它避免用全量评分器假装留出迁移检验，但源酒真实反事实标签仍不可观测；预测改善只是待实验验证的设计假设。Q2候选与Q3成分变化的衔接表将50项Top-3及其稳定频率并入全部源酒记录，用于解释最终设计，没有回填外层算法选择。"
    )
    fig(
        32,
        "稳定候选成分与预测感官变化的三问衔接",
        "关键候选取自Q2；Q3改变与Q1响应是模型链的解释，不是化合物的因果干预效应。",
    )
    h("5.7 收缩、随机种子、派生关系与效率", 2)
    tune = pd.read_csv(ART / "q3_final_kappa.csv")
    best = tune.loc[tune.score.idxmin()]
    p(
        f"最终训练内部选择κ={best.kappa:g}；κ=2与5的内部目标接近，增大收缩并非始终更好。以0—40范围、三个随机种子检验分布误差，完整曲线在正文及附录给出。共同随机数减少了参数比较的模拟噪声，却不能消除小样本风格参数不确定性。"
    )
    fig(27, "收缩参数的训练内部选择与敏感性")
    derived = pd.read_csv(ART / "q3_derived_rebuild_summary.csv")
    rows = [
        [
            r.feature,
            r.selected_model,
            fmt(r.r2_mean),
            fmt(r.r2_min),
            "重建" if r.rebuild_applied else "保持联合",
        ]
        for r in derived.itertuples()
    ]
    table(
        "派生字段的折外重建诊断",
        ["字段", "候选模型", "平均R²", "最弱折R²", "最终设计"],
        rows,
        [1.4, 1.4, 1, 1, 1.2],
    )
    p(
        "acids_sum、aroma_hops_sum、esters_sum和sulfur_sum达到平均R²≥0.80、最弱折≥0.75及负值率差≤0.08的预登记门槛，最终设计采用统计重建；kcalperc未达最弱折门槛，保留联合生成。该决定只用于最终设计，外层生成成绩仍按该折训练允许的流程评估，不将最终选出的重建器回填外层。内标在所有生成及迁移记录中分别固定或保持源值。"
    )


def synthesis():
    h("6 模型评价、适用范围与计算效率")
    p(
        "本研究的主要贡献是把评分尺度、折外预测、稳定归因和受约束设计贯通，而不是堆叠更多算法名称。原始公开评分解决了0—6量表的观测依据，38维唯一指纹解决匿名映射；独立原作者算法族重训使预测改进可以同口径检验；候选频率与联合生成约束则保留了小样本和共线性的实际困难。"
    )
    p(
        "局限主要来自独立啤酒只有250款、风格样本不均、部分相对丰度单位不明，以及12项原始z分数的源处理仍未完全确认。缺失压力是受控模拟，不能据此证明所有真实失测机制均可处理；完整数据网络的模块置换是探索性解释；反事实候选没有酿造与盲品实验证据。模型对本样本商业风格的有效性不能直接推广到新产区、全新工艺或未知化合物。"
    )
    runtime = pd.read_csv(ART / "q3_runtime.csv").iloc[0]
    q2 = read_json(TABLES / "q2/q2_run_metadata.json")
    q1 = read_json(ART / "q1_run_summary.json")
    table(
        "计算与可复现范围",
        ["环节", "实测/配置", "解释"],
        [
            [
                "Q1",
                f"记录的续跑墙钟{q1['seconds'] / 60:.1f}分钟；主线程8",
                "保留前序缓存，不能当作无缓存完整训练耗时",
            ],
            ["作者GBR", "1950次拟合；约16分钟", "4配置×3内折×50目标×3外折，另含外折重拟合"],
            [
                "Q2",
                "450个CatBoost对照；5000个ExtraTrees重采样拟合",
                "重采样4进程，各模型1线程；完整抽样索引保存",
            ],
            [
                "Q3",
                f"完整最终运行{runtime.elapsed_seconds:.1f}秒；线程上限3",
                "包括生成、约束、外层检查和联表，非单样本推断时延",
            ],
        ],
        [1.1, 2.1, 2.8],
    )
    p(
        "所有结果保留数据版本、种子、外层索引、关键参数、模型、逐项CSV与绘图源。代码支持新CSV缺失字段插入NaN后统一评分；新增样本若缺失过高或超出训练分布，必须结合区间和特征审计判断。缓存带有数据/方法身份检查，正式支撑包不包含原官方附件、环境目录或临时训练缓存。"
    )
    h("7 结论")
    main = read_csv("q1_model_comparison.csv").set_index("model").loc["Adaptive_ensemble"]
    p(
        f"针对问题一，构建了有真实原始量表依据的联合评分器，50维标准化折外宏R²为{fmt(main.r2_macro)}，共识等级精确率为{pct(main.grade_accuracy)}，并给出实际覆盖检验和完整250款评分卡。相对缩减搜索的作者GBR算法族提升由同一留出掩码配对核验，结论范围限于该数据和当前协议。"
    )
    p(
        "针对问题二，完成全部50项的150条具体化合物候选与100次真实重采样。结果显示候选具有不同稳定程度，相关替代和风格混杂不能忽略；完整频率、排名分布和低预测属性随表输出，作为后续加标实验优先级依据。"
    )
    p(
        "针对问题三，提供三种风格的360个完整化学设计与11款Pils/Lager向Tripel的66条迁移记录。层次收缩改善当前边缘分布误差，但相关结构未在所有指标领先；逐项保护已核验，但原主搜索全部回退，独立全量搜索得到3个非零代理可行设计；真实配方可行性与品评改善仍需实验确认。"
    )


def references():
    h("参考文献")
    refs = [
        "[1] Schreurs M, Piampongsant S, Roncoroni M, et al. Predicting and improving complex beer flavor through machine learning[J]. Nature Communications, 2024, 15:2368. DOI:10.1038/s41467-024-46346-0.",
        "[2] Schreurs M, et al. Predicting and improving complex beer flavor through machine learning: public data, version 4[DS]. Zenodo, 2026-10-24. https://zenodo.org/records/23624915（访问：2026-10-27）.",
        "[3] Prokhorenkova L, Gusev G, Vorobev A, Dorogush A V, Gulin A. CatBoost: unbiased boosting with categorical features[C]. NeurIPS, 2018. arXiv:1706.09516.",
        "[4] Lundberg S M, Lee S I. A Unified Approach to Interpreting Model Predictions[C]. NeurIPS, 2017. arXiv:1705.07874.",
        "[5] Lei J, G’Sell M, Rinaldo A, Tibshirani R J, Wasserman L. Distribution-Free Predictive Inference for Regression[J]. Journal of the American Statistical Association, 2018, 113(523):1094–1111. arXiv:1604.04173.",
        "[6] Langfelder P, Horvath S. WGCNA: an R package for weighted correlation network analysis[J]. BMC Bioinformatics, 2008, 9:559. DOI:10.1186/1471-2105-9-559.",
        "[7] Meinshausen N, Bühlmann P. Stability selection[J]. Journal of the Royal Statistical Society B, 2010, 72(4):417–473. arXiv:0809.2932.",
        "[8] Varma S, Simon R. Bias in error estimation when using cross-validation for model selection[J]. BMC Bioinformatics, 2006, 7:91. DOI:10.1186/1471-2105-7-91.",
        "[9] Peyré G, Cuturi M. Computational Optimal Transport[J]. Foundations and Trends in Machine Learning, 2019, 11(5–6):355–607. arXiv:1803.00567.",
        "[10] MathorCup竞赛组委会. 2026年第七届MathorCup数学应用挑战赛——大数据竞赛赛道A初赛赛题、附件及作品规范[Z]. 官方网站：https://www.mathorcup.org/.",
        "[11] OpenAI. Codex（GPT-6.1-sol）[软件/大模型]. 本研究用于代码、分析流程、绘图及中文文稿辅助，2026-10-23—2026-10-27；使用详情见独立AI说明。",
        "[12] MathorCup数学应用挑战赛组委会. MathorCup数学应用挑战赛人工智能工具使用规定（试行）[EB/OL]. 2026-10-16. https://m.saikr.com/contest/notice_detail/49194（访问：2026-10-27）.",
    ]
    for r in refs:
        BLOCKS.append({"type": "reference", "text": r})
    h("AI工具使用声明", 2)
    p(
        "本研究使用OpenAI Codex（GPT-6.1-sol）[11]参与资料检索整理、程序与建模流程实现、调试、图表绘制及中文文稿生成。实验数字来自实际运行输出；外部论文和他队参考未作为本队实测结果。相应图表与源码已标记AI参与；独立《AI工具使用详情说明》由队伍汇总实际人工工作后另行提供，当前论文不代替该说明。队员需独立完成核心工作并对采用内容、数值、引用和最终提交承担责任；本声明不代替队员签署或确认。"
    )


def appendices():
    h("附录A 完整候选、数据校验与补充验证", new=True)
    p(
        "正文后的附录提供全部50项Top-3、较密集的全维性能图和补充敏感性。可编辑代码、完整CSV/XLSX、模型及PNG/PDF/SVG图另见支撑材料；附录图号接续正文，源文件编号可在图表索引中对应。"
    )
    top = read_csv("q2/q2_top3_50x3.csv")
    rows = []
    for target, group in top.groupby("target", sort=False):
        group = group.sort_values("rank_shap_oof")
        cells = [f"{r.compound} ({r.bootstrap_top3_frequency:.2f})" for r in group.itertuples()]
        rows.append([target, *cells, fmt(group.outer_R2_style_adjusted.iloc[0], 2)])
    table(
        "50项感官属性的完整三个候选",
        ["感官属性", "Top-1（频率）", "Top-2（频率）", "Top-3（频率）", "解释器R²"],
        rows,
        [1.3, 1.6, 1.6, 1.6, 0.7],
        f"顺序按风格调整解释器的留出mean|SHAP|，括号为独立ExtraTrees分层重采样Top-3频率，两者不强行混成一个名次。全部候选在{candidate_count()}个审定化学实体集合内。",
    )
    fig(7, "全部50项感官目标的模型性能", height=835)
    fig(3, "缺失与丰度的关系", "该关联不证明特定缺失机制。")
    fig(5, "38维精确复现与12维未确认的标准化核验")
    fig(13, "全部属性的增强消融与残差相关")
    fig(15, "按模块及来源标注的231维拓扑重叠矩阵", height=520)
    fig(19, "代表性化合物的留出SHAP响应")
    fig(20, "风格控制前后的预测误差")
    fig(25, "生成谱的近邻距离与重复诊断")
    fig(28, "代表字段边缘分布的生成核验")
    fig(31, "原始评分与不同共识统计量的敏感性")
    fig(
        33,
        "三类风格的完整化学指纹",
        "三环分别表示真实均值、生成均值及生成相对离散度；所有字段均以真实数据尺度标准化。",
        height=430,
    )
    fig(
        34,
        "三类风格的完整感官指纹",
        "区分专家实测均值、真实酒的模型预测与生成酒的模型预测；生成分位带不是实测置信区间。",
        height=430,
    )
    fig(
        35,
        "附件3对应十二款啤酒的感官画像",
        "严格按官方beer编号1至12排列；实测、折外预测与全量拟合预测分别标示。",
        height=800,
    )
    h("附录B 复现文件与结果定位", new=True)
    table(
        "代码、输出与复现关系",
        ["入口/文件", "作用", "关键结果"],
        [
            [
                "run_all.py / config.json",
                "数据路径、阶段执行、新样本预测",
                "队号与种子配置；不包含身份进匿名正文",
            ],
            [
                "data.py / reference_metadata/",
                "只读输入及匿名映射",
                "字典、变换审计、分折和模板纠错记录",
            ],
            [
                "q1.py / benchmark.py",
                "嵌套模型、校准区间、强GBR对照",
                "q1_all_scores.csv及同口径OOF NPZ",
            ],
            ["q1_sensitivity.py", "固定模型权重和标签口径", "paired Bootstrap与λ/聚合敏感性"],
            [
                "q2.py / tables/q2/",
                "网络、TreeSHAP、100轮真实重采样",
                "150行Top-3及1265000行完整重要性长表",
            ],
            [
                "q3.py / artifacts/q3_*",
                "风格生成、OT迁移、逐项约束",
                "360个谱、66条迁移记录及外层验证",
            ],
            [
                "export_results.py / build_results_xlsx.mjs",
                "类型化结果工作簿和修复评分卡",
                "4份XLSX；公式由原生Excel独立重算",
            ],
            [
                "assemble_paper.py / build_docx.mjs",
                "从完成结果生成论文",
                "Markdown、原生Word公式、PDF",
            ],
            [
                "verify_submission.py",
                "数值、文件、模型和制品检查",
                "verification/final_checks.json及校验清单",
            ],
        ],
        [1.7, 1.8, 2.7],
    )
    p(
        "官方1—8附件不在支撑包内重复分发；从原赛题目录配置MATHORCUP_DATA_DIR，作者公开原始评分路径通过MATHORCUP_RAW_SENSORY指定。运行环境、版本与命令见README。保存模型可直接对符合字段名的新CSV预测；重新完整训练耗时明显高于直接推断，缓存和多线程配置均有记录。"
    )
    h("附录C 全部计算源程序", new=True)
    p(
        "以下按实际运行模块列出本研究计算、绘图、导出及核验源程序。代码排版行折返仅用于纸面阅读，原始可执行文件保留在支撑包相同相对路径中。第三方库作为依赖列出，不复制其源码。"
    )
    source_files = [
        "common.py",
        "data.py",
        "q1.py",
        "benchmark.py",
        "q1_sensitivity.py",
        "q2.py",
        "q3.py",
        "q3_feasible_design.py",
        "verify_q3_extension.py",
        "calibration_audit.py",
        "precompute_final.py",
        "run_all.py",
        "extra_evidence.py",
        "assemble_paper.py",
        "paper_q2_results.py",
        "export_results.py",
        "build_results_xlsx.mjs",
        "build_docx.mjs",
        "render_paper.ps1",
        "verify_workbooks.ps1",
        "verify_q2.py",
        "verify_core.py",
        "verify_submission.py",
        "package_submission.py",
        "acquire_raw_data.py",
        "prepare_commitment.ps1",
        "weight_solver_audit.py",
        "render_review.py",
        "publication_visuals.py",
    ]
    for name in source_files:
        source = HERE / name
        if not source.exists():
            raise FileNotFoundError(f"Complete source appendix requires {source}")
        h(name, 3)
        BLOCKS.append(
            {
                "type": "code",
                "language": "python"
                if name.endswith(".py")
                else "javascript"
                if name.endswith(".mjs")
                else "powershell",
                "text": source.read_text("utf-8").rstrip(),
            }
        )


def renumber_references():
    """Put bibliography in first-citation order while preserving code verbatim."""
    ref_blocks = [b for b in BLOCKS if b["type"] == "reference"]
    refs = {int(re.match(r"\[(\d+)\]", b["text"]).group(1)): b for b in ref_blocks}
    order = []
    for b in BLOCKS:
        if b["type"] in ["reference", "code"]:
            continue
        for key in ["text", "caption", "note"]:
            for number in re.findall(r"\[(\d+)\]", str(b.get(key, ""))):
                old = int(number)
                if old in refs and old not in order:
                    order.append(old)
    order.extend(k for k in refs if k not in order)
    mapping = {old: i + 1 for i, old in enumerate(order)}
    for b in BLOCKS:
        if b["type"] == "code":
            continue
        for key in ["text", "caption", "note"]:
            if key in b and b[key] is not None:
                b[key] = re.sub(
                    r"\[(\d+)\]",
                    lambda m: f"[{mapping.get(int(m.group(1)), int(m.group(1)))}]",
                    b[key],
                )
    positions = [i for i, b in enumerate(BLOCKS) if b["type"] == "reference"]
    for index, old in zip(positions, order):
        BLOCKS[index] = refs[old]


def assemble():
    global EQ, TC, FC
    BLOCKS.clear()
    EQ = TC = FC = 0
    required = [
        ART / "q1_run_summary.json",
        ART / "q1_strong_comparison.json",
        ART / "q3_sensory_profile.csv",
        ART / "q1_figure12_source.json",
    ]
    for f in required:
        if not f.exists():
            raise FileNotFoundError(f)
    if (
        read_json(ART / "q1_figure12_source.json")["bootstrap_table"]
        != "q1_strong_comparison_bootstrap.csv"
    ):
        raise ValueError(
            "Figure12 must be redrawn from the completed strong author-family comparison"
        )
    foundation()
    prediction_methods()
    prediction_results()
    attribution_methods()
    from paper_q2_results import append_results

    append_results(
        {k: globals()[k] for k in ["h", "p", "table", "fig", "read_csv", "read_json", "fmt", "pct"]}
    )
    generation_methods()
    generation_results()
    synthesis()
    references()
    appendices()
    renumber_references()
    main = read_csv("q1_model_comparison.csv").set_index("model").loc["Adaptive_ensemble"]
    strong = read_json(ART / "q1_strong_comparison.json")
    author = strong["models"][1]
    top = read_csv("q2/q2_top3_50x3.csv")
    val = pd.read_csv(ART / "q3_validation.csv")
    abstract = [
        "啤酒风味由共变化合物、非线性感知及品评差异共同形成。本研究针对缺失条件下的感官评分、关键成分辨识及风格生成迁移，使用250款啤酒、231个化学/理化字段和50项专家属性，并引入作者公开的2197条原始0—6品评记录。通过38维唯一数值指纹完成匿名映射，另12维源标准化差异保持未确认；化学变换、缺失及模板公式逐项核验。",
        f"问题一建立联合标准化/原始均值评分器，采用训练折内预处理、三折嵌套选择及收缩凸集成。相同留出掩码下，宏R²为{main.r2_macro:.3f}，作者GBR参数族四配置基线为{author['macro_r2']:.3f}；MAE为{main.mae_macro:.3f}。真实均值共识等级精确率{pct(main.grade_accuracy)}、±1级比例{pct(main.grade_within1)}。以独立split conformal核验区间，结合缺失、噪声和权重扰动检查鲁棒性，提供全部250×50评分。",
        f"问题二以秩相关和拓扑重叠构建化学网络，在{candidate_count()}个具体化学实体中逐属性筛出三项。采用留出TreeSHAP、整模块置换、风格控制及100轮真实分层重采样，得到150条候选并同时报告入选频率、替代性和低预测属性；不把统计归因解释成因果机制。",
        f"问题三采用经验边缘高斯Copula和小样本层次收缩，为Tripel、Kriek、Lambic生成360个完整化学谱。外层边缘W1为{val.w1_scaled.mean():.3f}，相对全局模型改善，但相关结构存在取舍。对11款Pils/Lager实施联合最优传输与L1调整，输出66条迁移记录；严格化学及感官代理联合保护使主搜索全部回退源谱；独立稀疏方向搜索为3/11款源酒找到非零代理可行设计，未计入留出成绩。所有设计为待酿造、盲品验证的候选。代码、完整表及35幅可追溯科学图随文提供。",
    ]
    doc = {
        "title": "基于真实量表联合预测、稳定归因与约束传输的啤酒风味建模",
        "abstract": abstract,
        "keywords": [
            "多目标感官预测",
            "收缩凸集成",
            "稳定化合物筛选",
            "风格条件Copula",
            "约束最优传输",
        ],
        "body": BLOCKS,
    }
    PAPER.mkdir(exist_ok=True)
    (PAPER / "paper_blocks.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (PAPER / "A_研究论文.md").write_text(markdown(doc), encoding="utf-8")
    pd.DataFrame(
        [
            {
                "paper_figure": b["caption"].split()[0],
                "source_id": b["source_id"],
                "source_file": b["file"],
                "caption": b["caption"],
            }
            for b in BLOCKS
            if b["type"] == "figure"
        ]
    ).to_csv(TABLES / "paper_figure_index.csv", index=False, encoding="utf-8-sig")
    print(
        json.dumps(
            {"blocks": len(BLOCKS), "figures": FC, "tables": TC, "equations": EQ},
            ensure_ascii=False,
        )
    )


def markdown(doc):
    lines = [
        "# " + doc["title"],
        "",
        "## 摘要",
        *doc["abstract"],
        "",
        "关键词：" + "；".join(doc["keywords"]),
        "",
    ]
    for b in doc["body"]:
        t = b["type"]
        if t.startswith("h"):
            lines += ["#" * (int(t[1:]) + 1) + " " + b["text"], ""]
        elif t in ["p", "note", "reference"]:
            lines += [b["text"], ""]
        elif t == "equation":
            lines += ["$$", b["latex"] + f"\\tag{{{b['number']}}}", "$$", ""]
        elif t == "figure":
            lines += [f"![{b['caption']}](../{b['file']})", b.get("note", ""), ""]
        elif t == "table":
            lines += [
                b["caption"],
                "|" + "|".join(b["headers"]) + "|",
                "|" + "|".join(["---"] * len(b["headers"])) + "|",
            ]
            lines += [
                "|" + "|".join(str(x).replace("|", "/") for x in row) + "|" for row in b["rows"]
            ]
            lines += [b.get("note") or "", ""]
        elif t == "code":
            lines += ["```" + b.get("language", ""), b["text"], "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    assemble()
