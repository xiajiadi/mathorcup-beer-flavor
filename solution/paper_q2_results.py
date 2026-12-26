# AI辅助：OpenAI Codex（GPT-6.1-sol，OpenAI，2026-10-27）；实际范围见论文AI标记；详情由队伍另行汇总。
"""Q2 results section, invoked by the integrated paper assembler."""


def append_results(api):
    """Append Q2 findings using assembler callbacks supplied in ``api``."""
    h, p, table, fig = api["h"], api["p"], api["table"], api["fig"]
    read_csv, fmt, pct = api["read_csv"], api["fmt"], api["pct"]

    metrics = read_csv("q2/q2_target_model_metrics.csv")
    feature_dictionary = read_csv("feature_dictionary.csv")
    candidate_count = int(
        feature_dictionary["top3_eligible"].astype(str).str.lower().isin({"true", "1"}).sum()
    )
    metrics = metrics.loc[metrics["tag"] == "style_adjusted"].copy()
    top3 = read_csv("q2/q2_top3_50x3.csv")
    network = read_csv("q2/q2_network_fold_preservation.csv")
    beta = read_csv("q2/q2_network_parameter_sensitivity.csv")
    cross = read_csv("q2/q2_cross_method_jaccard_by_target.csv")
    bootstrap_jaccard = read_csv("q2/q2_bootstrap_jaccard_by_target.csv")
    global_stability = read_csv("q2/q2_top3_global_stability.csv")

    r2 = metrics["R2"].astype(float)
    nonpositive = int((r2 <= 0).sum())
    weak = metrics.nsmallest(2, "R2")
    net_means = network[
        ["ari_vs_full_network", "coassignment_jaccard_vs_full", "rho_upper_triangle_correlation"]
    ].mean()
    cross_means = cross.groupby(["method_a", "method_b"])["jaccard_top3"].mean()
    mean_cross_jaccard = float(cross["jaccard_top3"].mean())
    mean_bootstrap_jaccard = float(bootstrap_jaccard["mean_top3_jaccard"].mean())
    sh_boot = cross.loc[
        cross.apply(
            lambda z: (
                {str(z["method_a"]), str(z["method_b"])}
                == {"TreeSHAP_style_adjusted", "Bootstrap_ExtraTrees"}
            ),
            axis=1,
        ),
        "jaccard_top3",
    ]
    sh_boot_mean = float(sh_boot.mean())
    leading = global_stability.sort_values("top3_frequency", ascending=False).head(3)

    h("4.4 外层留出表现与可预测性", 2)
    p(
        f"风格调整模型在50项感官目标上的三折外层OOF R²均值为{fmt(r2.mean(), 3)}，中位数为{fmt(r2.median(), 3)}；"
        f"四分位数范围为{fmt(r2.quantile(0.25), 3)}—{fmt(r2.quantile(0.75), 3)}，最低为{fmt(r2.min(), 3)}。"
        f"其中{nonpositive}项R²不大于0，最低两项为{weak.iloc[0]['target']}（{fmt(weak.iloc[0]['R2'], 3)}）和"
        f"{weak.iloc[1]['target']}（{fmt(weak.iloc[1]['R2'], 3)}）。这说明不同属性的信号强度差别很大："
        "可预测性较高的属性可用于探索候选，低或负R²属性的排名对留出样本较敏感，不能仅凭SHAP名次写成稳定的风味机制。"
        "下表从不同目标中列出SHAP第一名作为代表；它不是全体150条Top-3的替代，完整逐目标清单及不确定性保留在附表。"
    )

    selected = ["alcohol", "acidity", "bitternes", "body", "F_hops_all", "A_malt_all", "clove"]
    target_zh = {
        "alcohol": "酒精感",
        "acidity": "酸度",
        "bitternes": "苦味",
        "body": "酒体",
        "F_hops_all": "酒花总体滋味",
        "A_malt_all": "麦芽总体香气",
        "clove": "丁香味",
    }
    rep = top3[(top3["rank_shap_oof"] == 1) & top3["target"].isin(selected)].copy()
    rep["_target_order"] = rep["target"].map({name: i for i, name in enumerate(selected)})
    rep = rep.sort_values("_target_order")
    rows = []
    for _, row in rep.iterrows():
        candidate_note = row.get("candidate_note", "")
        if candidate_note != candidate_note:
            candidate_note = ""
        rows.append(
            [
                target_zh.get(str(row["target"]), str(row["target"])),
                str(row["compound"]),
                str(row["module"]),
                fmt(row["outer_R2_style_adjusted"], 3),
                pct(row["bootstrap_top3_frequency"], 1),
                str(row["origin"]),
                str(candidate_note),
            ]
        )
    table(
        "不同感官目标的代表性首位化合物候选",
        [
            "感官目标",
            "首位化合物",
            "网络模块",
            "风格调整OOF R²",
            "Bootstrap入选频率",
            "来源",
            "单位/解释提示",
        ],
        rows,
        [1.0, 1.6, 0.7, 1.1, 1.2, 0.8, 1.6],
        notes="每行是该目标按留出样本平均绝对TreeSHAP排序的第一名；频率为100轮分层啤酒重采样中进入该目标Top-3的比例。CO2.PSI.按官方化学名列为候选，但PSI只是压力代理、不是浓度，不计算OAV。频率并非因果概率，低R²目标的首位仅作探索性线索。",
    )

    h("4.5 候选稳定性、替代关系与网络敏感性", 2)
    lead_text = "、".join(
        f"{str(row['display_name'])}（{pct(row['top3_frequency'], 1)}）"
        for _, row in leading.iterrows()
    )
    p(
        f"100轮分层Bootstrap的逐目标Top-3集合平均两两Jaccard为{fmt(mean_bootstrap_jaccard, 3)}，显示候选集合对啤酒样本重采样和相关变量替代较敏感。"
        f"跨50项目标汇总后，入选频率最高的三项为{lead_text}；即使跨目标宏平均频率不能代替某一属性的入选频率，"
        "全局频率不可解释为其普遍影响所有感官属性。风格调整TreeSHAP与独立ExtraTrees Bootstrap的Top-3平均Jaccard为"
        f"{fmt(sh_boot_mean, 3)}；四种方法配对的总体平均Jaccard为{fmt(mean_cross_jaccard, 3)}。"
        "岭回归方向和风格内Spearman提供了模型原理不同的核验，但整体重合有限，故结论采用候选排序与替代组表达，不以简单投票制造一致性。"
    )
    fig(
        16,
        "各目标中重采样稳定的候选化合物",
        "横轴是对应感官目标内100轮Bootstrap进入Top-3的频率；不同感官目标分别计算。",
        height=390,
    )
    fig(
        17,
        "不同感官目标间的候选替代模式",
        f"图中保留全部50项感官目标，列示宏平均入选频率最高的12种化合物；完整{candidate_count}种候选见逐目标结果表。颜色为该目标内重采样Top-3频率。",
        height=780,
    )
    fig(
        21,
        "Bootstrap候选入选频率的累积收敛",
        "曲线按已完成重采样轮数累计，体现计算预算下的重要候选频率变化；不构成统计置信区间。",
        height=390,
    )

    p(
        f"网络结构的训练折复核显示，三折训练子样本与全量描述网络的Spearman矩阵上三角相关平均为{fmt(net_means['rho_upper_triangle_correlation'], 3)}，"
        f"而社区划分ARI均值为{fmt(net_means['ari_vs_full_network'], 3)}、共归属Jaccard均值为{fmt(net_means['coassignment_jaccard_vs_full'], 3)}。"
        "因此变量间总体相关关系较稳定，社区边界仅呈中等复现，不能把全量网络的模块编号当作固定分类。"
        f"改变软阈值幂指数β时，β=4、6、8分别得到{int(beta.loc[beta.beta == 4, 'n_modules'].iloc[0])}、"
        f"{int(beta.loc[beta.beta == 6, 'n_modules'].iloc[0])}、{int(beta.loc[beta.beta == 8, 'n_modules'].iloc[0])}个社区；"
        "β=8时稀疏网络边数也明显下降，说明社区颗粒度受建网选择影响。网络仅用于共变描述和探索性解释分组，不代表化合物间因果作用；图22呈现此敏感性。"
    )
    fig(
        22,
        "软阈值选择对网络社区颗粒度的影响",
        "模块数和边数随β变化；本图是参数敏感性，不用于选择预测模型或证明某一社区为真实机制。",
        height=380,
    )

    h("4.6 计算规模与结果边界", 2)
    p(
        "本问题共完成450次CatBoost外层拟合（3种特征方案×50个目标×3折），并对50个目标各做100轮真实重训的ExtraTrees稳定性分析，"
        "每次40棵树，合计5000个Bootstrap模型；四个独立进程并行，每5轮写入检查点并保存抽样行号。"
        "最终保留450组外层结果；其中300个全字段模型复用，150个具体候选模型按修正后的217字段重训。"
        "累计记录活动时长约52.7分钟，包含早期已归档的150个候选拟合，不能视为从零运行最终方案的净耗时；"
        "检查点允许从已完成拟合继续计算或重绘图表，避免为编辑和复核重复训练模型。该配置在有限样本下将计算量控制在可复核范围，"
        "同时保留重复训练来估计入选频率；100轮仍是有限的算法重采样，"
        "不能替代外部啤酒样本或新的品评实验。相对丰度字段多数缺少可确认的浓度单位，阈值只在名称、量纲匹配的字段上作背景比较，"
        "不把阈值、模型响应或关联网络转写为配方干预效果。最终解释应优先报告目标OOF性能、候选入选频率、所属替代模块及来源，"
        "并将低可预测性或方法间不一致的属性明确降级为探索性发现。"
    )
