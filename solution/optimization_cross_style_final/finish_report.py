"""Finalize numerical JSON and research notes after independent verification."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).parent;OUT=HERE/'analysis'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def json_records(frame):return json.loads(frame.to_json(orient='records',double_precision=15))
def table(frame):
    text=['| '+' | '.join(map(str,frame.columns))+' |','| '+' | '.join(['---']*len(frame.columns))+' |']
    for _,row in frame.iterrows():
        vals=[f'{v:.4f}' if isinstance(v,(float,np.floating)) else str(v) for v in row]
        text.append('| '+' | '.join(vals)+' |')
    return '\n'.join(text)
def main():
    verify=json.loads((HERE/'review/results_verification.json').read_text());agg=json.loads((HERE/'review/aggregate_verification.json').read_text());assert verify['status']==agg['status']=='passed'
    summary=json.loads((OUT/'summary.json').read_text());comparison=pd.read_csv(OUT/'method_comparison.csv');per=pd.read_csv(OUT/'per_source_results.csv');overall=pd.read_csv(OUT/'macro_weighted_comparison.csv');consistency=pd.read_csv(OUT/'seed_consistency.csv');census=pd.read_csv(HERE/'preflight/style_census.csv');protocol=json.loads((HERE/'protocol_final.json').read_text())
    control=json.loads((HERE/'preflight/frozen_prior_controls.json').read_text());assert all(sha(r['path'])==r['sha256'] for r in control)
    label={'A_sparse_copula':'A 稀疏Copula','B_conditional_ot':'B 条件OT','C_legacy_sparse':'C 原三方向'}
    subsets=[]
    for (source,target,seed,method),g in per.groupby(['source','target','seed','method']):
        for subset,h in [('all_sources',g),('diacetyl_observed',g[~g.source_missing_diacetyl]),('four_defects_verified_nonfloor',g[g.four_defects_paired_unit_transform_verified]),('exclude_119',g[g.beer!=119])]:
            subsets.append(dict(source=source,target=target,seed=int(seed),method=method,subset=subset,n_sources=len(h),n_strict_nonzero=int(h.has_strict_nonzero.sum()),n_target_improving=int(h.has_target_improvement.sum()),n_B_supported=int(h.style_b_same_direction.sum()),mean_gain_all_sources=float(h.distance_gain.mean()) if len(h) else None,caveat='subset sensitivity fixed before endpoint evaluation; observations are not independent across styles or seeds'))
    subset=pd.DataFrame(subsets);subset.to_csv(OUT/'measurement_subset_sensitivity.csv',index=False)
    budget=[]
    for folder in ['smoke','smoke_sparse_A','smoke_exact_B','smoke_v2','results']:
        path=HERE/folder;rows=[]
        for p in path.rglob('metadata.json'):
            r=json.loads(p.read_text())
            if 'actual_q1_predict_rows' in r:rows.append(r)
        if rows:budget.append(dict(stage=folder,n_jobs=len(rows),Q1_search_rows=sum(r['actual_q1_predict_rows'] for r in rows),Q1_independent_replay_rows=verify['audit_q1_replay_rows_separate'] if folder=='results' else sum(r['actual_q1_predict_rows'] for r in rows),note='formal fixed comparison' if folder=='results' else 'development smoke before full freeze; retained separately'))
    pd.DataFrame(budget).to_csv(OUT/'complete_computation_ledger.csv',index=False)
    for name,f in [('method_comparison',comparison),('macro_weighted_comparison',overall),('per_source_results',per),('seed_consistency',consistency),('measurement_subset_sensitivity',subset)]:
        (OUT/(name+'.json')).write_text(json.dumps(json_records(f),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    anchor=comparison[comparison.source.eq('Pils/Lager')&comparison.target.eq('Tripel')].copy();anchor['方法']=anchor.method.map(label);anchor['种子']=anchor.seed;anchor['严格非零/11']=anchor.n_strict_nonzero;anchor['严格且目标改善/11']=anchor.n_target_improving;anchor['风格同向/11']=anchor.n_B_supported;anchor['全11平均距离改善']=anchor.mean_gain_all_sources;anchor['改善条件均值']=anchor.mean_gain_condition_on_success
    full=comparison.copy();full['风格对']=full.source+' → '+full.target;full['方法']=full.method.map(label);full['种子']=full.seed;full['分母']=full.n_sources;full['严格且目标改善']=full.n_target_improving;full['风格同向']=full.n_B_supported;full['全源平均距离改善']=full.mean_gain_all_sources
    metric_columns=['种子','方法','严格非零/11','严格且目标改善/11','风格同向/11','全11平均距离改善','改善条件均值']
    primary=overall[overall.scope.eq('three_primary_pairs')].copy();primary['方法']=primary.method.map(label);primary=primary.rename(columns={'seed':'种子','macro_target_rate':'三对宏平均目标改善率','source_weighted_target_rate':'源实例加权目标改善率','macro_B_rate':'三对宏平均风格同向率','macro_raw_gain':'三对宏平均距离改善','source_weighted_raw_gain':'源实例加权距离改善'})
    measured=subset[subset.source.eq('Pils/Lager')&subset.target.eq('Tripel')&subset.subset.eq('diacetyl_observed')].copy();measured['方法']=measured.method.map(label)
    text=f'''# Q3 跨风格最后一轮数值研究结论

## 结论与推荐

本轮已完成四个预先指定风格对、两随机种子、三方法，共258个源酒—方法—种子任务。正式搜索完整Q1评分154800行，包含每任务1个源锚点及599提案。独立核验重算全部154800候选的约束、距离、可信域与选点，另真实重放516行Q1，并独立复核汇总。原200项控制文件及Q1、原始附件均未改变。

建议保留 **A作为Pils/Lager→Tripel主问题的数学优化候选、C作为不可删除的简单统一基线，B作为条件高斯距离优化的专项对照**。不存在可跨所有风格、所有指标宣布胜出的算法。A在锚点风格对的严格目标改善覆盖和全源均值优于C且两个种子选中相同9款酒；C在Pils/Lager→Kriek的覆盖、风格同向支持及较小改动上更合适；B在Kriek→Tripel的距离收益较大，但密集修改和风格支持不足，Lambic→Tripel两种子均失败。

这些是同一批数据上反复开发后的探索性折外设计结果。严格可行是冻结预测器下的数值性质；没有独立酿造、实测化学或感官实验，因此不报告“真实风味成功”。当前继续暂停论文、PDF、Word、正式图件及支撑包定稿。

## 1. 真实样本与工程准入

{table(census[census['style'].isin(['Pils/Lager','Tripel','Kriek','Lambic'])][['style','n','complete_chemical_spectra','complete_fraction','missing_cells']])}

原1.csv按唯一beer对齐后的250×231输入、缺失位置和风格与canonical数组一致。四对均满足预定全体风格≥10、每折训练源/目标≥5的工程门槛。目标Tripel每折18–19款，目标Kriek仅6–7款；收缩协方差允许计算，但不能据此保证小样本分布或分类器可靠。全研究涉及32款唯一源酒；每种种子有43个“源酒×风格对”实例，三主对为32实例/21款唯一酒。258不是独立样本数，两个种子也不是新增酒。

## 2. 锚点：Pils/Lager → Tripel

{table(anchor[metric_columns])}

A的两个种子严格目标改善均为9/11，且9款完全相同；风格审计同向分别5/11、6/11。C为3/11、4/11。A全11款平均距离改善为0.7089、0.8483，C为0.2073、0.1720。B覆盖仅4/11，但其全源平均距离收益1.5125、1.3321更大，说明覆盖与收益大小并不等价。

去除两款源二乙酰缺失酒后，A仍在9款观测子集中均为7/9，平均距离改善0.6273、0.6189；C均2/9，均值0.0501、0.0534。该子集只是“二乙酰源值有观测”，4VG仍可能为零替代码，不能称全部四缺陷实测安全。

必须保留幅度敏感性：对既定端点不重新挑选，要求每个字段改动≤3个训练稳健尺度时，A仅剩1/11、0/11，C剩2/11、4/11。这不是在更严约束下重新优化的最优结果，却表明A的优势依赖较大改动。训练尺度为max(IQR,0.1SD)，不是标准差单位；未知量纲字段不能直接换算成物理加料量。

## 3. 全部风格对与失败结果

{table(full[['风格对','种子','方法','分母','严格且目标改善','风格同向','全源平均距离改善']])}

改变源风格后没有普遍变容易：固定Tripel，A由Pils/Lager的9/11降至Kriek的4/10、2/10及Lambic的1/11、2/11。B在Kriek方向为3/10、5/10且均值大，但Lambic两次均0/11。固定源风格改目标为Kriek，C为7/11、5/11，风格同向6/11、5/11，优于A、B的覆盖。Kriek小目标训练样本造成的分布估计不确定性仍须保留。

## 4. 公平算法对照与求解器

A在64个预定输入支撑字段中作潜空间提案，使用平滑L0、L1及位移惩罚，并在潜空间做小变化截断；最终派生重建可改变额外字段，不能将64解释为总分子数的硬上限。SLSQP与Powell优化同一个平滑潜目标，均未调用Q1。86个源酒—种子场景中两者均收敛，SLSQP的目标略低但最大差仅约3.92e-8，平均函数调用约133.7对703.0；没有证据证明Powell改善了最终严格设计。两者都不是对树预测器直接求导。

B用训练内收缩Gaussian OT，条件集合包含固定/派生坐标以及超过源化学上限的活动坐标，使用Cholesky/Schur补和已声明的数值特征值地板。A/B均采用源锚定的分位差提案，避免ECDF非精确反演带来假修改；这不是精确分布推送。C沿用历史三锚/稀疏掩码提案。三法的4化学+10感官代理、内标/不可调、派生残差、移动门槛及可信域完全共用。

最终端点只按已锁定严格可行集中的目标距离、位移及ID排序；没有用风格审计结果反复挑点。三方法均未使用风格分类器引导设计。RBF-SVM仅在端点冻结后评估，模型族和外折此前已见，因此是独立于本轮候选选择的审计，不是新盲测。

## 5. 难度的证据

训练10-PC空间收缩Gaussian W2均值，Pils/Lager→Tripel约9.97、Kriek→Tripel14.01、Lambic→Tripel12.41、Pils/Lager→Kriek13.95。距离较近的锚点仍有风险约束瓶颈，而Lambic相较Kriek距离较近却更难，不能用单一分布距离解释可行率。

第一种子中，在已采样的“向目标前进、移动达标、通过可信域”候选里，Pils/Lager→Tripel的4VG上界上升占66.2%，均值上升占63.7%；Lambic→Tripel对应约80.7%、76.3%。Kriek→Tripel二乙酰均值约74.5%上升。分母是搜索候选，具有相关性，不是独立重复的概率估计，更不是全局不可行证明。原生提案与公共修复前后几何都保留，避免把公共修复贡献归给某一算法。

源酒Q1折外误差也不能忽略：锚点五缺陷源评分MAE分别约4VG0.194、二乙酰0.349、DMS0.511、stale_hops0.318、t2n0.416；源t2n上界覆盖8/11。它们只描述已测源酒，不能量化设计后新酒的真实误差，也不能单独断言失败由模型误差造成。

全258任务选出82个非零端点，风格审计同向60个、跨分类边界6个；这些都是重复任务计数。全部端点在风格模型的目标训练拟合得分百分位为0。训练内得分带有拟合乐观性，不能把其分位当作独立分布判定；但结合方向支持不足，距离下降显然不能等同于充分进入目标风格。没有设计后实测结果。

## 6. 跨风格宏平均与加权平均

{table(primary[['种子','方法','三对宏平均目标改善率','源实例加权目标改善率','三对宏平均风格同向率','三对宏平均距离改善','源实例加权距离改善']])}

宏平均每风格对等权，实例加权按各风格对全部源酒数加权；每个失败源gain=0。另含Lambic的四对汇总已独立保存。不同目标的原始Mahalanobis距离量纲依赖各自收缩分布，同时输出相对源距离改善，避免把原始宏平均解读为统一感官效应量。没有计算把复用源酒或种子当独立样本的显著性结论。

## 7. 风险标记、工程异常与可复现性

二乙酰缺失、4VG源零码和逐值单位变换未核实均逐酒保留。全任务24例涉及源缺陷测量缺失；它们相对折内填充值满足代理约束，不是实测安全。非零端点最大单字段变化中位约6.34个训练稳健尺度、最大64.60；PCA/近邻/收缩马氏可信域通过并不足以保证231维逐字段或实际酿造可行。

正式搜索在258任务结果写完后运行器收尾停滞；保留stdout/stderr与进程证据，从已有结果恢复manifest，再运行冻结事后审计，恢复过程Q1新增0。原总墙钟耗时未可靠记录，标null；逐任务耗时、恢复耗时及调用账本可查。独立核验时出现3条joblib worker停止警告，来源未确定，最终断言均通过。不得把恢复批次表述成全程无异常完成。

实际模型重放覆盖正式任务的516行锚点/端点；全部154800候选的约束重算使用保存的Q1输出。搜索调用计数由冻结程序内部记录，无系统级独立调用追踪。开发smoke与其独立重放单独列账，不隐入正式600行预算。

## 8. 结果入口与下一步

逐酒结果：analysis/per_source_results.csv与.json；24单元对照：analysis/method_comparison.csv与.json；宏/加权：analysis/macro_weighted_comparison.csv；种子一致性：analysis/seed_consistency.csv；缺失观测敏感性：analysis/measurement_subset_sensitivity.csv；活动约束与修复贡献：analysis/active_constraints.csv、native_vs_shared_repair.csv；数据与逐值证据：preflight/；正式独立核验：review/results_verification.json、aggregate_verification.json。

本轮足以支持“方法效果依风格对与目标口径而变、锚点A获得更稳定的数值改善、较高可行率与风格支持不必同步”的探索性结论。它不支持A/B普遍取代C、所有单分子机制已识别、物理剂量可直接实施或真正独立最终验证。待用户审核后，才决定哪些数学端点和对照进入论文；不自动进入材料定稿。
'''
    (HERE/'RESEARCH_CONCLUSIONS.md').write_text(text,encoding='utf-8')
    summary.update(status='verified',independent_candidate_verification='review/results_verification.json',independent_aggregate_verification='review/aggregate_verification.json',formal_Q1_search_rows=154800,formal_independent_Q1_replay_rows=516,workflow_smoke_budget_separate=budget,full_wall_time_seconds=None,completion_status='complete_recovered',protocol_sha256=sha(HERE/'protocol_final.json'))
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    hashes=[]
    for p in [*OUT.glob('*.csv'),*OUT.glob('*.json'),HERE/'RESEARCH_CONCLUSIONS.md',HERE/'SPEC.md',HERE/'protocol_final.json',HERE/'analyze_results.py',Path(__file__)]:
        if p.name!='final_numeric_hashes.json':hashes.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
    (HERE/'final_numeric_hashes.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'verified_numeric_research_complete','jobs':len(per),'unique_beers':int(per.beer.nunique()),'formal_Q1_rows':154800,'audit_Q1_rows':516,'research_notes':str(HERE/'RESEARCH_CONCLUSIONS.md'),'paper_generation':'paused_pending_user_review'},indent=2))
if __name__=='__main__':main()
