from pathlib import Path
import json, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
import q2_optimize_v3 as q

def pair_jaccard(a):
    inter = a.astype(np.int16) @ a.astype(np.int16).T
    sizes = a.sum(axis=1)
    union = sizes[:,None] + sizes[None,:] - inter
    iu = np.triu_indices(len(a), 1)
    return np.mean(np.divide(inter, union, out=np.ones_like(inter, dtype=float), where=union!=0)[iu])

def main():
    out=q.OUT
    x,y,styles,candidates,metadata,modules=q._load()
    with np.load(out/'bootstrap_evidence_v3.npz',allow_pickle=False) as z:
        a={k:z[k] for k in z.files}
    assert np.array_equal(a['replicates'],np.arange(200))
    for i in range(200):
        draw,oob=q._draw(styles,i)
        assert np.array_equal(draw,a['draws'][i])
        assert np.array_equal(np.flatnonzero(a['oob_mask'][i]),oob)
    cidx=np.array([x.columns.get_loc(c) for c in candidates]); m=a['mdi'][:,:,cidx]; sh=a['tree_shap'][:,:,cidx]; pm=a['permutation_mse_delta']
    rank=lambda v: np.argsort(np.argsort(-v,axis=2,kind='stable'),axis=2,kind='stable')+1
    mr,sr,pr=rank(m),rank(sh),rank(pm)
    score=(mr+sr+pr)/3
    fr=np.argsort(np.argsort(score,axis=2,kind='stable'),axis=2,kind='stable')+1
    evidence=pd.read_csv(out/'q2_feature_evidence.csv'); top=pd.read_csv(out/'q2_top3_consensus.csv'); stab=pd.read_csv(out/'q2_stability_by_target.csv'); perf=pd.read_csv(out/'q2_oob_target_performance.csv')
    assert len(evidence)==50*217 and len(top)==150 and len(stab)==50
    assert not evidence.duplicated(['target','feature']).any()
    module_ids=np.array([modules[c] for c in candidates]); module_rows=[]
    for ti,t in enumerate(y.columns):
        e=evidence[evidence.target==t].set_index('feature').loc[candidates]
        assert np.allclose(e.consensus_top3_frequency,(fr[:,ti]<=3).mean(axis=0))
        assert np.allclose(e.mdi_top3_frequency,(mr[:,ti]<=3).mean(axis=0))
        agreement=((mr[:,ti]<=11).astype(int)+(sr[:,ti]<=11).astype(int)+((pr[:,ti]<=11)&(pm[:,ti]>0)).astype(int)>=2).mean(axis=0)
        assert np.allclose(e.two_of_three_top11_frequency,agreement)
        assert np.all(e.consensus_frequency_wilson_low <= e.consensus_top3_frequency + 1e-12) and np.all(e.consensus_frequency_wilson_high + 1e-12 >= e.consensus_top3_frequency)
        expected=np.array(candidates)[np.argsort(fr[:,ti].mean(axis=0),kind='stable')[:3]]
        assert np.array_equal(top[top.target==t].sort_values('consensus_rank').feature.to_numpy(),expected)
        s=stab[stab.target==t].iloc[0]
        assert np.isclose(s.mdi_pairwise_jaccard,pair_jaccard(mr[:,ti]<=3))
        assert np.isclose(s.consensus_pairwise_jaccard,pair_jaccard(fr[:,ti]<=3))
        mods=sorted(set(module_ids)); picked=np.stack([(fr[:,ti, module_ids==mod]<=3).any(axis=1) for mod in mods],axis=1)
        module_rows.append({'target':t,'module_pairwise_jaccard':pair_jaccard(picked),'n_modules':len(mods)})
        mask=a['oob_mask']; count=mask.sum(axis=0); assert (count>0).all()
        pp=np.nansum(a['oob_prediction'][:,ti,:],axis=0)/count
        ss=np.nansum(a['style_baseline_prediction'][:,ti,:],axis=0)/count
        row=perf[perf.target==t].iloc[0]
        assert np.isclose(row.oob_ensemble_r2,r2_score(y.iloc[:,ti],pp),atol=1e-7)
        assert np.isclose(row.chemistry_incremental_skill,1-mean_squared_error(y.iloc[:,ti],pp)/mean_squared_error(y.iloc[:,ti],ss),atol=1e-7)
    pd.DataFrame(module_rows).to_csv(out/'q2_module_stability_by_target.csv',index=False)
    # Compare the preserved first 100 legacy model importances and exact draws.
    old=pd.read_csv(q.LEGACY/'q2_bootstrap_importance_long.csv',usecols=['bootstrap','target','feature','importance'])
    old=old[(old.bootstrap<100)&old.feature.isin(candidates)]
    assert len(old)==100*50*217
    expected=pd.MultiIndex.from_product([range(100),y.columns,candidates],names=['bootstrap','target','feature'])
    prev=old.set_index(['bootstrap','target','feature']).loc[expected].importance.to_numpy().reshape(100,50,217)
    maxdiff=float(np.max(np.abs(prev-m[:100])))
    assert maxdiff<1e-7
    old_rank=np.argsort(np.argsort(-prev,axis=2,kind="stable"),axis=2,kind="stable")+1
    assert np.array_equal(old_rank<=3,mr[:100]<=3)
    with np.load(q.LEGACY/'q2_bootstrap_indices.npz',allow_pickle=False) as z:
        assert all(np.array_equal(z[f'rep_{i:03d}'],a['draws'][i]) for i in range(100))
    summary=json.loads((out/'summary.json').read_text(encoding='utf-8'))
    assert summary['legacy_q2_bootstrap_unchanged']
    summary['calculation_runtime_seconds'] = json.loads((out/'initial_run_summary.json').read_text(encoding='utf-8'))['runtime_seconds']
    summary.update({'legacy_100_candidate_mdi_max_abs_diff':maxdiff,'legacy_100_draws_identical':True,'mean_module_pairwise_jaccard':float(pd.DataFrame(module_rows).module_pairwise_jaccard.mean()),'verification_status':'passed'})
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'verification.json').write_text(json.dumps({'status':'passed','checks':['all seeds and draw/oob identities','100 legacy draws and candidate importances','all candidate frequencies and final ranks','target-level pairwise jaccard','oob and incremental skill','150 target-candidate selections, 10850 evidence rows'], 'legacy_max_importance_difference':maxdiff},indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
