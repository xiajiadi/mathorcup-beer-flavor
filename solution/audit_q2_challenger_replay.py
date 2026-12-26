"""Bounded actual-fit replay, tie disclosure, and deduplicated block audit."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
import q2_cluster_mcr_challenger as css

ROOT=Path(__file__).parent;OUT=css.OUT
xx,yy,style,eligible,_,_=css.source._load();names=list(xx.columns);ci=np.array([names.index(c) for c in eligible]);chem=np.array([i for i,c in enumerate(names) if not c.startswith('style_')]);si=np.array([i for i,c in enumerate(names) if c.startswith('style_')]);X=xx.to_numpy(float);Y=yy.to_numpy(float);tids=[list(yy.columns).index(t) for t in css.TARGETS];splits=np.load(ROOT/'artifacts/splits.npz');disclosure=[]
for scope in range(4):
    for ti,target in zip(tids,css.TARGETS):
        with np.load(OUT/f'css_scope{scope}_target{ti}.npz') as z:
            theta=z['theta'];pi=z['pi'];cut=np.sort(theta)[-3];selected=z['selected_clusters'];strict=np.where(theta>cut)[0];ties=np.where(theta==cut)[0];simple_cut=np.sort(pi)[-3];simple_ties=np.where(pi==simple_cut)[0];simple_above=np.where(pi>simple_cut)[0]
            disclosure.append(dict(scope=scope,target=target,cluster_frequency_cutoff=float(cut),clusters_above_cutoff=len(strict),clusters_tied_at_cutoff=len(ties),cluster_boundary_ambiguous=bool(len(strict)+len(ties)>3),selected_cluster_ids=json.dumps(selected.tolist()),all_cluster_ids_at_cutoff=json.dumps(ties.tolist()),all_entities_in_cutoff_tie=json.dumps([eligible[j] for j in range(217) if z['labels'][j] in ties]),direct_frequency_cutoff=float(simple_cut),direct_above_cutoff=len(simple_above),direct_tied_at_cutoff=len(simple_ties),direct_boundary_ambiguous=bool(len(simple_above)+len(simple_ties)>3)))
pd.DataFrame(disclosure).to_csv(OUT/'top3_cutoff_ties.csv',index=False)

# Replay a full CSS cache and training-only alpha; retain checks as scoped proof.
ti=tids[0];rows=splits['train_0'];a=X[rows][:,ci];labs=css.clusters(css.normal_scores(a,a)[0]);alpha=css.alpha_train(a,Y[rows,ti]);r=css.css(a,Y[rows,ti],labs,alpha,css.SEED+10000+ti*100)
with np.load(OUT/f'css_scope1_target{ti}.npz') as z:
    assert np.array_equal(labs,z['labels']) and alpha==z['alpha']
    for key in ['entity','cluster','half_membership','pi','theta','selected_clusters','sparse','weighted','sparse_original_weights','direct']:assert np.allclose(r[key],z[key],atol=1e-12)

pred=pd.read_csv(OUT/'outer_predictions.csv');test=splits['test_0'];ac,bc=css.normal_scores(X[rows][:,chem],X[test][:,chem]);aa=ac[:,[list(chem).index(i) for i in ci]];bb=bc[:,[list(chem).index(i) for i in ci]]
designs={'css_sparse3':(aa[:,r['sparse']],bb[:,r['sparse']]),'SS_direct3':(aa[:,r['direct']],bb[:,r['direct']]),'css_weighted3clusters':(aa@r['weighted'],bb@r['weighted']),'css_original_sparse_ties':(aa@r['sparse_original_weights'],bb@r['sparse_original_weights']),'full217':(aa,bb),'full231':(ac,bc)}
maxerr=0
for method,(a,b) in designs.items():
    for adjust in (False,True):
        tr=np.c_[a,X[rows][:,si]] if adjust else a;te=np.c_[b,X[test][:,si]] if adjust else b
        model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,random_state=css.SEED+ti,n_jobs=1).fit(tr,Y[rows,ti]);p=model.predict(te)
        stored=pred[(pred.fold==0)&pred.target.eq(css.TARGETS[0])&pred.method.eq(method)&pred.adjustment.eq('plus_style' if adjust else 'chemical_only')];err=float(np.max(np.abs(p-stored.predicted.to_numpy())));assert err<1e-12;maxerr=max(maxerr,err)

# Original protocol did not retain wall time across the corrected aggregation
# restart; disclose that limitation rather than replacing it with a projection.
snap=OUT/'code_snapshots/css_before_summary_index_fix.py';event={'original_code_sha256':css.sha(snap),'aggregation_code_sha256':css.sha(css.__file__),'failure':'postprocessing target name was looked up in integer target-index list; scientific caches had completed before error','repair':'use fixed TARGETS name ordering only; all32 CSS caches and20 perturbation caches reused, no scientific fits repeated during aggregation','runtime_caveat':'summary runtime is resumed aggregation/refit invocation; full initial wall time not retained, do not report it as total CSS cost','canonical_data_sha256':css.sha(ROOT/'artifacts/data_bundle.npz'),'splits_sha256':css.sha(ROOT/'artifacts/splits.npz')};(OUT/'execution_provenance.json').write_text(json.dumps(event,indent=2),encoding='utf-8')

MCR=OUT/'rashomon';df=pd.read_csv(MCR/'reliance_ranges.csv');df['cluster_id']=-1
for f in range(3):
    labels=np.load(OUT/f'clusters_scope{f+1}.npz')['labels'];ids={eligible[j]:int(labels[j]) for j in range(217)};df.loc[df.fold==f,'cluster_id']=df.loc[df.fold==f,'feature'].map(ids)
blocks=df[df.unit.eq('cluster_block')].drop_duplicates(['fold','target','epsilon','cluster_id']);blocks.to_csv(MCR/'unique_block_reliance_ranges.csv',index=False)
perms=[]
for f in range(3):
    with np.load(MCR/f'permutations_fold{f}.npz') as z:perms.append(dict(fold=f,n_mc_shifts=len(z['permutations']),n_unique_shifts=len(np.unique(z['permutations'],axis=0)),note='Monte Carlo computational repeats, no independent-replication inference'))
pd.DataFrame(perms).to_csv(MCR/'monte_carlo_permutation_duplicates.csv',index=False)
summary={'status':'passed','actual_css_cache_replayed':f'scope1_target{ti}','full_training_local_cluster_and_alpha_replayed':True,'css_actual_outer_forest_replays':12,'css_replay_target':css.TARGETS[0],'css_replay_fold':0,'max_prediction_difference':maxerr,'all32_css_boundary_ties_disclosed':True,'css_cluster_boundary_ambiguous':int(pd.DataFrame(disclosure).cluster_boundary_ambiguous.sum()),'direct_boundary_ambiguous':int(pd.DataFrame(disclosure).direct_boundary_ambiguous.sum()),'main_MCR_unique_blocks':len(blocks[blocks.epsilon==.05]),'script_sha256':css.sha(__file__),'limit':'actual CSS fit replay scoped to one target/fold; full all96 metric/coverage checks in verification.json; no inference that all models/pipelines have independent replication'}
(OUT/'fit_replay_and_disclosure.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
