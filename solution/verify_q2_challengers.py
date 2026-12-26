"""Independent set/frequency/heldout-reliance replay for numerical challengers."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
import q2_cluster_mcr_challenger as css
ROOT=Path(__file__).parent;OUT=css.OUT;checks=[]
xx,yy,styles,eligible,_,_=css.source._load();names=list(xx.columns);ci=np.array([names.index(c) for c in eligible]);chem=np.array([i for i,c in enumerate(names) if not c.startswith('style_')]);local=np.array([list(chem).index(i) for i in ci]);tids=[list(yy.columns).index(t) for t in css.TARGETS];splits=np.load(ROOT/'artifacts/splits.npz')

for scope in range(4):
    expected=np.arange(250) if scope==0 else splits[f'train_{scope-1}']
    for ti in tids:
        with np.load(OUT/f'css_scope{scope}_target{ti}.npz') as z:
            assert np.array_equal(z['scope_rows'],expected);membership=z['half_membership'];h=len(expected)//2
            assert (membership.sum(axis=1)==h).all() and not np.any(membership[0::2]&membership[1::2])
            assert np.isin(np.flatnonzero(membership.any(axis=0)),np.arange(len(expected))).all()
            assert np.allclose(z['entity'].mean(axis=0),z['pi'])
            computed=np.column_stack([z['entity'][:,z['labels']==k].any(axis=1) for k in range(z['labels'].max()+1)])
            assert np.array_equal(computed,z['cluster']) and np.allclose(computed.mean(axis=0),z['theta'])
            assert z['entity'].sum(axis=1).max()<=css.Q
            assert len(set(z['sparse']))==3 and np.allclose(z['weighted'].sum(axis=0),1) and np.all(z['weighted']>=0)
            assert np.allclose(z['sparse_original_weights'].sum(axis=0),1)
            for j,k in enumerate(z['selected_clusters']):
                members=np.flatnonzero(z['labels']==k);mx=z['pi'][members].max();best=members[z['pi'][members]==mx]
                assert z['sparse'][j]==best[0] and z['sparse_ties'][j]==len(best)
    checks.append(f'scope_{scope}_all8_CSS_OR_frequencies_complementary_halves_weights')

for key in ['sparse','direct','cluster_cover']:
    masks=[]
    for rep in range(css.R):
        with np.load(OUT/f'perturb_{rep:02}.npz') as z:
            assert len(z['rows'])==200 and len(set(z['rows']))==200
            if key=='cluster_cover':masks.append(z[key])
            else:
                temp=np.zeros((8,217),bool)
                for ti,selected in enumerate(z[key]):temp[ti,selected]=True
                masks.append(temp)
    mask=np.array(masks);stored=pd.read_csv(OUT/'complete_algorithm_stability.csv')
    for ti,t in enumerate(css.TARGETS):
        m=mask[:,ti,:];p=m.mean(axis=0);average=m.sum(axis=1).mean();phi=1-((css.R/(css.R-1))*p*(1-p)).mean()/((average/217)*(1-average/217))
        pairs=[len(set(np.flatnonzero(a))&set(np.flatnonzero(b)))/len(set(np.flatnonzero(a))|set(np.flatnonzero(b))) for i,a in enumerate(m) for b in m[i+1:]];row=stored[(stored.method==key)&(stored.target==t)].iloc[0]
        assert abs(row.nogueira-phi)<1e-12 and abs(row.jaccard-np.mean(pairs))<1e-12
checks.append('complete_algorithm20_perturbations_independent_set_J_and_Nogueira')
pred=pd.read_csv(OUT/'outer_predictions.csv');metrics=pd.read_csv(OUT/'outer_metrics.csv')
for (target,method,adj),g in pred.groupby(['target','method','adjustment']):
    assert len(g)==250 and not g.row.duplicated().any()
    for fold,fg in g.groupby('fold'):assert set(fg.row)==set(splits[f'test_{fold}'])
    row=metrics[(metrics.target==target)&(metrics.method==method)&(metrics.adjustment==adj)].iloc[0];mse=np.mean((g.predicted-g.observed)**2);base=np.mean((g.style_baseline-g.observed)**2)
    assert abs(row.mse-mse)<1e-12 and abs(row.incremental_skill-(1-mse/base))<1e-12
checks.append('all96_CSS_outer_prediction_series_coverage_metrics')

MCR=OUT/'rashomon';ranges=pd.read_csv(MCR/'reliance_ranges.csv');quality=[];checks_mcr=[]
for f in range(3):
    for ti,target in zip(tids,css.TARGETS):
        with np.load(MCR/f'fold{f}_target{ti}.npz') as z:
            train,test=z['train_rows'],z['test_rows'];assert not set(train)&set(test);assert set(test)==set(splits[f'test_{f}'])
            inner=json.loads((MCR/f'fold{f}_target{ti}_train_splits.json').read_text());seen=[]
            for fold in inner:
                assert not set(fold['train'])&set(fold['validation']);assert set(fold['train'])|set(fold['validation'])==set(train);seen+=fold['validation']
            assert len(seen)==len(set(seen))==len(train)
            weights=z['weights'];assert weights.shape==(51,6) and np.allclose(weights.sum(axis=1),1) and (weights>=0).all()
            losses=np.mean((z['inner_predictions']@weights.T-yy.iloc[train,ti].to_numpy()[:,None])**2,axis=0)
            assert np.allclose(losses,z['cv_losses'],atol=1e-12)
            original=np.mean((z['predictions']-yy.iloc[test,ti].to_numpy()[:,None])**2,axis=0);assert np.allclose(original,z['original_loss'],atol=1e-12)
            perm=z['permutations'];assert not np.any(perm==np.arange(len(test)))
            for ei,eps in enumerate([.01,.05,.10]):
                member=losses<=(1+eps)*losses.min()+1e-12;assert np.array_equal(member,z['members'][ei]);assert member.any()
                for j,c in enumerate(z['panel']):
                    for unit,key,delta in [('molecule','ratio','delta_mse'),('cluster_block','block_ratio','block_delta_mse')]:
                        rr=ranges[(ranges.fold==f)&(ranges.target==target)&(ranges.feature==eligible[c])&ranges.unit.eq(unit)&(ranges.epsilon==eps)].iloc[0]
                        vals=z[key][j,member];ds=z[delta][j,member];assert abs(rr.mr_min-vals.min())<1e-10 and abs(rr.mr_max-vals.max())<1e-10 and bool(rr.mixed_sign)==bool(ds.min()<=0<ds.max())
                if eps==.05:
                    normal=original[member];observed=yy.iloc[test,ti].to_numpy();baseline=np.mean((observed-yy.iloc[train,ti].mean())**2)
                    quality.append(dict(fold=f,target=target,n_nearoptimal=int(member.sum()),outer_mse_min=float(normal.min()),outer_mse_max=float(normal.max()),test_mse_max_min_ratio=float(normal.max()/normal.min()),outer_training_mean_baseline_mse=float(baseline),nearoptimal_models_beating_train_mean=int((normal<baseline).sum()),validation_equivalence_is_not_test_equivalence=True))
            # Reproduce one molecule and one group block for ALL6 saved bases
            # per target/fold: actual model predictions, not cached MR arithmetic.
            bases=joblib.load(MCR/f'fold{f}_target{ti}_bases.joblib');aa,bb=css.normal_scores(xx.iloc[train,chem].to_numpy(),xx.iloc[test,chem].to_numpy())
            pred_now=np.stack([m.predict(bb) for m in bases],axis=1)@weights.T;assert np.allclose(pred_now,z['predictions'],atol=1e-10)
            c=int(z['panel'][0])
            for kind,key in [('molecule','ratio'),('block','block_ratio')]:
                columns=np.array([local[c]]) if kind=='molecule' else local[np.flatnonzero(z['labels']==z['labels'][c])]
                altered=np.repeat(bb[None,:,:],20,axis=0)
                for r in range(20):altered[r][:,columns]=bb[perm[r]][:,columns]
                p=np.stack([m.predict(altered.reshape(-1,bb.shape[1])) for m in bases],axis=1)@weights.T;loss=((p.reshape(20,len(test),51)-yy.iloc[test,ti].to_numpy()[None,:,None])**2).mean(axis=(0,1));assert np.allclose(loss/np.maximum(original,1e-12),z[key][0],atol=1e-9)
        checks_mcr.append(f'fold{f}_target{ti}_actual_model_prediction_permutation_replay')
pd.DataFrame(quality).to_csv(MCR/'heldout_model_quality.csv',index=False)
checks_mcr.append('all24_train_only_memberships_and_all_reliance_ranges_recomputed')
manifest=json.loads((ROOT/'optimization_v3/verification/q1_frozen_manifest.json').read_text());assert all(css.sha(ROOT/e['file'])==e['sha256'] for e in manifest)
for folder,items in [(OUT,checks),(MCR,checks_mcr)]:
    verification={'status':'passed','checks':items,'q1_frozen_hashes_verified':len(manifest),'verification_script_sha256':css.sha(__file__),'canonical_data_sha256':css.sha(ROOT/'artifacts/data_bundle.npz'),'splits_sha256':css.sha(ROOT/'artifacts/splits.npz')};(folder/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8');summary=json.loads((folder/'summary.json').read_text());summary['status']='verified';summary['verification_file']='verification.json';(folder/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps({'CSS':'passed','Rashomon':'passed','q1_hashes':len(manifest),'CSS_checks':len(checks),'MCR_checks':len(checks_mcr)},indent=2))
