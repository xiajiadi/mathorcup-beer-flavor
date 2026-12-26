"""Independent replay of released Q3 endpoints against frozen models and folds."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import joblib
from scipy.stats import norm
import q3
from data import load_data, ARTIFACTS

OUT=Path(__file__).resolve().parent/'optimization_v3'/'q3'
ROOT=Path(__file__).resolve().parent
TOL=1e-8

def main():
 d=load_data(); X=d['X_raw']; styles=d['styles'].astype(str); names=d['feature_names'].astype(str); targets=d['target_names'].astype(str)
 ends=pd.read_csv(OUT/('q3v4_semantic_max_endpoints.csv' if SEMANTIC_MAX else ('q3v4_semantic_endpoints.csv' if SEMANTIC else 'q3v3_endpoints.csv'))); cand=pd.read_csv(OUT/'q3v3_candidates.csv'); spectra=np.load(OUT/'q3v3_candidate_spectra.npz')['candidate_spectra']; splits=np.load(ARTIFACTS/'splits.npz'); checks=[]; errors=[]
 manifest=json.loads((ROOT/'optimization_v3/verification/q1_frozen_manifest.json').read_text(encoding='utf-8'))
 for v in manifest:
  p=ROOT/v['file']; h=hashlib.sha256(p.read_bytes()).hexdigest()
  if h!=v['sha256']: errors.append('frozen hash mismatch: '+str(p))
 for (scope,fold),grp in ends.groupby(['scope','fold']):
  tr=np.arange(len(X)) if fold==-1 else splits[f'train_{fold}']; train,med=q3._fit_imputer(X[tr]); pred=joblib.load(ARTIFACTS/('q1_predictor.joblib' if fold==-1 else f'q1_outer{fold}.joblib'))
  internal=np.array(q3._role_indices(names,'internal_standard'),int); transfer=np.array([j for j in range(len(names)) if j not in set(internal)],int)
  xref=train[:,transfer]; zref=q3._empirical_to_gaussian(xref,xref); sty=styles[tr]; _,params=q3._gaussian_ot_anchor(zref[sty==q3.SOURCE_STYLE],zref[sty==q3.TARGET_STYLE],zref,q3.OUTER_TRANSFER_KAPPA)
  _,all_derived=q3._derived_spec(names)
  if fold==-1: derived=joblib.load(ARTIFACTS/'q3_derived_models.joblib')
  else:
   sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv'); sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction]; choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str))); derived=q3._fit_selected_derived(train,names,sorted(set(all_derived+internal.tolist())),choice)
  scale=q3._training_scale(train)
  for _,r in grp.iterrows():
   gi=int(r.source_row_index); src=np.where(np.isfinite(X[gi]),X[gi],med); out=r[names].to_numpy(float)
   def record(kind,label,value,passed,source_missing=False):
    checks.append(dict(scope=scope,fold=fold,beer=int(r.beer),method=r.method,kind=kind,item=label,value=float(value),passed=bool(passed),source_missing=bool(source_missing)))
    if not passed: errors.append(f'{scope}/{fold}/{r.beer}/{r.method}/{kind}/{label}: {value}')
   record('integrity','source_index_and_fold',0 if (int(d['beers'][gi])==int(r.beer) and styles[gi]==q3.SOURCE_STYLE and (fold==-1 or gi in splits[f'test_{fold}']) and (fold==-1 or gi not in tr)) else 1, int(d['beers'][gi])==int(r.beer) and styles[gi]==q3.SOURCE_STYLE and (fold==-1 or gi in splits[f'test_{fold}']) and (fold==-1 or gi not in tr))
   record('integrity','source_replay',np.max(np.abs(src-r[['source_'+n for n in names]].to_numpy(float))),np.max(np.abs(src-r[['source_'+n for n in names]].to_numpy(float)))<=TOL)
   for defect in q3.DEFECTS:
    j=q3._find_feature(names,defect); delta=out[j]-src[j]; record('chemical',defect,delta,delta<=TOL,not np.isfinite(X[gi,j]))
   raw0,up0,ia=q3._prediction_guard(pred,src[None,:]); raw1,up1,ib=q3._prediction_guard(pred,out[None,:])
   for j,t in enumerate(targets):
    record('profile_raw',t,abs(raw1[0,j]-float(r['after_raw_'+t])),abs(raw1[0,j]-float(r['after_raw_'+t]))<=TOL)
    record('profile_upper',t,abs(up1[0,j]-float(r['after_upper_'+t])),abs(up1[0,j]-float(r['after_upper_'+t]))<=TOL)
    if t.lower() in {x.lower() for x in q3.SENSORY_DEFECTS}:
     for kind,val in [('raw',raw1[0,j]-raw0[0,j]),('upper',up1[0,j]-up0[0,j])]: record('sensory_'+kind,t,val,val<=TOL)
   record('internal','maximum',np.max(np.abs(out[internal]-src[internal])),np.max(np.abs(out[internal]-src[internal]))<=TOL)
   fitout=q3._apply_selected_derived(out[None,:],derived); fitsrc=q3._apply_selected_derived(src[None,:],derived)
   for j in derived:
    resid=(out[j]-fitout[0,j])-(src[j]-fitsrc[0,j]);record('derived_residual',names[j],abs(resid),abs(resid)<=TOL)
   movement=np.mean(np.abs(out-src)/scale); zo=q3._empirical_to_gaussian(np.vstack([src[transfer],out[transfer]]),xref); dist=q3._latent_target_distance(zo,params['mu_target'],params['cov_target']); gain=dist[0]-dist[1]
   is_success=bool(r.strict_nonzero)
   record('movement','mean_scaled',movement,(movement>=.01-TOL) if is_success else movement<=TOL)
   record('target_distance','gain',gain,(gain>TOL) if is_success else abs(gain)<=TOL)
   sub=cand[(cand.scope==scope)&(cand.fold==fold)&(cand.beer==r.beer)&(cand.method==r.method)]
   record('budget','candidate_count',len(sub),len(sub)==600 and sub.candidate_id.nunique()==600)
   eligible=sub[sub.strict_feasible & (sub.optimizer_logit_gain>=-TOL)] if SEMANTIC else sub[sub.strict_feasible]
   record('selection','feasibility',len(eligible),is_success==bool(len(eligible)))
   if is_success:
    chosen=sub[sub.candidate_id==int(r.selected_candidate_id)]; record('selection','candidate_id',len(chosen),len(chosen)==1 and bool(chosen.iloc[0].strict_feasible))
    if len(chosen)==1:
     err=np.max(np.abs(out-spectra[chosen.index[0]])); record('selection','candidate_spectrum',err,err<=TOL)
     eligible=eligible.sort_values(['optimizer_logit_after','candidate_target_mahalanobis','candidate_id'],ascending=[False,True,True]) if SEMANTIC_MAX else (eligible.sort_values(['candidate_target_mahalanobis','optimizer_logit_gain','candidate_id'],ascending=[True,False,True]) if SEMANTIC else eligible.sort_values(['candidate_target_mahalanobis','movement_mean_abs_training_scale','candidate_id'],ascending=[True,False,True])); record('selection','best_feasible',int(r.selected_candidate_id),int(r.selected_candidate_id)==int(eligible.iloc[0].candidate_id))
 pd.DataFrame(checks).to_csv(OUT/('q3v4_semantic_max_constraints.csv' if SEMANTIC_MAX else ('q3v4_semantic_constraints.csv' if SEMANTIC else 'q3v4_independent_constraints.csv')),index=False)
 if SEMANTIC or SEMANTIC_MAX:
  report={'status':'passed' if not errors else 'failed','n_endpoints':len(ends),'n_checks':len(checks),'errors':errors,'frozen_manifest_verified':True}
  (OUT/('verification_semantic_max.json' if SEMANTIC_MAX else 'verification_semantic.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2))
  if errors: raise SystemExit(1)
  return
 # Prefix curves and epsilon sensitivity are source-level analyses. epsilon > 0
 # never changes strict feasibility or the primary reported endpoint.
 prefix=[]; sensitivity=[]; ablation=[]
 for (scope,method),group in cand.groupby(['scope','method']):
  for budget in [32,64,128,256,512,600]:
   g=group[group.evaluation_order<budget]; by=g.groupby('beer').strict_feasible.any(); prefix.append(dict(scope=scope,method=method,budget=budget,n_sources=len(by),n_success=int(by.sum()),success_rate=float(by.mean())))
  delta_cols=[x for x in group if x.startswith('raw_delta_') or x.startswith('upper_delta_')]
  for epsilon in [0.,.001,.005,.01,.02,.05]:
   allowed=(group[delta_cols].max(axis=1)<=epsilon+TOL)&group.chemical_pass&(group.internal_standard_max_abs_change<=TOL)&(group.movement_mean_abs_training_scale>=.01)&(group.target_distance_reduction>TOL)
   by=allowed.groupby(group.beer).any();sensitivity.append(dict(scope=scope,method=method,epsilon=epsilon,n_sources=len(by),n_success=int(by.sum()),success_rate=float(by.mean()),interpretation='strict' if epsilon==0 else 'sensitivity_only'))
  if method in ('signed_module_sobol_v3','source_module_lp_exploratory','coordinate_cone_exploratory','neighbor_module_v4','semantic_coordinate_cone_v4'):
   md=group.metadata_json.map(json.loads); repair=md.map(lambda x:x.get('phase',x.get('repair_type','sobol')))
   for typ in sorted(repair.unique()):
    by=group[repair==typ].groupby('beer').strict_feasible.any();ablation.append(dict(scope=scope,method=method,subset=typ,n_sources=len(by),n_success=int(by.sum()),note='descriptive subset; unequal budget'))
 pd.DataFrame(prefix).to_csv(OUT/'q3v3_prefix_budget.csv',index=False)
 pd.DataFrame(sensitivity).to_csv(OUT/'q3v3_epsilon_sensitivity.csv',index=False)
 pd.DataFrame(ablation).to_csv(OUT/'q3v3_subset_ablation.csv',index=False)
 summary=[]
 for (scope,method),group in ends.groupby(['scope','method']):
  n=len(group); k=int(group.strict_nonzero.sum()); z=norm.ppf(.975); phat=k/n; den=1+z*z/n; center=(phat+z*z/(2*n))/den; margin=z*np.sqrt(phat*(1-phat)/n+z*z/(4*n*n))/den
  summary.append(dict(scope=scope,method=method,n_sources=n,n_success=k,success_rate=phat,wilson_low=center-margin,wilson_high=center+margin,mean_distance_gain=group.distance_gain.mean()))
 pd.DataFrame(summary).to_csv(OUT/'q3v3_source_wilson.csv',index=False)
 expected=3 if len(ends)==6 else 11
 for (scope,method),g in ends.groupby(['scope','method']):
  if g.beer.nunique()!=expected or len(g)!=expected: errors.append(f'invalid source population: {scope}/{method}: {len(g)} rows')
 report={'status':'passed' if not errors else 'failed','n_endpoints':len(ends),'n_checks':len(checks),'errors':errors,'frozen_manifest_verified':True}
 (OUT/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(report,ensure_ascii=False,indent=2));
 if errors: raise SystemExit(1)
def audit_compare():
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
 from sklearn.pipeline import make_pipeline
 from sklearn.svm import SVC
 from sklearn.model_selection import StratifiedKFold,cross_val_score
 from sklearn.neighbors import NearestNeighbors
 import q3_optimize_v3 as base
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);names=d['feature_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz'); root=OUT.parents[2]/'optimization_v3'/'q3'; own=OUT
 own_method=str(pd.read_csv(OUT/'q3v3_endpoints.csv',nrows=1).iloc[0]['method'])
 inputs=[('legacy_600',root/'q3v3_endpoints.csv','fold_local_legacy_sparse'),('coordinate_v3',root/'coordinate_cone_exploratory'/'q3v3_endpoints.csv','coordinate_cone_exploratory'),(own_method+'_distance',own/'q3v3_endpoints.csv',own_method),(own_method+'_guard',own/'q3v4_semantic_endpoints.csv',own_method)]
 if (own/'q3v4_semantic_max_endpoints.csv').exists(): inputs.append((own_method+'_semantic_max',own/'q3v4_semantic_max_endpoints.csv',own_method))
 data=[]
 for label,path,method in inputs:
  f=pd.read_csv(path);f=f[(f.scope=='outer_oof')&(f.method==method)].copy();f['comparison_method']=label;data.append(f)
 e=pd.concat(data,ignore_index=True); result=[]
 for fold in range(3):
  tr=splits[f'train_{fold}'];xt,_=q3._fit_imputer(X[tr]);st=styles[tr];mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=xt[mask]; yy=(st[mask]==q3.TARGET_STYLE).astype(int);seed=20261028+31*(fold+1)
  audit=make_pipeline(StandardScaler(),PCA(n_components=min(10,len(xx)-int(np.ceil(len(xx)/3))-1),svd_solver='full'),SVC(C=1,kernel='rbf'));cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed);score=cross_val_score(audit,xx,yy,cv=cv,scoring='balanced_accuracy',n_jobs=1);audit.fit(xx,yy)
  internal=np.asarray(q3._role_indices(names,'internal_standard'),int); transfer=np.array([i for i in range(len(names)) if i not in set(internal)],int);scaler=StandardScaler().fit(xt[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(scaler.transform(xt[:,transfer]));ref=pca.transform(scaler.transform(xt[:,transfer]))[mask];nn=NearestNeighbors(n_neighbors=min(6,len(ref))).fit(ref);threshold=float(np.quantile(nn.kneighbors(ref)[0][:,-1],.95))
  for _,r in e[e.fold==fold].iterrows():
   src=r[['source_'+n for n in names]].to_numpy(float);dest=r[names].to_numpy(float);prob=base._q1_predict # frozen Q1 is not used for this independent audit
   scores=audit.decision_function(np.vstack([src,dest]));z=pca.transform(scaler.transform(np.vstack([src[transfer],dest[transfer]])));dist,neighbors=nn.kneighbors(z);ratios=yy[neighbors].mean(axis=1)
   result.append({'scope':'outer_oof','fold':fold,'beer':int(r.beer),'method':r.comparison_method,'strict_nonzero':bool(r.strict_nonzero),'distance_gain':float(r.distance_gain),'movement':float(r.movement_mean_abs_training_scale),'svm_source':float(scores[0]),'svm_after':float(scores[1]),'svm_gain':float(scores[1]-scores[0]),'svm_cv_balanced_accuracy':float(score.mean()),'knn_target_source':float(ratios[0]),'knn_target_after':float(ratios[1]),'knn_target_gain':float(ratios[1]-ratios[0]),'knn_distance_source':float(dist[0,-1]),'knn_distance_after':float(dist[1,-1]),'ood95_train_loo':threshold,'ood_after':bool(dist[1,-1]>threshold),'source_missing_X2.3.butanedione':bool(r['source_missing_X2.3.butanedione'])})
 a=pd.DataFrame(result);a.to_csv(OUT/'q3v4_paired_independent_audit.csv',index=False)
 summary=[]
 for method,g in a.groupby('method'):
  hit=g[g.strict_nonzero];summary.append({'method':method,'n_sources':len(g),'n_success':len(hit),'mean_distance_gain_all_11':g.distance_gain.mean(),'svm_increase_count_successes':int((hit.svm_gain>1e-8).sum()),'neighbor_ratio_increase_count_successes':int((hit.knn_target_gain>0).sum()),'ood_after_count_successes':int(hit.ood_after.sum())})
 pd.DataFrame(summary).to_csv(OUT/'q3v4_paired_summary.csv',index=False);print(pd.DataFrame(summary).to_string(index=False))

def perturbation_audit():
 import q3_optimize_v3 as base
 d=load_data();X=d['X_raw'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');ends=pd.read_csv(OUT/'q3v4_semantic_endpoints.csv');ids=[j for j,t in enumerate(targets) if t.lower() in {z.lower() for z in q3.SENSORY_DEFECTS}];out=[]
 for fold in range(3):
  tr=splits[f'train_{fold}'];xt,_=q3._fit_imputer(X[tr]);scale=q3._training_scale(xt);predictor=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib')
  for _,r in ends[(ends.fold==fold)&ends.strict_nonzero].iterrows():
   source=r[['source_'+n for n in names]].to_numpy(float);endpoint=r[names].to_numpy(float);rng=np.random.default_rng(20261028+int(r.beer)+fold*10000);noise=rng.normal(size=(5,len(names)))*(.01*scale);source_perturbed=source+noise;end_perturbed=endpoint+noise
   raw0,up0,_=base._q1_predict(predictor,source_perturbed);raw1,up1,_=base._q1_predict(predictor,end_perturbed)
   for i in range(5):
    maxincrease=float(max(np.max(raw1[i,ids]-raw0[i,ids]),np.max(up1[i,ids]-up0[i,ids])));out.append({'scope':'outer_oof','fold':fold,'beer':int(r.beer),'scenario':i,'noise_sd_train_scale':.01,'max_five_risk_mean_or_upper_increase':maxincrease,'five_proxy_nonincrease':bool(maxincrease<=TOL),'interpretation':'paired synthetic measurement perturbation of frozen selected spectra; not renewed optimization or complete feasibility proof'})
 pd.DataFrame(out,columns=['scope','fold','beer','scenario','noise_sd_train_scale','max_five_risk_mean_or_upper_increase','five_proxy_nonincrease','interpretation']).to_csv(OUT/'q3v4_paired_perturbation.csv',index=False)
 print('perturbation records:',len(out))

def constraint_diagnosis():
 cand=pd.read_csv(OUT/'q3v3_candidates.csv');rows=[]
 risk=[c for c in cand if c.startswith('raw_delta_') or c.startswith('upper_delta_')]
 for (fold,beer),g in cand.groupby(['fold','beer']):
  moving=g[(g.target_distance_reduction>TOL)&(g.movement_mean_abs_training_scale>=.01)&g.chemical_pass]
  for item in risk:
   v=moving[item];rows.append({'scope':'outer_oof','fold':fold,'beer':int(beer),'risk_constraint':item,'n_candidates':len(g),'n_with_distance_gain_and_movement':len(moving),'n_violations_among_eligible':int((v>TOL).sum()),'violation_rate_among_eligible':float((v>TOL).mean()) if len(v) else None,'minimum_delta_among_eligible':float(v.min()) if len(v) else None,'interpretation':'conditional on the evaluated candidate sample; not proof of global infeasibility'})
 pd.DataFrame(rows).to_csv(OUT/'q3v4_constraint_conflicts.csv',index=False);print('source risk diagnostics:',len(rows))

def semantic_gap():
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
 from sklearn.pipeline import make_pipeline
 from sklearn.svm import SVC
 import q3_optimize_v3 as base
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);names=d['feature_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');root=OUT.parents[2]/'optimization_v3'/'q3';own_method=str(pd.read_csv(OUT/'q3v3_endpoints.csv',nrows=1).iloc[0]['method'])
 inputs=[('legacy_600',root/'q3v3_endpoints.csv','fold_local_legacy_sparse'),('coordinate_v3',root/'coordinate_cone_exploratory'/'q3v3_endpoints.csv','coordinate_cone_exploratory'),(own_method+'_distance',OUT/'q3v3_endpoints.csv',own_method),(own_method+'_guard',OUT/'q3v4_semantic_endpoints.csv',own_method)];rows=[]
 if (OUT/'q3v4_semantic_max_endpoints.csv').exists(): inputs.append((own_method+'_semantic_max',OUT/'q3v4_semantic_max_endpoints.csv',own_method))
 for fold in range(3):
  tr=splits[f'train_{fold}'];xt,_=q3._fit_imputer(X[tr]);st=styles[tr];mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=xt[mask];yy=(st[mask]==q3.TARGET_STYLE).astype(int);seed=20261028+31*(fold+1);opt,_,_=base._fit_discriminator(xt,st,seed);svm=make_pipeline(StandardScaler(),PCA(n_components=min(10,len(xx)-int(np.ceil(len(xx)/3))-1),svd_solver='full'),SVC(C=1,kernel='rbf'));svm.fit(xx,yy);tar=xt[st==q3.TARGET_STYLE];trainlogit=opt.decision_function(tar);trainsvm=svm.decision_function(tar)
  for label,path,method in inputs:
   e=pd.read_csv(path);e=e[(e.scope=='outer_oof')&(e.method==method)&(e.fold==fold)]
   for _,r in e.iterrows():
    src=r[['source_'+n for n in names]].to_numpy(float);dst=r[names].to_numpy(float);v=np.vstack([src,dst]);lg=opt.decision_function(v);sv=svm.decision_function(v);pr=opt.predict_proba(v)[:,1]
    rows.append({'fold':fold,'beer':int(r.beer),'method':label,'strict_nonzero':bool(r.strict_nonzero),'optimizer_prob_source':float(pr[0]),'optimizer_prob_after':float(pr[1]),'optimizer_classifier_flip_to_target':bool(lg[0]<0 and lg[1]>=0),'optimizer_target_logit_percentile':float(np.mean(trainlogit<=lg[1])),'optimizer_target_training_median_prob':float(np.median(1/(1+np.exp(-trainlogit)))),'audit_svm_flip_to_target':bool(sv[0]<0 and sv[1]>=0),'audit_target_svm_percentile':float(np.mean(trainsvm<=sv[1])),'note':'training target empirical percentiles and proxy classifier outcomes; SVM unoptimized, post-hoc exploratory; not sensory proof'})
 pd.DataFrame(rows).to_csv(OUT/'q3v4_semantic_gap.csv',index=False);print(pd.DataFrame(rows).groupby('method')[['optimizer_classifier_flip_to_target','audit_svm_flip_to_target']].sum().to_string())

def build_semantic_max():
 import q3_optimize_v3 as base
 d=load_data();names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);c=pd.read_csv(OUT/'q3v3_candidates.csv');e=pd.read_csv(OUT/'q3v3_endpoints.csv');spectra=np.load(OUT/'q3v3_candidate_spectra.npz')['candidate_spectra'];output=[]
 for _,row in e.iterrows():
  sub=c[(c.fold==row.fold)&(c.beer==row.beer)&c.strict_feasible].sort_values(['optimizer_logit_after','candidate_target_mahalanobis','candidate_id'],ascending=[False,True,True]);out=row.copy();src=row[['source_'+n for n in names]].to_numpy(float)
  if len(sub):
   selected=sub.iloc[0];dest=spectra[selected.name];pred=joblib.load(ARTIFACTS/f'q1_outer{int(row.fold)}.joblib');raw,upper,_=base._q1_predict(pred,dest[None,:]);out[names]=dest
   for j,t in enumerate(targets):out['after_raw_'+t]=raw[0,j];out['after_upper_'+t]=upper[0,j]
   out['selected_candidate_id']=int(selected.candidate_id);out['strict_nonzero']=True;out['status']='strict_nonzero_feasible';out['distance_before']=selected.source_target_mahalanobis;out['distance_after']=selected.candidate_target_mahalanobis;out['distance_gain']=selected.target_distance_reduction;out['movement_mean_abs_training_scale']=selected.movement_mean_abs_training_scale;out['n_changed_features']=int(np.sum(np.abs(dest-src)>1e-10));out['max_sensory_violation']=selected.max_sensory_violation;out['discriminator_p_source']=selected.discriminator_p_source;out['discriminator_p_after']=selected.discriminator_p_after
   for t in ['optimizer_logit_source','optimizer_logit_after','audit_svm_decision_source','audit_svm_decision_after','audit_neighbor_target_ratio_source','audit_neighbor_target_ratio_after','audit_knn_distance_source','audit_knn_distance_after','audit_ood95_train_loo']:
    if t in selected:out[t]=selected[t]
  output.append(out)
 pd.DataFrame(output).to_csv(OUT/'q3v4_semantic_max_endpoints.csv',index=False);print('semantic max endpoints:',len(output))

def donor_diagnosis():
 import q3_optimize_v3 as base
 from sklearn.preprocessing import StandardScaler
 from sklearn.decomposition import PCA
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');out=[]
 for fold in range(3):
  tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];xt,med=q3._fit_imputer(X[tr]);test=np.where(np.isfinite(X[te]),X[te],med);st=styles[tr];source_ix=np.where(styles[te]==q3.SOURCE_STYLE)[0];donor_ix=np.where(st==q3.TARGET_STYLE)[0];donor=xt[donor_ix];predictor=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib');internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([j for j in range(len(names)) if j not in set(internal)],int);xref=xt[:,transfer];zref=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zref[st==q3.SOURCE_STYLE],zref[st==q3.TARGET_STYLE],zref,q3.OUTER_TRANSFER_KAPPA);scale=q3._training_scale(xt);_,all_derived=q3._derived_spec(names);sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(xt,names,sorted(set(all_derived+internal.tolist())),choice);disc,_,_=base._fit_discriminator(xt,st,20261028+31*(fold+1));ids=np.asarray([j for j,t in enumerate(targets) if t.lower() in {v.lower() for v in q3.SENSORY_DEFECTS}],int);scaler=StandardScaler().fit(xt[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(scaler.transform(xt[:,transfer]));train_target_logit=disc.decision_function(donor);raw_d,up_d,_=base._q1_predict(predictor,donor)
  for pos in source_ix:
   gi=int(te[pos]);source=test[pos];raw_s,up_s,_=base._q1_predict(predictor,source[None,:]);srcz=q3._empirical_to_gaussian(source[transfer][None,:],xref);srcdist=float(q3._latent_target_distance(srcz,par['mu_target'],par['cov_target'])[0]);meta=[{'candidate_id':i} for i in range(len(donor))]
   scored,projected,_=base._project(donor,source,X[gi],np.asarray([beers[gi]]),xt,med,names,derived,internal,predictor,targets,xref,par['mu_target'],par['cov_target'],scale,disc,pca,srcdist,fold,'train_target_donor_diagnostic',ids,meta,'outer_oof');projected_logits=disc.decision_function(projected);unprojected_logits=disc.decision_function(donor)
   for k,r in enumerate(scored):
    donor_global=int(tr[donor_ix[k]]);risk_before_raw=raw_d[k,ids]-raw_s[0,ids];risk_before_upper=up_d[k,ids]-up_s[0,ids];rec={'fold':fold,'source_beer':int(beers[gi]),'donor_beer':int(beers[donor_global]),'donor_train_index':donor_global,'source_test_index':gi,'donor_is_training':bool(donor_global in tr),'before_risk_mean_violation_count':int((risk_before_raw>TOL).sum()),'before_risk_upper_violation_count':int((risk_before_upper>TOL).sum()),'after_risk_mean_violation_count':r['raw_mean_violation_count'],'after_risk_upper_violation_count':r['upper_guard_violation_count'],'after_chemical_violation_count':r['chemical_violation_count'],'after_strict_feasible':r['strict_feasible'],'after_target_distance_gain':r['target_distance_reduction'],'after_movement':r['movement_mean_abs_training_scale'],'before_target_logit':float(unprojected_logits[k]),'after_target_logit':float(projected_logits[k]),'after_training_target_logit_percentile':float(np.mean(train_target_logit<=projected_logits[k])),'donor_any_missing':bool((~np.isfinite(X[donor_global])).any()),'note':'train donor itself is data-supported, but projection changes spectrum; imputations are not measured values and this finite donor set does not prove infeasibility'}
    for defect in q3.DEFECTS:
     j=q3._find_feature(names,defect);rec['source_missing_'+defect]=bool(not np.isfinite(X[gi,j]));rec['donor_missing_'+defect]=bool(not np.isfinite(X[donor_global,j]));rec['before_increase_'+defect]=bool(donor[k,j]>source[j]+TOL);rec['after_increase_'+defect]=bool(projected[k,j]>source[j]+TOL)
    for j in ids:rec['before_raw_delta_'+targets[j]]=float(raw_d[k,j]-raw_s[0,j]);rec['before_upper_delta_'+targets[j]]=float(up_d[k,j]-up_s[0,j])
    for col in r:
     if col.startswith('raw_delta_') or col.startswith('upper_delta_'):rec['after_'+col]=r[col]
    out.append(rec)
 a=pd.DataFrame(out);a.to_csv(OUT/'q3v4_training_target_donor_diagnostics.csv',index=False);summary=[]
 for (fold,beer),g in a.groupby(['fold','source_beer']):
  risks=(g.after_risk_mean_violation_count==0)&(g.after_risk_upper_violation_count==0)&(g.after_chemical_violation_count==0);summary.append({'fold':fold,'source_beer':beer,'n_training_target_donors':len(g),'n_post_projection_risk_chemical_pass':int(risks.sum()),'n_post_projection_strict':int(g.after_strict_feasible.sum()),'n_risk_chemical_pass_logit_target':int((risks&(g.after_target_logit>=0)).sum()),'max_after_training_target_logit_percentile':float(g.after_training_target_logit_percentile.max())})
 pd.DataFrame(summary).to_csv(OUT/'q3v4_training_target_donor_summary.csv',index=False);print(pd.DataFrame(summary).to_string(index=False))

SEMANTIC=False
SEMANTIC_MAX=False
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(); parser.add_argument('--out-dir',type=Path); parser.add_argument('--semantic',action='store_true'); parser.add_argument('--semantic-max',action='store_true'); parser.add_argument('--build-semantic-max',action='store_true'); parser.add_argument('--audit-comparison',action='store_true'); parser.add_argument('--perturbation',action='store_true'); parser.add_argument('--constraint-diagnosis',action='store_true'); parser.add_argument('--semantic-gap',action='store_true'); parser.add_argument('--donor-diagnosis',action='store_true'); args=parser.parse_args(); SEMANTIC=args.semantic;SEMANTIC_MAX=args.semantic_max
 if args.out_dir: OUT=args.out_dir.resolve()
 if args.build_semantic_max: build_semantic_max()
 elif args.audit_comparison: audit_compare()
 elif args.perturbation: perturbation_audit()
 elif args.constraint_diagnosis: constraint_diagnosis()
 elif args.semantic_gap: semantic_gap()
 elif args.donor_diagnosis: donor_diagnosis()
 else: main()
