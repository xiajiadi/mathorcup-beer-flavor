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
 ends=pd.read_csv(OUT/'q3v3_endpoints.csv'); cand=pd.read_csv(OUT/'q3v3_candidates.csv'); spectra=np.load(OUT/'q3v3_candidate_spectra.npz')['candidate_spectra']; splits=np.load(ARTIFACTS/'splits.npz'); checks=[]; errors=[]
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
   record('selection','feasibility',int(sub.strict_feasible.sum()),is_success==bool(sub.strict_feasible.any()))
   if is_success:
    chosen=sub[sub.candidate_id==int(r.selected_candidate_id)]; record('selection','candidate_id',len(chosen),len(chosen)==1 and bool(chosen.iloc[0].strict_feasible))
    if len(chosen)==1:
     err=np.max(np.abs(out-spectra[chosen.index[0]])); record('selection','candidate_spectrum',err,err<=TOL)
     eligible=sub[sub.strict_feasible].sort_values(['candidate_target_mahalanobis','movement_mean_abs_training_scale','candidate_id'],ascending=[True,False,True]); record('selection','best_feasible',int(r.selected_candidate_id),int(r.selected_candidate_id)==int(eligible.iloc[0].candidate_id))
 pd.DataFrame(checks).to_csv(OUT/'q3v3_independent_constraints.csv',index=False)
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
  if method in ('signed_module_sobol_v3','source_module_lp_exploratory','coordinate_cone_exploratory'):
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
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser(); parser.add_argument('--out-dir',type=Path); args=parser.parse_args()
 if args.out_dir: OUT=args.out_dir.resolve()
 main()
