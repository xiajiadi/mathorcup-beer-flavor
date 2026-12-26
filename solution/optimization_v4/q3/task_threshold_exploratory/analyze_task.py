"""Post-hoc source-level comparisons and retrospective threshold sensitivity."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from scipy.stats import trim_mean,norm
HERE=Path(__file__).resolve().parent;SOL=HERE.parents[2];sys.path.insert(0,str(SOL))
from data import load_data
import q3

def analyze():
 d=load_data();names=d['feature_names'].astype(str);X=d['X_raw'];beers=d['beers'];ev=pd.read_csv(HERE/'source_calibration_evidence.csv');allrows=[];sens=[]
 for directory,label in [('results','neighbor'),('results_legacy','legacy')]:
  p=HERE/directory;c=pd.read_csv(p/'candidates.csv');sp=np.load(p/'q3v3_candidate_spectra.npz')['candidate_spectra']; endpoints=[]
  for rule in ['distance','semantic_max']:
   e=pd.read_csv(p/(rule+'_endpoints.csv'))
   for _,r in e.iterrows():
    g=c[(c.fold==r.fold)&(c.beer==r.beer)];selected=g[g.candidate_id==r.selected_candidate_id] if r.task_nonzero else g.iloc[:0];selected=selected.iloc[0] if len(selected) else None;ee=ev[ev.beer==r.beer];nonmissing=bool(~ee.source_missing.any());exact=bool(nonmissing and (~ee.zero_floor_match).all() and ee[ee.feature=='X.E..2.nonenal'].identity_match.all()); lg0=float(r.optimizer_logit_source);lg1=float(r.optimizer_logit_after);sv0=float(r.audit_svm_decision_source);sv1=float(r.audit_svm_decision_after)
    allrows.append({'method':label,'rule':rule,'fold':int(r.fold),'beer':int(r.beer),'task_nonzero':bool(r.task_nonzero),'distance_gain':float(r.distance_gain),'movement':float(r.movement_mean_abs_training_scale),'optimizer_probability_after':float(r.discriminator_p_after),'optimizer_flip':bool(lg0<0 and lg1>=0),'audit_svm_flip':bool(sv0<0 and sv1>=0),'audit_svm_gain':sv1-sv0,'original_strict_feasible':bool(selected.original_strict_feasible) if selected is not None else False,'original_proxy_violation_count':int(selected.original_raw_mean_violation_count+selected.original_upper_guard_violation_count) if selected is not None else 0,'source_four_not_missing':nonmissing,'source_four_exact_or_matched':exact,'source_floor_assumption':bool(ee.zero_floor_match.any()),'source_diacetyl_missing':bool(ee[ee.feature=='X2.3.butanedione'].source_missing.iloc[0])})
  for (fold,beer),g in c.groupby(['fold','beer']):
   pos=g.index.to_numpy();z=sp[pos];srcrow=int(pd.read_csv(p/'distance_endpoints.csv').query('beer == @beer').source_row_index.iloc[0]);tr=np.load(SOL/'artifacts/splits.npz')[f'train_{fold}'];_,med=q3._fit_imputer(X[tr]);src=np.where(np.isfinite(X[srcrow]),X[srcrow],med);e=ev[ev.beer==beer].set_index('feature')
   for fac in [.5,1.,2.]:
    ok=np.ones(len(g),bool);required={'stale_hops','t2n'}
    for feature,targ in [('DMS','dms'),('X2.3.butanedione','diacetyl'),('X4VG','x4vg'),('X.E..2.nonenal','t2n')]:
     j=q3._find_feature(names,feature);info=e.loc[feature];valid=bool(info.direct_verified) or bool(info.conditional_floor_assumption)
     if valid:
      T=float(info.threshold)*fac
      # If interval upper is not under the sensitivity threshold, conservative
      # original nonincrease and risk guard are retained.
      if bool(info.conditional_floor_assumption) and 2*.009701583345085071>=T:valid=False
     if valid:
      before=0. if bool(info.conditional_floor_assumption) else (src[j] if feature=='X2.3.butanedione' else 10**src[j]);after=z[:,j] if feature=='X2.3.butanedione' else 10**z[:,j];ok &= (np.maximum(after/T-1,0)<=max(before/T-1,0)+1e-8)&(after>=-1e-8)
     else:ok &= z[:,j]<=src[j]+1e-8;required.add(targ)
    for t in required:
     target=next((k for k in d['target_names'].astype(str) if k.lower()==t),None)
     if target is None:raise RuntimeError('missing risk '+t)
     ok &= (g['raw_delta_'+target].to_numpy()<=1e-8)&(g['upper_delta_'+target].to_numpy()<=1e-8)
    ok &= (g.internal_standard_max_abs_change.to_numpy()<=1e-8)&(g.movement_mean_abs_training_scale.to_numpy()>=.01)&(g.target_distance_reduction.to_numpy()>1e-8)
    sens.append({'method':label,'fold':int(fold),'beer':int(beer),'threshold_multiplier':fac,'n_feasible_among_fixed_candidates':int(ok.sum()),'any_feasible':bool(ok.any()),'candidate_set':'fixed search at original thresholds; no rerun'})
 pair=pd.DataFrame(allrows);pair.to_csv(HERE/'task_endpoints_comparison.csv',index=False);pd.DataFrame(sens).to_csv(HERE/'fixed_candidate_threshold_sensitivity.csv',index=False)
 summary=[]
 for (method,rule),g in pair.groupby(['method','rule']):
  for subset,f in [('all_11',g),('exclude_119',g[g.beer!=119]),('four_fields_present',g[g.source_four_not_missing]),('four_fields_exact_or_matched',g[g.source_four_exact_or_matched])]:
   if not len(f):continue
   vals=f.distance_gain.to_numpy();k=int(f.task_nonzero.sum());n=len(f);z=norm.ppf(.975);ph=k/n;den=1+z*z/n;center=(ph+z*z/(2*n))/den;margin=z*np.sqrt(ph*(1-ph)/n+z*z/(4*n*n))/den
   summary.append({'method':method,'rule':rule,'subset':subset,'n_sources':n,'n_task_success':k,'success_rate':k/n,'wilson_low':center-margin,'wilson_high':center+margin,'mean_distance_gain':float(np.mean(vals)),'median_distance_gain':float(np.median(vals)),'trimmed_mean_10pct':float(trim_mean(vals,.1)),'optimizer_flip':int(f.optimizer_flip.sum()),'svm_flip':int(f.audit_svm_flip.sum()),'original_strict_success':int(f.original_strict_feasible.sum()),'source_floor_assumption_count':int(f.source_floor_assumption.sum()),'source_diacetyl_missing_count':int(f.source_diacetyl_missing.sum())})
 pd.DataFrame(summary).to_csv(HERE/'task_source_level_summary.csv',index=False);print(pd.DataFrame(summary).query("subset=='all_11'").to_string(index=False))
if __name__=='__main__':analyze()
