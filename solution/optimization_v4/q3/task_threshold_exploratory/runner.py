"""Run the predeclared separate task-threshold protocol. No strict artifacts changed."""
from pathlib import Path
import sys,json,math
import numpy as np,pandas as pd
SOL=Path(__file__).resolve().parents[3];sys.path.insert(0,str(SOL))
import q3
import q3_optimize_v3 as base
import q3_optimize_v4 as v4

HERE=Path(__file__).resolve().parent
TOL=1e-8
EVIDENCE=pd.read_csv(HERE/'source_calibration_evidence.csv')

def task_project(candidates,source,source_original,beers,xtrain,med,names,derived,internal,predictor,targets,target_ref,target_mu,target_cov,scales,discriminator,pca,source_dist,fold,method,ids,metadata,scope='outer_oof'):
 n=len(candidates);beer=int(np.asarray(beers).item());src=np.repeat(source[None,:],n,axis=0);orig=np.repeat(source_original[None,:],n,axis=0);e=EVIDENCE[EVIDENCE.beer==beer].set_index('feature');moved=np.asarray(candidates,float)
 # Reuse frozen Q3 projection for all chemical fields, then replace exactly
 # the source-verified eligible fields with their predeclared threshold caps.
 strict,_,_=q3._constrain_transfer(src,moved,names,q3._threshold_info(names),np.repeat(beer,n),marginal_x=xtrain,source_original=orig,imputation_median=med,imputation_scope=f'outer_fold_{fold}_train')
 caps={};eligible={};features=('DMS','X2.3.butanedione','X4VG','X.E..2.nonenal')
 for f in features:
  j=q3._find_feature(names,f);r=e.loc[f];ok=bool(r.direct_verified) or bool(r.conditional_floor_assumption)
  eligible[f]=ok
  if ok:
   T=float(r.threshold);cap=max(source[j],T) if f=='X2.3.butanedione' else max(source[j],math.log10(T));strict[:,j]=np.clip(moved[:,j],0.,cap) if f=='X2.3.butanedione' else np.minimum(moved[:,j],cap);caps[f]=cap
  else:caps[f]=float(source[j])
 final=base._residual_anchored_derived(strict,source,derived);final[:,internal]=src[:,internal]
 chem=np.zeros(n,int);origchem=np.zeros(n,int)
 for f in features:
  j=q3._find_feature(names,f);chem+=(final[:,j]>caps[f]+TOL);origchem+=(final[:,j]>source[j]+TOL)
  if f=='X2.3.butanedione' and eligible[f]:chem+=(final[:,j]<-TOL)
 raw,upper,interval=base._q1_predict(predictor,final);raw0,up0,interval0=base._q1_predict(predictor,source[None,:]);rd=raw[:,ids]-raw0[0,ids];ud=upper[:,ids]-up0[0,ids];rv=rd>TOL;uv=ud>TOL
 # t2n and stale always preserved; the three corresponding risks remain
 # strict when that source is missing/unverified for the relevant analyte.
 proxy_map={'dms':'DMS','diacetyl':'X2.3.butanedione','x4vg':'X4VG'};required=[]
 for k,j in enumerate(ids):
  t=targets[j].lower();required.append(t not in proxy_map or not eligible[proxy_map[t]])
 required=np.asarray(required,bool);taskrv=rv[:,required];taskuv=uv[:,required];viol=(taskrv|taskuv).sum(axis=1);movement=np.mean(np.abs(final-src)/scales,axis=1);fixed=np.max(np.abs(final[:,internal]-src[:,internal]),axis=1) if len(internal) else np.zeros(n);transfer=np.asarray([j for j in range(len(names)) if j not in set(internal)],int);z=q3._empirical_to_gaussian(final[:,transfer],target_ref);dist=q3._latent_target_distance(z,target_mu,target_cov);gain=source_dist-dist;prob=discriminator.predict_proba(np.vstack([source,final]))[:,1];ok=(viol==0)&(chem==0)&(fixed<=TOL)&(gain>TOL)&(movement>=.01);original=(origchem==0)&(~(rv|uv).any(axis=1))&(fixed<=TOL)&(gain>TOL)&(movement>=.01)
 rows=[]
 for i in range(n):
  m=metadata[i];rr={'scope':scope,'fold':fold,'method':method,'beer':beer,'candidate_id':int(m.get('candidate_id',i)),'evaluation_order':int(m.get('evaluation_order',i)),'coefficients_json':m.get('coefficients_json','{}'),'metadata_json':json.dumps(m,ensure_ascii=False,sort_keys=True),'strict_feasible':bool(ok[i]),'task_feasible_internal':bool(ok[i]),'original_strict_feasible':bool(original[i]),'chemical_pass':bool(chem[i]==0),'chemical_violation_count':int(chem[i]),'original_chemical_violation_count':int(origchem[i]),'raw_mean_violation_count':int(taskrv[i].sum()),'upper_guard_violation_count':int(taskuv[i].sum()),'original_raw_mean_violation_count':int(rv[i].sum()),'original_upper_guard_violation_count':int(uv[i].sum()),'max_sensory_violation':float(max(np.maximum(rd[i,required],0).max(initial=0),np.maximum(ud[i,required],0).max(initial=0))),'positive_sensory_excess':float(np.maximum(rd[i,required],0).sum()+np.maximum(ud[i,required],0).sum()),'internal_standard_max_abs_change':float(fixed[i]),'movement_mean_abs_training_scale':float(movement[i]),'source_target_mahalanobis':float(source_dist),'candidate_target_mahalanobis':float(dist[i]),'target_distance_reduction':float(gain[i]),'discriminator_p_source':float(prob[0]),'discriminator_p_after':float(prob[i+1]),'q1_interval_aware':bool(interval and interval0),'q1_proxy_only':True}
  for k,j in enumerate(ids):rr[f'raw_delta_{targets[j]}']=float(rd[i,k]);rr[f'upper_delta_{targets[j]}']=float(ud[i,k]);rr[f'task_proxy_guard_required_{targets[j]}']=bool(required[k])
  for f in features:
   j=q3._find_feature(names,f);rr[f'task_chemical_cap_{f}']=caps[f];rr[f'task_chemical_eligible_{f}']=bool(eligible[f]);rr[f'task_chemical_delta_{f}']=float(final[i,j]-source[j])
  rows.append(rr)
 return rows,final,raw

def main():
 # Guard: the frozen methodology file must exist before any candidate scoring.
 contract=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'));assert contract['status']=='protocol_fixed_before_run'
 base._project=task_project;v4.SEED=20261028;v4.FULL=False;v4.PILOT='--pilot' in sys.argv;v4.TASK_LEGACY='--legacy' in sys.argv;v4.NEIGHBOR=not v4.TASK_LEGACY;v4.ENSEMBLE=False;v4.MIXED=False;v4.METHOD='task_threshold_legacy_exploratory' if v4.TASK_LEGACY else 'task_threshold_neighbor_exploratory';v4.OUT=HERE/('pilot_legacy' if v4.PILOT and v4.TASK_LEGACY else ('pilot' if v4.PILOT else ('results_legacy' if v4.TASK_LEGACY else 'results')));v4.run()
 # The reused generic generator names its internal search flag strict_feasible;
 # rename outward-facing columns immediately so branch results cannot be
 # mistaken for the earlier, stronger strict protocol.
 p=v4.OUT
 c=pd.read_csv(p/'q3v3_candidates.csv').rename(columns={'strict_feasible':'task_feasible'});c.to_csv(p/'candidates.csv',index=False)
 for src_name,dst_name in [('q3v3_endpoints.csv','distance_endpoints.csv'),('q3v4_semantic_endpoints.csv','semantic_guard_endpoints.csv')]:
  x=pd.read_csv(p/src_name).rename(columns={'strict_nonzero':'task_nonzero'});x['status']=x.status.replace({'strict_nonzero_feasible':'task_threshold_nonzero_feasible','source_retained_no_strict_feasible_candidate':'source_retained_no_task_threshold_feasible_candidate'});x.to_csv(p/dst_name,index=False)
 summary=c.groupby(['scope','method'],as_index=False).agg(n_candidates=('candidate_id','size'),n_sources=('beer','nunique'),n_task_feasible=('task_feasible','sum'),n_original_strict_feasible=('original_strict_feasible','sum'));summary.to_csv(p/'task_candidate_summary.csv',index=False)
 # Rename generated internal-only files as such; they are intermediate data,
 # and direct consumers must use the explicitly labeled task outputs above.
 for name in ['q3v3_candidates.csv','q3v3_endpoints.csv','q3v4_semantic_endpoints.csv','q3v3_summary.csv','q3v3_endpoints_partial.csv']:
  old=p/name
  if old.exists():old.rename(p/('internal_task_'+name))
 meta=json.loads((p/'metadata.json').read_text(encoding='utf-8'));meta['analysis']='task-threshold exploratory only; not original strict';meta['protocol_file']=str(HERE/'protocol.json');(p/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');print('task-threshold labeled outputs ready')
if __name__=='__main__':main()
