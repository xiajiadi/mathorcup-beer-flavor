"""Independently replay task-threshold spectra and keep original strict separately."""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd,joblib
from scipy.stats import norm
HERE=Path(__file__).resolve().parent;SOL=HERE.parents[2];sys.path.insert(0,str(SOL))
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data,_attachment_dir
TOL=1e-8
F=('DMS','X2.3.butanedione','X4VG','X.E..2.nonenal')
TARGETS={'DMS':'dms','X2.3.butanedione':'diacetyl','X4VG':'x4vg'}

def build_semantic_max(p):
 d=load_data();names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);cand=pd.read_csv(p/'candidates.csv');e=pd.read_csv(p/'distance_endpoints.csv');spectra=np.load(p/'q3v3_candidate_spectra.npz')['candidate_spectra'];result=[]
 for _,row in e.iterrows():
  g=cand[(cand.fold==row.fold)&(cand.beer==row.beer)&cand.task_feasible].sort_values(['optimizer_logit_after','candidate_target_mahalanobis','candidate_id'],ascending=[False,True,True]);out=row.copy();src=row[['source_'+n for n in names]].to_numpy(float)
  if len(g):
   r=g.iloc[0];dst=spectra[r.name];pred=joblib.load(ARTIFACTS/f'q1_outer{int(row.fold)}.joblib');raw,upper,_=base._q1_predict(pred,dst[None,:]);out[names]=dst
   for j,t in enumerate(targets):out['after_raw_'+t]=raw[0,j];out['after_upper_'+t]=upper[0,j]
   out['selected_candidate_id']=int(r.candidate_id);out['task_nonzero']=True;out['status']='task_threshold_nonzero_feasible';out['distance_before']=r.source_target_mahalanobis;out['distance_after']=r.candidate_target_mahalanobis;out['distance_gain']=r.target_distance_reduction;out['movement_mean_abs_training_scale']=r.movement_mean_abs_training_scale;out['n_changed_features']=int(np.sum(np.abs(dst-src)>1e-10));out['max_sensory_violation']=r.max_sensory_violation;out['discriminator_p_source']=r.discriminator_p_source;out['discriminator_p_after']=r.discriminator_p_after
   for k in ['optimizer_logit_source','optimizer_logit_after','audit_svm_decision_source','audit_svm_decision_after','audit_neighbor_target_ratio_source','audit_neighbor_target_ratio_after','audit_knn_distance_source','audit_knn_distance_after','audit_ood95_train_loo']:
    if k in r:out[k]=r[k]
  result.append(out)
 pd.DataFrame(result).to_csv(p/'semantic_max_endpoints.csv',index=False)

def verify(p):
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');evidence=pd.read_csv(HERE/'source_calibration_evidence.csv');cand=pd.read_csv(p/'candidates.csv');spectra=np.load(p/'q3v3_candidate_spectra.npz')['candidate_spectra'];manifest=json.loads((SOL/'optimization_v3/verification/q1_frozen_manifest.json').read_text(encoding='utf-8'));errors=[];checks=[];risklong=[]
 for v in manifest:
  file=SOL/v['file']
  if hashlib.sha256(file.read_bytes()).hexdigest()!=v['sha256']:errors.append('frozen Q1 mismatch '+str(file))
 # Recompute feasibility for every saved spectrum. Sensory deltas are the
 # saved real Q1 candidate predictions; selected endpoints are replayed below.
 for fold in range(3):
  tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);st=styles[tr];internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([j for j in range(len(names)) if j not in set(internal)],int);xref=train[:,transfer];zr=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zr[st==q3.SOURCE_STYLE],zr[st==q3.TARGET_STYLE],zr,q3.OUTER_TRANSFER_KAPPA);scale=q3._training_scale(train)
  for beer,g in cand[cand.fold==fold].groupby('beer'):
   indexes=g.index.to_numpy();z=spectra[indexes];gi=int(np.where(beers==beer)[0][0]);src=np.where(np.isfinite(X[gi]),X[gi],med);ev=evidence[evidence.beer==beer].set_index('feature');chem=np.ones(len(g),bool);oldchem=np.ones(len(g),bool);required={'stale_hops','t2n'}
   for f in F:
    j=q3._find_feature(names,f);e=ev.loc[f];eligible=bool(e.direct_verified) or bool(e.conditional_floor_assumption);oldchem &= z[:,j]<=src[j]+TOL
    if eligible:
     threshold=float(e.threshold);before=0. if bool(e.conditional_floor_assumption) else (src[j] if f=='X2.3.butanedione' else 10**src[j]);after=z[:,j] if f=='X2.3.butanedione' else 10**z[:,j];chem &= (np.maximum(after/threshold-1,0)<=max(before/threshold-1,0)+TOL)&(after>=-TOL)
    else:
     chem &= z[:,j]<=src[j]+TOL
     if f in TARGETS:required.add(TARGETS[f])
   risk=np.ones(len(g),bool);oldrisk=np.ones(len(g),bool)
   for t in q3.SENSORY_DEFECTS:
    name=next(k for k in targets if k.lower()==t.lower());pair=(g['raw_delta_'+name].to_numpy()<=TOL)&(g['upper_delta_'+name].to_numpy()<=TOL);oldrisk &= pair
    if t.lower() in required:risk &= pair
   fixed=np.max(np.abs(z[:,internal]-src[internal]),axis=1)<=TOL;movement=np.mean(np.abs(z-src)/scale,axis=1);lat=q3._empirical_to_gaussian(z[:,transfer],xref);source_lat=q3._empirical_to_gaussian(src[None,transfer],xref);gain=q3._latent_target_distance(source_lat,par['mu_target'],par['cov_target'])[0]-q3._latent_target_distance(lat,par['mu_target'],par['cov_target']);common=fixed&(movement>=.01)&(gain>TOL);task=chem&risk&common;old=oldchem&oldrisk&common;mismatch=int(np.sum(task!=g.task_feasible.to_numpy(bool)));mismatch_old=int(np.sum(old!=g.original_strict_feasible.to_numpy(bool)));err=float(np.max(np.abs(gain-g.target_distance_reduction.to_numpy(float))));checks.append({'rule':'all_candidates','fold':fold,'beer':int(beer),'kind':'task_feasibility','item':'flag_mismatch','value':mismatch,'passed':mismatch==0,'detail':'threshold recomputed, Q1 deltas from saved candidates'});checks.append({'rule':'all_candidates','fold':fold,'beer':int(beer),'kind':'original_strict','item':'flag_mismatch','value':mismatch_old,'passed':mismatch_old==0,'detail':'original continuous chemical and ten proxy criteria'});checks.append({'rule':'all_candidates','fold':fold,'beer':int(beer),'kind':'distance','item':'max_replay_error','value':err,'passed':err<=TOL,'detail':'fold-local latent model'});
   if mismatch or mismatch_old or err>TOL:errors.append(f'all_candidates/{fold}/{beer}: task={mismatch} strict={mismatch_old} distance={err}')
 for rule,file in [('distance','distance_endpoints.csv'),('semantic_max','semantic_max_endpoints.csv')]:
  ends=pd.read_csv(p/file)
  if len(ends)!=11 or ends.beer.nunique()!=11:errors.append(rule+' invalid source population')
  for fold in range(3):
   tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);pred=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib');internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([j for j in range(len(names)) if j not in set(internal)],int);xref=train[:,transfer];zref=q3._empirical_to_gaussian(xref,xref);st=styles[tr];_,par=q3._gaussian_ot_anchor(zref[st==q3.SOURCE_STYLE],zref[st==q3.TARGET_STYLE],zref,q3.OUTER_TRANSFER_KAPPA);scale=q3._training_scale(train);_,all_derived=q3._derived_spec(names);sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(train,names,sorted(set(all_derived+internal.tolist())),choice)
   for _,r in ends[ends.fold==fold].iterrows():
    beer=int(r.beer);gi=int(r.source_row_index);src=np.where(np.isfinite(X[gi]),X[gi],med);dst=r[names].to_numpy(float);ev=evidence[evidence.beer==beer].set_index('feature');one=cand[(cand.fold==fold)&(cand.beer==beer)]; success=bool(r.task_nonzero)
    def check(kind,item,value,passed,detail=''):
     checks.append({'rule':rule,'fold':fold,'beer':beer,'kind':kind,'item':item,'value':float(value),'passed':bool(passed),'detail':detail})
     if not passed:errors.append(f'{rule}/{fold}/{beer}/{kind}/{item}:{value}')
    check('integrity','source_fold',int(gi in te and gi not in tr and int(beers[gi])==beer),gi in te and gi not in tr and int(beers[gi])==beer)
    check('integrity','source_spectrum',np.max(np.abs(src-r[['source_'+n for n in names]].to_numpy(float))),np.max(np.abs(src-r[['source_'+n for n in names]].to_numpy(float)))<=TOL)
    check('budget','candidate_count',len(one),len(one)==600 and one.candidate_id.nunique()==600)
    for f in F:
     j=q3._find_feature(names,f);e=ev.loc[f];eligible=bool(e.direct_verified) or bool(e.conditional_floor_assumption)
     if eligible:
      if f=='X2.3.butanedione':before=src[j];after=dst[j]
      else:
       before=0.0 if bool(e.conditional_floor_assumption) else 10**src[j];after=10**dst[j]
      threshold=float(e.threshold);ex0=max(before/threshold-1.,0.);ex1=max(after/threshold-1.,0.);check('threshold_excess',f,ex1-ex0,ex1<=ex0+TOL and after>=-TOL,'conditional source interval assumption' if e.conditional_floor_assumption else 'verified observed physical conversion')
     else:check('conservative_chemical',f,dst[j]-src[j],dst[j]<=src[j]+TOL,'source missing/unverified or threshold absent')
    raw0,up0,_=base._q1_predict(pred,src[None,:]);raw1,up1,_=base._q1_predict(pred,dst[None,:]);required={'stale_hops','t2n'}
    for f,t in TARGETS.items():
     ef=ev.loc[f]
     if not (bool(ef.direct_verified) or bool(ef.conditional_floor_assumption)):required.add(t)
    for j,t in enumerate(targets):
     check('profile_raw',t,abs(float(raw1[0,j]-r['after_raw_'+t])),abs(float(raw1[0,j]-r['after_raw_'+t]))<=TOL);check('profile_upper',t,abs(float(up1[0,j]-r['after_upper_'+t])),abs(float(up1[0,j]-r['after_upper_'+t]))<=TOL)
     if t.lower() in {x.lower() for x in q3.SENSORY_DEFECTS}:
      for kind,val in [('raw',raw1[0,j]-raw0[0,j]),('upper',up1[0,j]-up0[0,j])]:
       risklong.append({'rule':rule,'fold':fold,'beer':beer,'target':t,'kind':kind,'delta':float(val),'required_by_task':t.lower() in required,'passes_original_nonincrease':bool(val<=TOL)})
       if t.lower() in required:check('required_proxy_'+kind,t,val,val<=TOL)
    check('internal','max_abs',np.max(np.abs(dst[internal]-src[internal])),np.max(np.abs(dst[internal]-src[internal]))<=TOL)
    fitdst=q3._apply_selected_derived(dst[None,:],derived);fitsrc=q3._apply_selected_derived(src[None,:],derived)
    for j in derived:
     diff=(dst[j]-fitdst[0,j])-(src[j]-fitsrc[0,j]);check('derived_residual',names[j],abs(diff),abs(diff)<=TOL)
    mov=np.mean(np.abs(dst-src)/scale);zz=q3._empirical_to_gaussian(np.vstack([src[transfer],dst[transfer]]),xref);distance=q3._latent_target_distance(zz,par['mu_target'],par['cov_target']);gain=distance[0]-distance[1];check('movement','mean_scaled',mov,mov>=.01 if success else mov<=TOL);check('distance','gain',gain,gain>TOL if success else abs(gain)<=TOL)
    feasible=one[one.task_feasible];check('selection','exists',len(feasible),success==bool(len(feasible)))
    if success:
     selected=feasible[feasible.candidate_id==int(r.selected_candidate_id)];check('selection','candidate_id',len(selected),len(selected)==1)
     if len(selected)==1:
      err=np.max(np.abs(dst-spectra[selected.index[0]]));check('selection','spectrum',err,err<=TOL)
      order=feasible.sort_values(['candidate_target_mahalanobis','movement_mean_abs_training_scale','candidate_id'],ascending=[True,False,True]) if rule=='distance' else feasible.sort_values(['optimizer_logit_after','candidate_target_mahalanobis','candidate_id'],ascending=[False,True,True]);check('selection','best',int(r.selected_candidate_id),int(r.selected_candidate_id)==int(order.iloc[0].candidate_id))
 pd.DataFrame(checks).to_csv(p/'independent_constraints.csv',index=False);pd.DataFrame(risklong).to_csv(p/'all_five_proxy_changes.csv',index=False);report={'status':'passed' if not errors else 'failed','n_endpoints':22,'n_checks':len(checks),'errors':errors,'frozen_q1_manifest_verified':not any('frozen Q1' in x for x in errors),'note':'task-threshold rules and original strict are distinct'};(p/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(report,ensure_ascii=False,indent=2));
 if errors:raise SystemExit(1)

if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path);args=parser.parse_args();p=args.directory.resolve();build_semantic_max(p);verify(p)
