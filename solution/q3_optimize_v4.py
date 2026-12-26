"""Post-hoc OOF coordinate-cone exploration; exactly 600 candidate evaluations per source.

64 source-specific coordinates are chosen using fold-trained Monge transport and
training scales. 128 central probes estimate the local 10-risk Jacobian and
distance gradient through the actual constraint projection and frozen Q1.
An LP proposes trust-region compensations; all proposals receive real checks.
"""
from __future__ import annotations
import json,time,os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data

OUT=Path(__file__).resolve().parent/'optimization_v3/q3/coordinate_cone_exploratory'
PILOT=os.environ.get('Q3_CONE_PILOT')=='1'
if PILOT: OUT=OUT/'pilot'
SEED=20261028
FULL=False
MIXED=False
NEIGHBOR=False
ENSEMBLE=False
TASK_LEGACY=False
METHOD='semantic_coordinate_cone_v4'
H=.03
N_COORD=64

class CountingPredictor:
 def __init__(self, model): self.model=model; self.calls=0; self.rows=0
 def predict(self, x):
  self.calls+=1; self.rows+=len(x)
  return self.model.predict(x)
 def __getattr__(self,name): return getattr(self.model,name)

def run():
 start=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True)
 (OUT/'progress.json').write_text(json.dumps({'status':'running'}),encoding='utf-8')
 d=load_data();X=np.asarray(d['X_raw'],float);styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str)
 splits=np.load(ARTIFACTS/'splits.npz');rows=[];ends=[];semantic_ends=[];spectra=[];coefs=[];diagnostics=[];pareto_rows=[]
 for fold in ([-1] if FULL else range(1 if PILOT else 3)):
  tr=np.arange(len(X)) if FULL else splits[f'train_{fold}'];te=np.arange(len(X)) if FULL else splits[f'test_{fold}']; scope='full_data_exploratory' if FULL else 'outer_oof'; model_name='q1_predictor.joblib' if FULL else f'q1_outer{fold}.joblib';xt,med=q3._fit_imputer(X[tr]);xs=np.where(np.isfinite(X[te]),X[te],med);st=styles[tr]; predictor=CountingPredictor(joblib.load(ARTIFACTS/model_name))
  internal=np.asarray(q3._role_indices(names,'internal_standard'),int); transfer=np.asarray([j for j in range(len(names)) if j not in set(internal)],int);xref=xt[:,transfer];zref=q3._empirical_to_gaussian(xref,xref)
  _,params=q3._gaussian_ot_anchor(zref[st==q3.SOURCE_STYLE],zref[st==q3.TARGET_STYLE],zref,q3.OUTER_TRANSFER_KAPPA);mu=params['mu_target'];cov=params['cov_target'];scale=q3._training_scale(xt)
  _,all_derived=q3._derived_spec(names)
  if FULL: derived=joblib.load(ARTIFACTS/'q3_derived_models.joblib')
  else:
   sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(xt,names,sorted(set(all_derived+internal.tolist())),choice)
  free=np.ones(len(names),bool);free[internal]=False;free[list(derived)]=False
  disc,cvmean,cvmin=base._fit_discriminator(xt,st,SEED+31*(fold+1));scaler=StandardScaler().fit(xt[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(scaler.transform(xt[:,transfer]));trip=pca.transform(scaler.transform(xt[st==q3.TARGET_STYLE][:,transfer])); ids=np.asarray([j for j,n in enumerate(targets) if n.lower() in {v.lower() for v in q3.SENSORY_DEFECTS}],int)
  # Audit classifier and neighbor reference are trained on the fold only and
  # do not influence proposals, ranking, or endpoint selection.
  style_mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]); audit_x=xt[style_mask]; audit_y=(st[style_mask]==q3.TARGET_STYLE).astype(int)
  audit=make_pipeline(StandardScaler(),PCA(n_components=min(10,len(audit_x)-int(np.ceil(len(audit_x)/3))-1),svd_solver='full'),SVC(C=1.0,kernel='rbf'))
  audit_cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+31*(fold+1))
  audit_scores=cross_val_score(audit,audit_x,audit_y,cv=audit_cv,scoring='balanced_accuracy',n_jobs=1);audit.fit(audit_x,audit_y)
  pca_train=pca.transform(scaler.transform(xt[:,transfer]));ref=pca_train[style_mask]; ref_labels=audit_y
  nn=NearestNeighbors(n_neighbors=min(6,len(ref))).fit(ref)
  # Exclude self in training-neighbor distance to set a descriptive OOD threshold.
  training_dist=nn.kneighbors(ref)[0][:,-1];ood95=float(np.quantile(training_dist,.95))
  if NEIGHBOR or ENSEMBLE: module_labels,_=base._make_modules(xt,names,SEED+fold)
  assert len(ids)==5
  source_positions=np.where(styles[te]==q3.SOURCE_STYLE)[0]
  for pos in source_positions[:1] if PILOT else source_positions:
   calls_before=predictor.calls;rows_before=predictor.rows
   gi=int(te[pos]);beer=int(beers[gi]);source=xs[pos].copy();orig=X[gi].copy();z=q3._empirical_to_gaussian(source[transfer][None,:],xref)[0];srcdist=float(q3._latent_target_distance(z[None,:],mu,cov)[0]); zot=mu+(z[None,:]-params['mu_source'])@params['transport'].T
   ot=source.copy();ot[transfer]=q3._gaussian_to_empirical(zot,xref)[0]
   if NEIGHBOR or ENSEMBLE:
    target_positions=np.where(st==q3.TARGET_STYLE)[0]; source_pc=pca.transform(scaler.transform(source[None,transfer]))[0];d_target=np.linalg.norm(pca_train[target_positions]-source_pc,axis=1);neighbor_positions=target_positions[np.argsort(d_target,kind='stable')[:6]]
    if len(neighbor_positions)<6: raise RuntimeError('six fold-local target neighbors required')
    importance=np.abs((np.median(xt[neighbor_positions],axis=0)-source)/scale) if NEIGHBOR else np.abs((ot-source)/scale)
   else: importance=np.abs((ot-source)/scale)
   importance[~free]=-np.inf;idx=np.argsort(-importance,kind='stable')[:N_COORD]
   if len(idx)!=N_COORD or not free[idx].all():raise RuntimeError('insufficient free coordinates')
   seed=SEED+(fold+1)*10000+beer;rng=np.random.default_rng(seed)
   # Candidate vector components are in training-scale units.
   extra_meta={}
   def project(vec, offset, types):
    candidates=np.repeat(source[None,:],len(vec),axis=0)
    if vec.shape[1]==len(names): candidates+=vec*scale
    else: candidates[:,idx]+=vec*scale[idx]
    meta=[{'candidate_id':offset+k,'evaluation_order':offset+k,'phase':types[k], 'coefficients_json':json.dumps(v.tolist()), 'coordinates_json':json.dumps(idx.tolist()),'source_seed':seed} for k,v in enumerate(vec)]
    for k,m in enumerate(meta): m.update(extra_meta.get(offset+k,{}))
    return base._project(candidates,source,orig,np.asarray([beer]),xt,med,names,derived,internal,predictor,targets,xref,mu,cov,scale,disc,pca,srcdist,fold,METHOD,ids,meta,scope)
   if TASK_LEGACY:
    sparse=q3._sparse_latent_optimize(z[None,:],zot,cov,l1=q3.TRANSFER_L1,target_weight=q3.TRANSFER_TARGET_WEIGHT,iterations=q3.TRANSFER_ITERATIONS)[0];raw_sparse=source.copy();raw_sparse[transfer]=q3._gaussian_to_empirical(sparse,xref)[0];raw_mean=q3._sparse_mean_transfer(source[None,:],xt[st==q3.TARGET_STYLE])[0];raw_mean[internal]=source[internal];legacy_dirs=np.asarray([ot-source,raw_sparse-source,raw_mean-source]);legacy=[]
    for k in range(600):
     candidate,meta_legacy=base._candidate_legacy(source,legacy_dirs,free,k,rng);legacy.append((candidate-source)/scale);extra_meta[k]=meta_legacy
    allrows,allfinal,_=project(np.asarray(legacy),0,['task_legacy_sparse']*600);lp=[];lp_info=[{'iteration':-1}];riskcols=[c for c in allrows[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')];J=np.zeros((10,N_COORD))
   elif ENSEMBLE:
    # Fixed-query heterogeneous allocation: exactly 128 + 144 + 164 + 164.
    vectors=np.zeros((2*N_COORD,N_COORD));ii=np.arange(N_COORD);vectors[2*ii,ii]=H;vectors[2*ii+1,ii]=-H
    probe_rows,probe_final,_=project(vectors,0,['central_difference']*128)
    riskcols=sorted(c for c in probe_rows[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_'))
    y=np.asarray([[r[c] for c in riskcols] for r in probe_rows]);J=(y[0::2]-y[1::2]).T/(2*H);dd=np.asarray([r['candidate_target_mahalanobis'] for r in probe_rows]);grad=(dd[0::2]-dd[1::2])/(2*H);lg=np.asarray(disc.decision_function(probe_final),float);lgrad=(lg[0::2]-lg[1::2])/(2*H);gu=grad/max(np.linalg.norm(grad),1e-12);lu=lgrad/max(np.linalg.norm(lgrad),1e-12)
    lp=[];lp_info=[]
    for radius in [.08,.15,.30,.60,1.0,1.5]:
     for wd,wl in [(1.,0.),(.7,.3),(.4,.6),(0.,1.)]:
      res=linprog(wd*gu-wl*lu,A_ub=J,b_ub=np.zeros(10),bounds=[(-radius,radius)]*N_COORD,method='highs')
      if res.success: lp.append(np.asarray(res.x,float));lp_info.append({'radius':radius,'iteration':len(lp)-1})
      else: lp.append(np.zeros(N_COORD));lp_info.append({'radius':radius,'iteration':-1})
    lv=[];lt=[]
    for v in lp:lv.append(v);lt.append('ensemble_lp')
    for v in lp:
     for fac in [.2,.4,.6,.8,1.2]:lv.append(v*fac);lt.append('ensemble_lp_backtrack')
    lp_rows,lp_final,_=project(np.asarray(lv),128,lt);assert len(lp_rows)==144
    # Rebuild the same source-specific 3-anchor old search from fold training;
    # no saved old candidates enter this budget.
    sparse=q3._sparse_latent_optimize(z[None,:],zot,cov,l1=q3.TRANSFER_L1,target_weight=q3.TRANSFER_TARGET_WEIGHT,iterations=q3.TRANSFER_ITERATIONS)[0];raw_sparse=source.copy();raw_sparse[transfer]=q3._gaussian_to_empirical(sparse,xref)[0];raw_mean=q3._sparse_mean_transfer(source[None,:],xt[st==q3.TARGET_STYLE])[0];raw_mean[internal]=source[internal];legacy_dirs=np.asarray([ot-source,raw_sparse-source,raw_mean-source]); legacy=[]
    for k in range(164):
     c,m=base._candidate_legacy(source,legacy_dirs,free,k,rng);legacy.append((c-source)/scale);extra_meta[272+k]=m
    legacy_rows,legacy_final,_=project(np.asarray(legacy),272,['ensemble_legacy_sparse']*164)
    groups=module_labels[idx];unique=sorted(set(groups.tolist()));masks=[np.ones(N_COORD,bool)]
    for t in range(6):
     m=np.isin(groups,[g for k,g in enumerate(unique) if (k+t)%6<3])
     if not m.any():m[np.arange(t,N_COORD,6)]=True
     masks.append(m)
    vv=[]
    for donor in neighbor_positions:
     direction=np.clip((xt[donor,idx]-source[idx])/scale[idx],-1.5,1.5)
     for mask in masks:
      for step in [.2,.4,.7,1.]:
       if len(vv)>=164:break
       k=len(vv);vv.append(direction*mask*step);extra_meta[436+k]={'training_donor_index':int(tr[donor]),'neighbor_step':step,'mask_coordinates':int(mask.sum())}
    neighbor_rows,neighbor_final,_=project(np.asarray(vv),436,['ensemble_train_neighbor']*164)
    allrows=probe_rows+lp_rows+legacy_rows+neighbor_rows;allfinal=np.vstack([probe_final,lp_final,legacy_final,neighbor_final]);assert len(allrows)==600
   elif NEIGHBOR:
    # 384 training-neighbor/module interpolation candidates; all source and
    # reference spectra use the fold-only imputer, PCA and graph communities.
    groups=module_labels[idx];unique=sorted(set(groups.tolist()));masks=[np.ones(N_COORD,bool)]
    for t in range(7):
     pick=[g for k,g in enumerate(unique) if (k+t)%7 < 3]
     m=np.isin(groups,pick)
     if not m.any(): m[np.arange(t,N_COORD,7)]=True
     masks.append(m)
    vecs=[]
    for donor in neighbor_positions:
     direction=np.clip((xt[donor,idx]-source[idx])/scale[idx],-1.5,1.5)
     for mask in masks:
      for step in [.125,.25,.375,.5,.625,.75,.875,1.]:
       v=direction*mask*step;k=len(vecs);vecs.append(v);extra_meta[k]={'training_donor_index':int(tr[donor]),'neighbor_step':step,'mask_coordinates':int(mask.sum())}
    vectors=np.asarray(vecs);assert len(vectors)==384
    probe_rows,probe_final,_=project(vectors,0,['train_neighbor_mix']*384)
    ranked=sorted(range(384),key=lambda k:base._rank_violation(probe_rows[k]))[:8]
    proposals=[]
    for k in range(216):
     origin=ranked[k%len(ranked)]; anchor=vectors[origin];radius=[.03,.06,.12,.24][(k//len(ranked))%4]
     if k<24: v=anchor*[.5,.75,1.25][k//8]
     else:
      noise=rng.normal(size=N_COORD);noise/=max(np.linalg.norm(noise),1e-12);v=anchor+noise*radius*np.sqrt(N_COORD)
     proposals.append(np.clip(v,-1.5,1.5));extra_meta[384+k]={'seed_candidate':int(origin),'repair_radius':float(radius)}
    proposal_rows,proposal_final,_=project(np.asarray(proposals),384,['risk_repair_neighborhood']*216)
    allrows=probe_rows+proposal_rows;allfinal=np.vstack([probe_final,proposal_final]);lp=[];lp_info=[{'iteration':-1}];riskcols=[c for c in allrows[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')];J=np.zeros((10,N_COORD))
   else:
    vectors=np.zeros((2*N_COORD,N_COORD));ii=np.arange(N_COORD);vectors[2*ii,ii]=H;vectors[2*ii+1,ii]=-H
    probe_rows,probe_final,_=project(vectors,0,['central_difference']*128)
    riskcols=[c for c in probe_rows[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')]; riskcols=sorted(riskcols)
    if len(riskcols)!=10:raise RuntimeError('expected ten risk responses')
    y=np.asarray([[r[c] for c in riskcols] for r in probe_rows]);J=(y[0::2]-y[1::2]).T/(2*H);dist=np.asarray([r['candidate_target_mahalanobis'] for r in probe_rows]);grad=(dist[0::2]-dist[1::2])/(2*H)
    # Semantic objective is the training-fold PCA/logistic decision logit;
    # its derivative is measured on the same 128 projected probes.
    logit=np.asarray(disc.decision_function(probe_final),float); logit_grad=(logit[0::2]-logit[1::2])/(2*H)
    # A_ub uses the local Jacobian only to propose, never to establish feasibility.
    # 48 LP solves span trust regions and objective perturbations; unused or
    # failed solutions do not consume Q1 budget. A fixed random seed supplies
    # neighborhood perturbations and backtracking for the remaining evaluations.
    lp=[];lp_info=[]
    gnorm=max(float(np.linalg.norm(grad)),1e-12)
    for radius in [.08,.15,.30,.60,1.0,1.5]:
     for iteration in range(16 if MIXED else 8):
      noise=rng.normal(size=N_COORD);noise*=gnorm/max(np.linalg.norm(noise),1e-12)
      # Deterministic trade-offs include pure distance, pure semantic gain,
      # and balanced objectives; noise explores distinct cone faces.
      gunit=grad/max(np.linalg.norm(grad),1e-12); lunit=logit_grad/max(np.linalg.norm(logit_grad),1e-12)
      weights=[(1.,0.),(.8,.2),(.6,.4),(.4,.6),(.2,.8),(0.,1.),(.5,.5),(.5,.5)]
      if MIXED and iteration<8:
       objective=grad+(0 if iteration==0 else [.05,.15,.3,.6,.9,1.2,1.8][iteration-1])*noise
      else:
       j=iteration-8 if MIXED else iteration
       wd,wl=weights[j]; objective=wd*gunit-wl*lunit+(0 if j<6 else .15*noise/gnorm)
      result=linprog(objective,A_ub=J,b_ub=np.zeros(10),bounds=[(-radius,radius)]*N_COORD,method='highs')
      if result.success and np.isfinite(result.x).all():lp.append(np.asarray(result.x,float));lp_info.append({'radius':radius,'iteration':iteration})
    if not lp: lp=[np.zeros(N_COORD)];lp_info=[{'radius':0,'iteration':-1}]
    proposals=[];types=[]
    # Include each successful LP solution, then backtracks, then local perturbations.
    for v in lp[:(96 if MIXED else 48)]:proposals.append(v);types.append('linear_program')
    for v in lp[:(96 if MIXED else 48)]:
     for factor in (.25,.5,.75):proposals.append(v*factor);types.append('lp_backtrack')
    while len(proposals)<472:
     k=len(proposals);v=lp[k%len(lp)]; radius=[.03,.06,.12,.24][(k//len(lp))%4];pert=rng.normal(size=N_COORD);pert/=max(np.linalg.norm(pert),1e-12);pert*=radius*np.sqrt(N_COORD)
     proposals.append(np.clip(v+pert,-1.5,1.5));types.append('trust_neighborhood')
    proposals=np.asarray(proposals[:472]);types=types[:472]
    proposal_rows,proposal_final,_=project(proposals,128,types);allrows=probe_rows+proposal_rows;allfinal=np.vstack([probe_final,proposal_final]);assert len(allrows)==600
   # Audit only after all candidates have been generated and evaluated; its
   # scores are not consulted by the search or the optimizer-based selector.
   all_logits=np.asarray(disc.decision_function(np.vstack([source,allfinal])),float); audit_dec=np.asarray(audit.decision_function(np.vstack([source,allfinal])),float)
   all_pc=pca.transform(scaler.transform(np.vstack([source,allfinal])[:,transfer])); distances,neighbors=nn.kneighbors(all_pc); neighbor_target=ref_labels[neighbors].mean(axis=1)
   for k,r in enumerate(allrows):
    r['optimizer_logit_source']=float(all_logits[0]);r['optimizer_logit_after']=float(all_logits[k+1]);r['optimizer_logit_gain']=float(all_logits[k+1]-all_logits[0])
    r['audit_svm_decision_source']=float(audit_dec[0]);r['audit_svm_decision_after']=float(audit_dec[k+1]);r['audit_svm_gain']=float(audit_dec[k+1]-audit_dec[0]);r['audit_svm_cv_balanced_accuracy']=float(audit_scores.mean())
    r['audit_neighbor_target_ratio_source']=float(neighbor_target[0]);r['audit_neighbor_target_ratio_after']=float(neighbor_target[k+1]);r['audit_neighbor_target_ratio_gain']=float(neighbor_target[k+1]-neighbor_target[0]);r['audit_knn_distance_source']=float(distances[0,-1]);r['audit_knn_distance_after']=float(distances[k+1,-1]);r['audit_ood95_train_loo']=ood95;r['audit_ood_after']=bool(distances[k+1,-1]>ood95)
   rows.extend(allrows);spectra.append(allfinal);feasible=[k for k,r in enumerate(allrows) if r['strict_feasible']];best=min(feasible,key=lambda k:(allrows[k]['candidate_target_mahalanobis'],-allrows[k]['movement_mean_abs_training_scale'],k)) if feasible else None
   chosen=allfinal[best] if best is not None else source.copy();before=len(ends);base._endpoint(ends,scope=scope,fold=fold,beer=beer,method=METHOD,source=source,selected=chosen,selected_row=allrows[best] if best is not None else None,predictor=predictor,targets=targets,internal=internal,names=names,xtrain=xt,transfer=transfer,scaler=scaler,pca=pca,trip=trip,disc=disc,disc_cv=(cvmean,cvmin),candidate_rows=allrows)
   # Preserve the distance-only endpoint and separately select a semantic
   # non-decrease endpoint; neither selection uses the independent audits.
   semantic=[k for k in feasible if allrows[k]['optimizer_logit_gain']>=-base.TOL]
   sem_best=min(semantic,key=lambda k:(allrows[k]['candidate_target_mahalanobis'],-allrows[k]['optimizer_logit_gain'],k)) if semantic else None
   sem_chosen=allfinal[sem_best] if sem_best is not None else source.copy()
   base._endpoint(semantic_ends,scope=scope,fold=fold,beer=beer,method=METHOD,source=source,selected=sem_chosen,selected_row=allrows[sem_best] if sem_best is not None else None,predictor=predictor,targets=targets,internal=internal,names=names,xtrain=xt,transfer=transfer,scaler=scaler,pca=pca,trip=trip,disc=disc,disc_cv=(cvmean,cvmin),candidate_rows=allrows)
   # Pareto is descriptive on strict candidates for distance, semantic gain,
   # and movement; independent audits are excluded from the frontier.
   for k in feasible:
    r=allrows[k]; dominated=any((allrows[j]['target_distance_reduction']>=r['target_distance_reduction'] and allrows[j]['optimizer_logit_gain']>=r['optimizer_logit_gain'] and allrows[j]['movement_mean_abs_training_scale']<=r['movement_mean_abs_training_scale'] and (allrows[j]['target_distance_reduction']>r['target_distance_reduction'] or allrows[j]['optimizer_logit_gain']>r['optimizer_logit_gain'] or allrows[j]['movement_mean_abs_training_scale']<r['movement_mean_abs_training_scale'])) for j in feasible if j!=k)
    if not dominated: pareto_rows.append({'scope':scope,'fold':fold,'beer':beer,'candidate_id':r['candidate_id'],'target_distance_reduction':r['target_distance_reduction'],'optimizer_logit_gain':r['optimizer_logit_gain'],'movement_mean_abs_training_scale':r['movement_mean_abs_training_scale']})
   for ep_row, pick in [(ends[before],best),(semantic_ends[-1],sem_best)]:
    ep_row['optimizer_logit_source']=float(all_logits[0]);ep_row['optimizer_logit_after']=float(all_logits[pick+1] if pick is not None else all_logits[0]);ep_row['audit_svm_decision_source']=float(audit_dec[0]);ep_row['audit_svm_decision_after']=float(audit_dec[pick+1] if pick is not None else audit_dec[0]);ep_row['audit_svm_cv_balanced_accuracy']=float(audit_scores.mean());ep_row['audit_neighbor_target_ratio_source']=float(neighbor_target[0]);ep_row['audit_neighbor_target_ratio_after']=float(neighbor_target[pick+1] if pick is not None else neighbor_target[0]);ep_row['audit_knn_distance_source']=float(distances[0,-1]);ep_row['audit_knn_distance_after']=float(distances[pick+1,-1] if pick is not None else distances[0,-1]);ep_row['audit_ood95_train_loo']=ood95
   end=ends[before];end['source_row_index']=gi;end['source_seed']=int(seed);end['source_missing_features_json']=json.dumps([str(names[j]) for j in np.where(~np.isfinite(orig))[0]],ensure_ascii=False)
   for defect in q3.DEFECTS:
    j=q3._find_feature(names,defect);end[f'source_missing_{defect}']=bool(j is not None and not np.isfinite(orig[j]))
   semantic_ends[-1].update({k:v for k,v in end.items() if k in ['source_row_index','source_seed','source_missing_features_json'] or k.startswith('source_missing_')})
   selectedvec=np.zeros(N_COORD) if best is None else np.asarray(json.loads(allrows[best]['coefficients_json']));selectedvec=selectedvec[idx] if len(selectedvec)==len(names) else selectedvec
   for k,j in enumerate(idx):coefs.append({'scope':scope,'fold':fold,'beer':beer,'method':METHOD,'feature':names[j],'feature_index':int(j),'coefficient_train_scale':float(selectedvec[k]),'training_scale':float(scale[j]),'ot_abs_scaled':float(importance[j])})
   diagnostics.append({'fold':fold,'beer':beer,'source_row_index':gi,'seed':int(seed),'train_indices':tr.tolist(),'test_indices':te.tolist(),'predictor':model_name,'coordinate_count':N_COORD,'central_difference_h_training_scale':None if (NEIGHBOR or TASK_LEGACY) else H,'n_probe_candidates':(0 if TASK_LEGACY else (384 if NEIGHBOR else 128)),'n_other_candidates':(600 if TASK_LEGACY else (216 if NEIGHBOR else 472)),'stage_allocation':({'central_probe':128,'lp_and_backtrack':144,'legacy_sparse':164,'train_neighbor':164} if ENSEMBLE else None),'q1_predict_calls_actual':predictor.calls-calls_before,'q1_predict_rows_actual':predictor.rows-rows_before,'audit_svm_cv_balanced_accuracy_mean':float(audit_scores.mean()),'audit_svm_cv_balanced_accuracy_min':float(audit_scores.min()),'lp_successful_solves':len(lp) if lp_info[0]['iteration']!=-1 else 0,'risk_names':riskcols,'jacobian_rank':None if (NEIGHBOR or TASK_LEGACY) else int(np.linalg.matrix_rank(J)),'training_neighbor_indices':tr[neighbor_positions].tolist() if (NEIGHBOR or ENSEMBLE) else [],'source_target_distance':srcdist})
  pd.DataFrame(ends).to_csv(OUT/'q3v3_endpoints_partial.csv',index=False);(OUT/'progress.json').write_text(json.dumps({'status':'running','finished_fold':fold,'n_candidates':len(rows)},indent=2),encoding='utf-8')
 cand=pd.DataFrame(rows);ep=pd.DataFrame(ends);cand.to_csv(OUT/'q3v3_candidates.csv',index=False);ep.to_csv(OUT/'q3v3_endpoints.csv',index=False);pd.DataFrame(coefs).to_csv(OUT/'q3v3_coefficients.csv',index=False);pd.DataFrame(semantic_ends).to_csv(OUT/'q3v4_semantic_endpoints.csv',index=False);pd.DataFrame(pareto_rows).to_csv(OUT/'q3v4_pareto.csv',index=False);np.savez_compressed(OUT/'q3v3_candidate_spectra.npz',candidate_spectra=np.vstack(spectra),feature_names=names,candidate_row=np.arange(len(cand),dtype=np.int32))
 ep.groupby(['scope','method'],as_index=False).agg(n_source_beers=('beer','nunique'),n_strict_nonzero=('strict_nonzero','sum'),strict_nonzero_rate=('strict_nonzero','mean')).to_csv(OUT/'q3v3_summary.csv',index=False)
 metadata={'status':'complete','analysis':('post-hoc full-data design; not OOF or confirmatory' if FULL else 'post-hoc coordinate cone; not confirmatory'),'seed':SEED,'budget_per_source_method':600,'candidate_evaluations':len(cand),'endpoints':len(ep),'runtime_s':time.perf_counter()-start,'protocol':('128 probes + 144 LP/backtracks + 164 new legacy candidates + 164 new training-neighbor candidates; all real Q1 evaluations' if ENSEMBLE else '64 coordinates selected from train-fold target-neighbor median displacement; 384 train-neighbor module/interpolation spectra and 216 risk-ranked local repairs, all exact Q1 checks' if NEIGHBOR else '64 highest absolute source OT displacement / training scale among free coordinates; 128 true central probes at ±0.03 scale, 472 exact Q1 checks of LP, backtracking and local proposals; LP uses actual 10-risk Jacobian and distance gradient'),'q1_accounting':'600 scored candidate spectra per source; counted predictor calls and rows including source-baseline and endpoint replays are in diagnostics.', 'semantic_design':('Training target neighbors guide generation and PCA logistic logit defines one endpoint selection; SVM and neighbor ratio/distance are audit only and do not determine nearest donor or selection.' if NEIGHBOR else 'PCA logistic logit is optimized; fold-trained RBF SVM and PCA nearest-neighbor estimates are audit only and never affect search or selection.'),'mixed_distance_semantic':MIXED,'neighbor_path':NEIGHBOR,'heterogeneous_ensemble':ENSEMBLE,'diagnostics':diagnostics}
 (OUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'progress.json').write_text(json.dumps({'status':'complete','n_candidates':len(cand)},indent=2),encoding='utf-8');print(json.dumps({'status':'complete','candidates':len(cand),'endpoints':len(ep),'elapsed_s':metadata['runtime_s']}))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=20261028);parser.add_argument('--full-data',action='store_true');parser.add_argument('--mixed',action='store_true');parser.add_argument('--neighbor',action='store_true');parser.add_argument('--ensemble',action='store_true');parser.add_argument('--out-dir',type=Path,required=True);args=parser.parse_args()
 SEED=args.seed;FULL=args.full_data;MIXED=args.mixed;NEIGHBOR=args.neighbor;ENSEMBLE=args.ensemble;METHOD='ensemble_v4' if ENSEMBLE else ('neighbor_module_v4' if NEIGHBOR else METHOD);OUT=args.out_dir.resolve();run()
