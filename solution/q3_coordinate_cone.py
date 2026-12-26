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
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data

OUT=Path(__file__).resolve().parent/'optimization_v3/q3/coordinate_cone_exploratory'
PILOT=os.environ.get('Q3_CONE_PILOT')=='1'
if PILOT: OUT=OUT/'pilot'
SEED=20261028
FULL=False
METHOD='coordinate_cone_exploratory'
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
 splits=np.load(ARTIFACTS/'splits.npz');rows=[];ends=[];spectra=[];coefs=[];diagnostics=[]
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
  assert len(ids)==5
  source_positions=np.where(styles[te]==q3.SOURCE_STYLE)[0]
  for pos in source_positions[:1] if PILOT else source_positions:
   calls_before=predictor.calls;rows_before=predictor.rows
   gi=int(te[pos]);beer=int(beers[gi]);source=xs[pos].copy();orig=X[gi].copy();z=q3._empirical_to_gaussian(source[transfer][None,:],xref)[0];srcdist=float(q3._latent_target_distance(z[None,:],mu,cov)[0]); zot=mu+(z[None,:]-params['mu_source'])@params['transport'].T
   ot=source.copy();ot[transfer]=q3._gaussian_to_empirical(zot,xref)[0];importance=np.abs((ot-source)/scale);importance[~free]=-np.inf;idx=np.argsort(-importance,kind='stable')[:N_COORD]
   if len(idx)!=N_COORD or not free[idx].all():raise RuntimeError('insufficient free coordinates')
   seed=SEED+(fold+1)*10000+beer;rng=np.random.default_rng(seed)
   # Candidate evaluations 0..127: central differences after the exact projection.
   vectors=np.zeros((2*N_COORD,N_COORD));ii=np.arange(N_COORD);vectors[2*ii,ii]=H;vectors[2*ii+1,ii]=-H
   def project(vec, offset, types):
    candidates=np.repeat(source[None,:],len(vec),axis=0);candidates[:,idx]+=vec*scale[idx]
    meta=[{'candidate_id':offset+k,'evaluation_order':offset+k,'phase':types[k], 'coefficients_json':json.dumps(v.tolist()), 'coordinates_json':json.dumps(idx.tolist()),'source_seed':seed} for k,v in enumerate(vec)]
    return base._project(candidates,source,orig,np.asarray([beer]),xt,med,names,derived,internal,predictor,targets,xref,mu,cov,scale,disc,pca,srcdist,fold,METHOD,ids,meta,scope)
   probe_rows,probe_final,_=project(vectors,0,['central_difference']*128)
   riskcols=[c for c in probe_rows[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')]; riskcols=sorted(riskcols)
   if len(riskcols)!=10:raise RuntimeError('expected ten risk responses')
   y=np.asarray([[r[c] for c in riskcols] for r in probe_rows]);J=(y[0::2]-y[1::2]).T/(2*H);dist=np.asarray([r['candidate_target_mahalanobis'] for r in probe_rows]);grad=(dist[0::2]-dist[1::2])/(2*H)
   # A_ub uses the local Jacobian only to propose, never to establish feasibility.
   # 48 LP solves span trust regions and objective perturbations; unused or
   # failed solutions do not consume Q1 budget. A fixed random seed supplies
   # neighborhood perturbations and backtracking for the remaining evaluations.
   lp=[];lp_info=[]
   gnorm=max(float(np.linalg.norm(grad)),1e-12)
   for radius in [.08,.15,.30,.60,1.0,1.5]:
    for iteration in range(8):
     noise=rng.normal(size=N_COORD);noise*=gnorm/max(np.linalg.norm(noise),1e-12)
     objective=grad+(0 if iteration==0 else [.05,.15,.3,.6,.9,1.2,1.8][iteration-1])*noise
     result=linprog(objective,A_ub=J,b_ub=np.zeros(10),bounds=[(-radius,radius)]*N_COORD,method='highs')
     if result.success and np.isfinite(result.x).all():lp.append(np.asarray(result.x,float));lp_info.append({'radius':radius,'iteration':iteration})
   if not lp: lp=[np.zeros(N_COORD)];lp_info=[{'radius':0,'iteration':-1}]
   proposals=[];types=[]
   # Include each successful LP solution, then backtracks, then local perturbations.
   for v in lp[:48]:proposals.append(v);types.append('linear_program')
   for v in lp[:48]:
    for factor in (.25,.5,.75):proposals.append(v*factor);types.append('lp_backtrack')
   while len(proposals)<472:
    k=len(proposals);v=lp[k%len(lp)]; radius=[.03,.06,.12,.24][(k//len(lp))%4];pert=rng.normal(size=N_COORD);pert/=max(np.linalg.norm(pert),1e-12);pert*=radius*np.sqrt(N_COORD)
    proposals.append(np.clip(v+pert,-1.5,1.5));types.append('trust_neighborhood')
   proposals=np.asarray(proposals[:472]);types=types[:472]
   proposal_rows,proposal_final,_=project(proposals,128,types);allrows=probe_rows+proposal_rows;allfinal=np.vstack([probe_final,proposal_final]);assert len(allrows)==600
   rows.extend(allrows);spectra.append(allfinal);feasible=[k for k,r in enumerate(allrows) if r['strict_feasible']];best=min(feasible,key=lambda k:(allrows[k]['candidate_target_mahalanobis'],-allrows[k]['movement_mean_abs_training_scale'],k)) if feasible else None
   chosen=allfinal[best] if best is not None else source.copy();before=len(ends);base._endpoint(ends,scope=scope,fold=fold,beer=beer,method=METHOD,source=source,selected=chosen,selected_row=allrows[best] if best is not None else None,predictor=predictor,targets=targets,internal=internal,names=names,xtrain=xt,transfer=transfer,scaler=scaler,pca=pca,trip=trip,disc=disc,disc_cv=(cvmean,cvmin),candidate_rows=allrows)
   end=ends[before];end['source_row_index']=gi;end['source_seed']=int(seed);end['source_missing_features_json']=json.dumps([str(names[j]) for j in np.where(~np.isfinite(orig))[0]],ensure_ascii=False)
   for defect in q3.DEFECTS:
    j=q3._find_feature(names,defect);end[f'source_missing_{defect}']=bool(j is not None and not np.isfinite(orig[j]))
   selectedvec=np.zeros(N_COORD) if best is None else np.asarray(json.loads(allrows[best]['coefficients_json']))
   for k,j in enumerate(idx):coefs.append({'scope':scope,'fold':fold,'beer':beer,'method':METHOD,'feature':names[j],'feature_index':int(j),'coefficient_train_scale':float(selectedvec[k]),'training_scale':float(scale[j]),'ot_abs_scaled':float(importance[j])})
   diagnostics.append({'fold':fold,'beer':beer,'source_row_index':gi,'seed':int(seed),'train_indices':tr.tolist(),'test_indices':te.tolist(),'predictor':model_name,'coordinate_count':N_COORD,'central_difference_h_training_scale':H,'n_probe_candidates':128,'n_other_candidates':472,'q1_predict_calls_actual':predictor.calls-calls_before,'q1_predict_rows_actual':predictor.rows-rows_before,'lp_successful_solves':len(lp) if lp_info[0]['iteration']!=-1 else 0,'risk_names':riskcols,'jacobian_rank':int(np.linalg.matrix_rank(J)),'source_target_distance':srcdist})
  pd.DataFrame(ends).to_csv(OUT/'q3v3_endpoints_partial.csv',index=False);(OUT/'progress.json').write_text(json.dumps({'status':'running','finished_fold':fold,'n_candidates':len(rows)},indent=2),encoding='utf-8')
 cand=pd.DataFrame(rows);ep=pd.DataFrame(ends);cand.to_csv(OUT/'q3v3_candidates.csv',index=False);ep.to_csv(OUT/'q3v3_endpoints.csv',index=False);pd.DataFrame(coefs).to_csv(OUT/'q3v3_coefficients.csv',index=False);np.savez_compressed(OUT/'q3v3_candidate_spectra.npz',candidate_spectra=np.vstack(spectra),feature_names=names,candidate_row=np.arange(len(cand),dtype=np.int32))
 ep.groupby(['scope','method'],as_index=False).agg(n_source_beers=('beer','nunique'),n_strict_nonzero=('strict_nonzero','sum'),strict_nonzero_rate=('strict_nonzero','mean')).to_csv(OUT/'q3v3_summary.csv',index=False)
 metadata={'status':'complete','analysis':('post-hoc full-data design; not OOF or confirmatory' if FULL else 'post-hoc coordinate cone; not confirmatory'),'seed':SEED,'budget_per_source_method':600,'candidate_evaluations':len(cand),'endpoints':len(ep),'runtime_s':time.perf_counter()-start,'protocol':'64 highest absolute source OT displacement / training scale among free coordinates; 128 true central probes at ±0.03 scale, 472 exact Q1 checks of LP, backtracking and local proposals; LP uses actual 10-risk Jacobian and distance gradient','q1_accounting':'600 scored candidate spectra per source; counted predictor calls and rows including source-baseline and endpoint replay are in diagnostics.','diagnostics':diagnostics}
 (OUT/'metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'progress.json').write_text(json.dumps({'status':'complete','n_candidates':len(cand)},indent=2),encoding='utf-8');print(json.dumps({'status':'complete','candidates':len(cand),'endpoints':len(ep),'elapsed_s':metadata['runtime_s']}))
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('--seed',type=int,default=20261028);parser.add_argument('--full-data',action='store_true');parser.add_argument('--out-dir',type=Path,required=True);args=parser.parse_args()
 SEED=args.seed;FULL=args.full_data;OUT=args.out_dir.resolve();run()
