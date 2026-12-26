"""V5 strict style-guided low-dimensional Sobol/CEM/pattern research."""
import argparse,hashlib,json,time
from pathlib import Path
import joblib,numpy as np,pandas as pd
from scipy.stats import qmc
from scipy.optimize import linprog
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data

ROOT=Path(__file__).resolve().parent; OUT=ROOT/'optimization_v5/q3'; SEED=20261028; BOUNDED=False; TOL=1e-8; PILOT=[230,209,119,90,124]
class CountingPredictor:
 def __init__(self,model):self.model=model;self.calls=0;self.rows=0
 def predict(self,x):self.calls+=1;self.rows+=len(x);return self.model.predict(x)
 def __getattr__(self,key):return getattr(self.model,key)

def orthobasis(vectors,free,scale,maxdims=8):
 out=[];reasons=[]
 for name,raw in vectors:
  v=np.asarray(raw,float)/scale;v[~free]=0.;orig=np.linalg.norm(v)
  if not np.isfinite(orig) or orig<1e-10:continue
  for q in out:v-=q*np.dot(q,v)
  norm=np.linalg.norm(v)
  if norm<=orig*1e-5:continue
  out.append(v/norm);reasons.append(name)
  if len(out)==maxdims:break
 if len(out)<2:raise RuntimeError('insufficient independent training directions')
 return np.stack(out)*scale[None,:]*.75,reasons

def rank(r):
 return (not r['search_feasible'],int(not r['trust_pass']),r['raw_mean_violation_count']+r['upper_guard_violation_count'],r['chemical_violation_count'],r['max_sensory_violation'],-r['style_a_gain'],-r['target_distance_reduction'],r['candidate_id'])

def frontier(records):
 ok=[i for i,r in enumerate(records) if r['search_feasible'] and r['style_a_gain']>TOL]
 front=[]
 for i in ok:
  a=records[i];v=np.array([a['target_distance_reduction'],a['style_a_gain'],-a['movement_mean_abs_training_scale'],-a['trust_nn_distance']]);dominated=False
  for j in ok:
   if i==j:continue
   b=records[j];w=np.array([b['target_distance_reduction'],b['style_a_gain'],-b['movement_mean_abs_training_scale'],-b['trust_nn_distance']]);
   if np.all(w>=v) and np.any(w>v):dominated=True;break
  if not dominated:front.append(i)
 return front

def run(pilot,seed):
 started=time.perf_counter();out=OUT/('v5b_pilot' if BOUNDED and pilot else ('v5b_main' if BOUNDED else ('pilot' if pilot else 'main')));out.mkdir(parents=True,exist_ok=True);(out/'progress.json').write_text(json.dumps({'status':'running','pilot':pilot,'seed':seed}),encoding='utf-8')
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);beers=d['beers'];splits=np.load(ARTIFACTS/'splits.npz');rows=[];ends=[];spectra=[];pareto=[];diagnostics=[];basis_rows=[]
 for fold in range(3):
  tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);test=np.where(np.isfinite(X[te]),X[te],med);sty=styles[tr];predictor=CountingPredictor(joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib'));internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([i for i in range(len(names)) if i not in set(internal)],int);xref=train[:,transfer];zref=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zref[sty==q3.SOURCE_STYLE],zref[sty==q3.TARGET_STYLE],zref,q3.OUTER_TRANSFER_KAPPA);mu=par['mu_target'];cov=par['cov_target'];scale=q3._training_scale(train)
  _,derived_all=q3._derived_spec(names);sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(train,names,sorted(set(derived_all+internal.tolist())),choice);free=np.ones(len(names),bool);free[internal]=False;free[list(derived)]=False
  a,cvmean,cvmin=base._fit_discriminator(train,sty,seed+31*(fold+1));scaler=StandardScaler().fit(train[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(scaler.transform(train[:,transfer]));ref=pca.transform(scaler.transform(train[:,transfer]));nn=NearestNeighbors(n_neighbors=2).fit(ref);nn_limit=float(np.quantile(nn.kneighbors(ref)[0][:,1],.95));lw=LedoitWolf().fit(ref);precision=lw.precision_;delta=ref-lw.location_;train_maha=np.einsum('ij,jk,ik->i',delta,precision,delta);maha_limit=float(np.quantile(train_maha,.975));target=sty==q3.TARGET_STYLE;target_train=ref[target];target_positions=np.where(target)[0];target_distance=q3._latent_target_distance(zref[target],mu,cov);distance_scale=max(float(np.std(target_distance)),1e-6);a_scale=max(float(np.std(a.decision_function(train))),1e-6);labels,_=base._make_modules(train,names,seed+fold)
  raw_lo=np.quantile(train,.005,axis=0);raw_hi=np.quantile(train,.995,axis=0);source_positions=[i for i in np.where(styles[te]==q3.SOURCE_STYLE)[0] if not pilot or int(beers[te[i]]) in PILOT];frozen=[]
  for pos in source_positions:
   source_start=time.perf_counter();startcalls=predictor.calls;startrows=predictor.rows;gi=int(te[pos]);beer=int(beers[gi]);source=test[pos].copy();orig=X[gi];s_z=q3._empirical_to_gaussian(source[transfer][None,:],xref)[0];source_dist=float(q3._latent_target_distance(s_z[None,:],mu,cov)[0]);otz=mu+(s_z[None,:]-par['mu_source'])@par['transport'].T;ot=source.copy();ot[transfer]=q3._gaussian_to_empirical(otz,xref)[0];source_pc=pca.transform(scaler.transform(source[None,transfer]))[0];target_pc=ref[target_positions];donor_idx=int(target_positions[np.argmin(np.linalg.norm(target_pc-source_pc,axis=1))]);center=np.median(train[target],axis=0)-source;grad=(a[2].coef_[0]@a[1].components_)/a[0].scale_;vectors=[('target_center',center),('source_ot',ot-source),('nearest_target',train[donor_idx]-source),('style_A_gradient',grad*scale**2)]
  # Train-only signed chemical communities partition the target displacement.
   for lab in sorted(set(labels)-{-1})[:3]:
    v=np.zeros(len(names));v[labels==lab]=center[labels==lab];vectors.append((f'module_{lab}',v))
   # Extra training PC directions ensure rank without held-out test labels.
   for k in range(3):
    v=np.zeros(len(names));v[transfer]=pca.components_[k]*scaler.scale_;vectors.append((f'train_pc_{k}',v))
   B,basis_names=orthobasis(vectors,free,scale);nd=len(B);train_displacements=(train[target]-np.median(train[sty==q3.SOURCE_STYLE],axis=0))/scale;train_radius_q25=max(float(np.quantile(np.linalg.norm(train_displacements[:,free],axis=1),.25)),1e-6);radii=train_radius_q25*np.array([.05,.1,.2,.4]);rng=np.random.default_rng(seed+(fold+1)*10000+beer);bound_lo=np.minimum(raw_lo,source);bound_hi=np.maximum(raw_hi,source);src_pc=source_pc;src_nn=float(nn.kneighbors(source_pc[None,:],n_neighbors=1)[0][0,0]);sd=source_pc-lw.location_;src_maha=float(sd@precision@sd);src_a=float(a.decision_function(source[None,:])[0]);risk_ids=np.asarray([j for j,t in enumerate(targets) if t.lower() in {v.lower() for v in q3.SENSORY_DEFECTS}],int)
   for k,label in enumerate(basis_names):
    for j in np.where(np.abs(B[k])>1e-12)[0]:basis_rows.append({'fold':fold,'beer':beer,'basis_index':k,'basis_label':label,'feature':names[j],'direction_raw':float(B[k,j])})
   def evaluate(z,offset,phase,raw_sobol=None):
    before=time.perf_counter();candidate=source+z@B;candidate=np.clip(candidate,bound_lo,bound_hi);candidate[:,~free]=source[~free];metadata=[{'candidate_id':offset+i,'evaluation_order':offset+i,'phase':phase,'coefficients_json':json.dumps(z[i].tolist()),'source_seed':int(seed+(fold+1)*10000+beer)} for i in range(len(z))]
    if raw_sobol is not None:
     for i,m in enumerate(metadata): m['sobol_raw_json']=json.dumps(raw_sobol[i].tolist())
    rr,final,raw=base._project(candidate,source,orig,np.asarray([beer]),train,med,names,derived,internal,predictor,targets,xref,mu,cov,scale,a,pca,source_dist,fold,'style_safe_v5',risk_ids,metadata,'outer_oof')
    pcs=pca.transform(scaler.transform(final[:,transfer]));nn_d=nn.kneighbors(pcs,n_neighbors=1)[0][:,0];dd=pcs-lw.location_;maha=np.einsum('ij,jk,ik->i',dd,precision,dd);logit=a.decision_function(final);finite=np.isfinite(final).all(axis=1)
    for i,r in enumerate(rr):
     r['v3_strict_feasible']=r.pop('strict_feasible');r['finite_spectrum']=bool(finite[i]);r['trust_nn_distance']=float(nn_d[i]);r['trust_nn_limit']=nn_limit;r['trust_mahalanobis_sq']=float(maha[i]);r['trust_mahalanobis_sq_limit']=maha_limit;r['within_fold_bounds']=bool(np.all(final[i]>=bound_lo-TOL) and np.all(final[i]<=bound_hi+TOL));r['trust_pass']=bool(finite[i] and r['within_fold_bounds'] and nn_d[i]<=nn_limit+TOL and maha[i]<=maha_limit+TOL);r['style_a_source']=src_a;r['style_a_after']=float(logit[i]);r['style_a_gain']=float(logit[i]-src_a);r['search_feasible']=bool(r['v3_strict_feasible'] and r['trust_pass']);r['distance_scale_train']=distance_scale;r['style_a_scale_train']=a_scale
    return rr,final,time.perf_counter()-before
   if BOUNDED:
    # Axis probes are genuine Q1 calls and part of the 600 budget.
    axis=[]
    for k in range(64):
     v=np.zeros(nd);v[(k//8)%nd]=((-1.) if k%2==0 else 1.)*radii[(k//2)%4]/.75;axis.append(v)
    Zaxis=np.asarray(axis);ra,fa,ta=evaluate(Zaxis,0,'axis');allrows=list(ra);allfinal=[fa];allz=[Zaxis];stage_times={'axis':ta}
    # Preserve 256 raw Sobol draws and store them, while transforming their
    # direction/radius to the train-only radial design.
    U=2*qmc.Sobol(d=nd,scramble=True,seed=seed+(fold+1)*10000+beer).random_base2(8)-1;den=np.maximum(np.linalg.norm(U,axis=1),1e-12);Z=U/den[:,None]*(radii[np.arange(256)%4]/.75)[:,None];rr,ff,t=evaluate(Z,64,'sobol_radial',U);stage_times['sobol_radial']=t;allrows.extend(rr);allfinal.append(ff);allz.append(Z)
    riskcols=sorted([c for c in rr[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')]);risk=np.asarray([[r[c] for c in riskcols] for r in rr]);riskscale=np.maximum(np.median(np.abs(risk),axis=0),.01);J=Ridge(alpha=1).fit(Z,risk).coef_;ag=Ridge(alpha=1).fit(Z,np.asarray([r['style_a_gain'] for r in rr])).coef_;safe=linprog(-ag,A_ub=J,b_ub=np.zeros(J.shape[0]),bounds=[(-.3,.3)]*nd,method='highs');tangent=np.asarray(safe.x) if safe.success else np.zeros(nd)
    def bounded_rank(r):
     violations=np.maximum(np.asarray([r[k] for k in riskcols],float),0.)/riskscale;shortfall=max(-r['target_distance_reduction'],0.)/distance_scale;ashort=max(-r['style_a_gain'],0.)/a_scale;movement_short=max(.01-r['movement_mean_abs_training_scale'],0.)/.01
     return (not(r['search_feasible'] and r['style_a_gain']>TOL),not r['trust_pass'],float(violations.sum()+.25*shortfall+.05*ashort+movement_short),-r['target_distance_reduction'],-r['style_a_gain'],r['candidate_id'])
    pool=np.vstack(allz);top=sorted(range(len(allrows)),key=lambda j:bounded_rank(allrows[j]))[:10];mean=pool[top].mean(axis=0);sigma=np.maximum(radii[1]/(.75*np.sqrt(nd)),pool[top].std(axis=0));limit=radii[-1]/.75
    for gen in range(3):
     Znew=rng.normal(mean,sigma,size=(64,nd));Znew[:8]=mean+tangent*np.linspace(.25,2.,8)[:,None];norms=np.linalg.norm(Znew,axis=1);Znew*=np.minimum(1.,limit/np.maximum(norms,1e-12))[:,None];r2,f2,t=evaluate(Znew,320+gen*64,f'cem_{gen+1}');stage_times[f'cem_{gen+1}']=t;allrows.extend(r2);allfinal.append(f2);allz.append(Znew);pool=np.vstack(allz);top=sorted(range(len(allrows)),key=lambda j:bounded_rank(allrows[j]))[:10];el=pool[top];mean=.6*mean+.4*el.mean(axis=0);sigma=np.maximum(.05,.6*sigma+.4*np.sqrt(.8*el.var(axis=0)+.2*(radii[1]/(.75*np.sqrt(nd)))**2))
    pool=np.vstack(allz);top=sorted(range(len(allrows)),key=lambda j:bounded_rank(allrows[j]))[:4];Zp=[]
    for k in range(88):
     ix=top[k%len(top)];v=pool[ix].copy();axis=(k//8)%nd;step=radii[[0,1,2][k%3]]/.75;v[axis]+=step*(1 if (k//4)%2==0 else -1);norm=np.linalg.norm(v);Zp.append(v*min(1.,limit/max(norm,1e-12)))
    Zp=np.asarray(Zp);r3,f3,t=evaluate(Zp,512,'pattern');stage_times['pattern']=t;allrows.extend(r3);allfinal.append(f3);allz.append(Zp);final=np.vstack(allfinal);assert len(allrows)==600
   else:
    # Untouched scrambled Sobol block; source is only the separate reference.
    Z=2*qmc.Sobol(d=nd,scramble=True,seed=seed+(fold+1)*10000+beer).random_base2(8)-1;rr,ff,elapsed=evaluate(Z,0,'sobol');allrows=list(rr);allfinal=[ff];allz=[Z];stage_times={'sobol':elapsed}
    riskcols=sorted([c for c in rr[0] if c.startswith('raw_delta_') or c.startswith('upper_delta_')]);risk=np.asarray([[r[c] for c in riskcols] for r in rr]);J=Ridge(alpha=1).fit(Z,risk).coef_;ag=Ridge(alpha=1).fit(Z,np.asarray([r['style_a_gain'] for r in rr])).coef_;safe=linprog(-ag,A_ub=J,b_ub=np.zeros(J.shape[0]),bounds=[(-.3,.3)]*nd,method='highs');tangent=np.asarray(safe.x) if safe.success else np.zeros(nd)
    mean=np.zeros(nd);sigma=np.full(nd,.6)
    for gen in range(4):
     Znew=np.clip(rng.normal(mean,sigma,size=(64,nd)),-1,1);Znew[:8]=np.clip(mean+tangent*np.linspace(.25,2.,8)[:,None],-1,1);r2,f2,t=evaluate(Znew,256+gen*64,f'cem_{gen+1}');stage_times[f'cem_{gen+1}']=t;allrows.extend(r2);allfinal.append(f2);allz.append(Znew)
     pool=np.vstack(allz);top=sorted(range(len(allrows)),key=lambda j:rank(allrows[j]))[:max(8,int(.15*64))];el=pool[top];mean=.6*mean+.4*el.mean(axis=0);sigma=np.maximum(.05,.6*sigma+.4*np.sqrt(.8*el.var(axis=0)+.2*.6**2))
    pool=np.vstack(allz);top=sorted(range(len(allrows)),key=lambda j:rank(allrows[j]))[:4];Zp=[]
    for k in range(88):
     ix=top[k%len(top)];v=pool[ix].copy();axis=(k//8)%nd;radius=[.25,.125,.0625][k%3];v[axis]+=radius*(1 if (k//4)%2==0 else -1);Zp.append(np.clip(v,-1,1))
    Zp=np.asarray(Zp);r3,f3,t=evaluate(Zp,512,'pattern');stage_times['pattern']=t;allrows.extend(r3);allfinal.append(f3);allz.append(Zp);final=np.vstack(allfinal);assert len(allrows)==600
   front=frontier(allrows)
   if front:
    for k in front:
     arow=allrows[k];arow['endpoint_score']=float(min(arow['target_distance_reduction']/distance_scale,arow['style_a_gain']/a_scale));pareto.append({'fold':fold,'beer':beer,'candidate_id':arow['candidate_id'],'score':arow['endpoint_score'],'gain':arow['target_distance_reduction'],'style_a_gain':arow['style_a_gain'],'movement':arow['movement_mean_abs_training_scale'],'nn_distance':arow['trust_nn_distance']})
    mx=max(allrows[k]['endpoint_score'] for k in front);eligible=[k for k in front if allrows[k]['endpoint_score']>=.95*mx];best=min(eligible,key=lambda k:(allrows[k]['movement_mean_abs_training_scale'],allrows[k]['candidate_id']))
   else:best=None
   selected=final[best] if best is not None else source.copy();endpoint_start=len(ends);base._endpoint(ends,scope='outer_oof',fold=fold,beer=beer,method='style_safe_v5',source=source,selected=selected,selected_row=allrows[best] if best is not None else None,predictor=predictor,targets=targets,internal=internal,names=names,xtrain=train,transfer=transfer,scaler=scaler,pca=pca,trip=target_train,disc=a,disc_cv=(cvmean,cvmin),candidate_rows=allrows)
   e=ends[endpoint_start];e.update({'source_row_index':gi,'source_seed':seed+(fold+1)*10000+beer,'source_missing_diacetyl':bool(not np.isfinite(orig[q3._find_feature(names,'X2.3.butanedione')])),'source_trust_pass':bool(src_nn<=nn_limit+TOL and src_maha<=maha_limit+TOL),'source_trust_nn':src_nn,'source_trust_mahalanobis_sq':src_maha,'trust_nn_limit':nn_limit,'trust_maha_limit':maha_limit,'style_a_source':src_a,'style_a_after':float(a.decision_function(selected[None,:])[0]),'style_a_gain':float(a.decision_function(selected[None,:])[0]-src_a),'endpoint_phase':allrows[best]['metadata_json'] if best is not None else 'source_retained','trust_pass':bool(allrows[best]['trust_pass']) if best is not None else bool(src_nn<=nn_limit+TOL and src_maha<=maha_limit+TOL),'n_candidates':600,'basis_dimensions':nd,'safe_tangent_lp_success':bool(safe.success)})
   rows.extend(allrows);spectra.append(final);frozen.append((e,source,selected));diagnostics.append({'fold':fold,'beer':beer,'seed':seed+(fold+1)*10000+beer,'source_row_index':gi,'train_indices':tr.tolist(),'test_indices':te.tolist(),'basis_names':basis_names,'train_displacement_q25':train_radius_q25,'train_derived_radii':radii.tolist(),'n_predict_calls':predictor.calls-startcalls,'n_predict_rows':predictor.rows-startrows,'n_candidates':600,'stage_seconds':stage_times,'elapsed_seconds':time.perf_counter()-source_start,'n_strict':sum(r['v3_strict_feasible'] for r in allrows),'n_trust':sum(r['trust_pass'] for r in allrows),'source_trust_pass':e['source_trust_pass'],'a_cv_balanced_mean':cvmean,'a_cv_balanced_min':cvmin,'distance_scale_train':distance_scale,'style_a_scale_train':a_scale})
  # All endpoints for this fold are frozen before B is fitted or queried.
  if frozen:
   mask=np.isin(sty,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=train[mask];yy=(sty[mask]==q3.TARGET_STYLE).astype(int);ncomp=min(10,len(xx)-int(np.ceil(len(xx)/3))-1);b=make_pipeline(StandardScaler(),PCA(n_components=ncomp,svd_solver='full'),SVC(C=1.,kernel='rbf'));cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed+31*(fold+1));bscores=cross_val_score(b,xx,yy,cv=cv,scoring='balanced_accuracy',n_jobs=1);b.fit(xx,yy)
   for e,src,dst in frozen:
    scores=b.decision_function(np.vstack([src,dst]));e['style_b_source']=float(scores[0]);e['style_b_after']=float(scores[1]);e['style_b_gain']=float(scores[1]-scores[0]);e['style_b_same_direction']=bool(e['strict_nonzero'] and scores[1]-scores[0]>TOL);e['style_b_cv_balanced_mean']=float(bscores.mean());e['style_b_cv_balanced_min']=float(bscores.min());e['style_b_usage']='after endpoint freeze; SVM family previously seen in V4, exploratory audit only'
  (out/'progress.json').write_text(json.dumps({'status':'running','completed_fold':fold,'candidates':len(rows)}),encoding='utf-8')
 c=pd.DataFrame(rows);e=pd.DataFrame(ends);c.to_csv(out/'candidates.csv',index=False);e.to_csv(out/'endpoints.csv',index=False);pd.DataFrame(pareto).to_csv(out/'pareto.csv',index=False);pd.DataFrame(basis_rows).to_csv(out/'basis.csv',index=False);np.savez_compressed(out/'candidate_spectra.npz',candidate_spectra=np.vstack(spectra),feature_names=names,candidate_row=np.arange(len(c),dtype=np.int32));meta={'status':'complete','pilot':pilot,'seed':seed,'elapsed_seconds':time.perf_counter()-started,'n_candidates':len(c),'n_endpoints':len(e),'protocol_sha256':hashlib.sha256((OUT/('v5b_protocol.json' if BOUNDED else 'protocol.json')).read_bytes()).hexdigest(),'diagnostics':diagnostics};(out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8');(out/'progress.json').write_text(json.dumps({'status':'complete','candidates':len(c)}),encoding='utf-8');print(json.dumps({'status':'complete','pilot':pilot,'n_candidates':len(c),'n_endpoints':len(e),'elapsed_seconds':meta['elapsed_seconds']}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--bounded',action='store_true');p.add_argument('--seed',type=int,default=SEED);args=p.parse_args();BOUNDED=args.bounded;run(args.pilot,args.seed)
