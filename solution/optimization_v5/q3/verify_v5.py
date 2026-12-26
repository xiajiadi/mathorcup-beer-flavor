"""Independent V5 pilot/full replay; B is audited after saved selection."""
import argparse,json,hashlib,sys
from pathlib import Path
import joblib,numpy as np,pandas as pd
from scipy.stats import qmc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data
TOL=1e-8

def verify(path):
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);split=np.load(ARTIFACTS/'splits.npz');c=pd.read_csv(path/'candidates.csv');ends=pd.read_csv(path/'endpoints.csv');sp=np.load(path/'candidate_spectra.npz')['candidate_spectra'];meta=json.loads((path/'metadata.json').read_text(encoding='utf8'));bounded=meta['protocol_sha256']==hashlib.sha256((ROOT/'optimization_v5/q3/v5b_protocol.json').read_bytes()).hexdigest();checks=[];errors=[];manifest=json.loads((ROOT/'optimization_v3/verification/q1_frozen_manifest.json').read_text(encoding='utf8'))
 for m in manifest:
  f=ROOT/m['file'];h=hashlib.sha256(f.read_bytes()).hexdigest()
  if h!=m['sha256']:errors.append('frozen Q1 hash mismatch '+str(f))
 def record(beer,fold,kind,value,ok):
  checks.append({'beer':int(beer),'fold':fold,'kind':kind,'value':float(value),'passed':bool(ok)})
  if not ok:errors.append(f'{fold}/{beer}/{kind}={value}')
 for fold in range(3):
  tr=split[f'train_{fold}'];te=split[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);st=styles[tr];pred=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib');internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([i for i in range(len(names)) if i not in set(internal)],int);xref=train[:,transfer];zr=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zr[st==q3.SOURCE_STYLE],zr[st==q3.TARGET_STYLE],zr,q3.OUTER_TRANSFER_KAPPA);scale=q3._training_scale(train);_,all_d=q3._derived_spec(names);ss=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=ss[(ss.outer_fold==fold)&ss.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(train,names,sorted(set(all_d+internal.tolist())),choice);scaler=StandardScaler().fit(train[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(scaler.transform(train[:,transfer]));ref=pca.transform(scaler.transform(train[:,transfer]));nn=NearestNeighbors(n_neighbors=2).fit(ref);nnlim=float(np.quantile(nn.kneighbors(ref)[0][:,1],.95));lw=LedoitWolf().fit(ref);x=ref-lw.location_;m=np.einsum('ij,jk,ik->i',x,lw.precision_,x);mlim=float(np.quantile(m,.975));a,_,_=base._fit_discriminator(train,st,meta['seed']+31*(fold+1));mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=train[mask];yy=(st[mask]==q3.TARGET_STYLE).astype(int);ncomp=min(10,len(xx)-int(np.ceil(len(xx)/3))-1);b=make_pipeline(StandardScaler(),PCA(n_components=ncomp,svd_solver='full'),SVC(C=1.,kernel='rbf'));b.fit(xx,yy)
  for _,e in ends[ends.fold==fold].iterrows():
   beer=int(e.beer);gi=int(e.source_row_index);source=np.where(np.isfinite(X[gi]),X[gi],med);dst=e[names].to_numpy(float);g=c[(c.fold==fold)&(c.beer==beer)];pos=g.index.to_numpy();samples=sp[pos];record(beer,fold,'split_integrity',int(gi in te and gi not in tr and int(beers[gi])==beer),gi in te and gi not in tr and int(beers[gi])==beer);record(beer,fold,'candidate_count',len(g),len(g)==600 and g.candidate_id.nunique()==600)
   phases=g.metadata_json.map(lambda x:json.loads(x)['phase']);sobol_phase='sobol_radial' if bounded else 'sobol';cem_expected=192 if bounded else 256
   record(beer,fold,'sobol',int((phases==sobol_phase).sum()),int((phases==sobol_phase).sum())==256);record(beer,fold,'cem',int(phases.str.startswith('cem_').sum()),int(phases.str.startswith('cem_').sum())==cem_expected);record(beer,fold,'pattern',int((phases=='pattern').sum()),int((phases=='pattern').sum())==88)
   if bounded:record(beer,fold,'axis',int((phases=='axis').sum()),int((phases=='axis').sum())==64)
   sobol_rows=g[phases==sobol_phase];z=np.stack([json.loads(x) for x in sobol_rows.coefficients_json]);expected=2*qmc.Sobol(d=z.shape[1],scramble=True,seed=int(e.source_seed)).random_base2(8)-1
   if bounded:
    raw=np.stack([json.loads(json.loads(x)['sobol_raw_json']) for x in sobol_rows.metadata_json]);err=np.max(np.abs(raw-expected));dia=next(x for x in meta['diagnostics'] if int(x['beer'])==beer);radii=np.asarray(dia['train_derived_radii']);free=np.ones(len(names),bool);free[internal]=False;free[list(derived)]=False;displacements=(train[st==q3.TARGET_STYLE]-np.median(train[st==q3.SOURCE_STYLE],axis=0))/scale;q25=max(float(np.quantile(np.linalg.norm(displacements[:,free],axis=1),.25)),1e-6);true_radii=q25*np.array([.05,.1,.2,.4]);record(beer,fold,'train_radius',np.max(np.abs(radii-true_radii)),np.max(np.abs(radii-true_radii))<=1e-10);recon=raw/np.maximum(np.linalg.norm(raw,axis=1),1e-12)[:,None]*(radii[np.arange(256)%4]/.75)[:,None];record(beer,fold,'sobol_radius_transform',np.max(np.abs(recon-z)),np.max(np.abs(recon-z))<=1e-10)
    axis=np.stack([json.loads(x) for x in g[phases=='axis'].coefficients_json]);axis_expected=np.zeros_like(axis)
    for k in range(64):axis_expected[k,(k//8)%z.shape[1]]=((-1.) if k%2==0 else 1.)*radii[(k//2)%4]/.75
    record(beer,fold,'axis_radius_design',np.max(np.abs(axis-axis_expected)),np.max(np.abs(axis-axis_expected))<=1e-10)
   else:err=np.max(np.abs(z-expected))
   record(beer,fold,'sobol_unmodified',err,err<=1e-12)
   pc=pca.transform(scaler.transform(samples[:,transfer]));nd=nn.kneighbors(pc,n_neighbors=1)[0][:,0];delta=pc-lw.location_;md=np.einsum('ij,jk,ik->i',delta,lw.precision_,delta);lo=np.minimum(np.quantile(train,.005,axis=0),source);hi=np.maximum(np.quantile(train,.995,axis=0),source);within=((samples>=lo-TOL)&(samples<=hi+TOL)).all(axis=1);trust=np.isfinite(samples).all(axis=1)&within&(nd<=nnlim+TOL)&(md<=mlim+TOL);record(beer,fold,'trust_flags',int(np.sum(trust!=g.trust_pass.to_numpy(bool))),np.array_equal(trust,g.trust_pass.to_numpy(bool)))
   original=np.ones(len(g),bool)
   for f in q3.DEFECTS:
    j=q3._find_feature(names,f);original &= samples[:,j]<=source[j]+TOL
   for t in q3.SENSORY_DEFECTS:
    target=next(n for n in targets if n.lower()==t.lower());original &= (g['raw_delta_'+target].to_numpy()<=TOL)&(g['upper_delta_'+target].to_numpy()<=TOL)
   fixed=np.max(np.abs(samples[:,internal]-source[internal]),axis=1)<=TOL;move=np.mean(np.abs(samples-source)/scale,axis=1);lz=q3._empirical_to_gaussian(samples[:,transfer],xref);sz=q3._empirical_to_gaussian(source[None,transfer],xref);gain=q3._latent_target_distance(sz,par['mu_target'],par['cov_target'])[0]-q3._latent_target_distance(lz,par['mu_target'],par['cov_target']);orig=original&fixed&(move>=.01)&(gain>TOL);search=orig&trust;record(beer,fold,'original_flags',int(np.sum(orig!=g.v3_strict_feasible.to_numpy(bool))),np.array_equal(orig,g.v3_strict_feasible.to_numpy(bool)));record(beer,fold,'search_flags',int(np.sum(search!=g.search_feasible.to_numpy(bool))),np.array_equal(search,g.search_feasible.to_numpy(bool)));record(beer,fold,'distance_error',float(np.max(np.abs(gain-g.target_distance_reduction.to_numpy()))),np.max(np.abs(gain-g.target_distance_reduction.to_numpy()))<=TOL)
   selected=int(e.selected_candidate_id);f=g[(g.search_feasible)&(g.style_a_gain>TOL)];front=[]
   for ix,r in f.iterrows():
    v=np.array([r.target_distance_reduction,r.style_a_gain,-r.movement_mean_abs_training_scale,-r.trust_nn_distance]);vs=np.stack([f.target_distance_reduction,f.style_a_gain,-f.movement_mean_abs_training_scale,-f.trust_nn_distance],axis=1);if_dom=np.any(np.all(vs>=v,axis=1)&np.any(vs>v,axis=1));
    if not if_dom:front.append(ix)
   if front:
    table=f.loc[front].copy();score=np.minimum(table.target_distance_reduction/table.distance_scale_train,table.style_a_gain/table.style_a_scale_train);allowed=table[score>=.95*score.max()].sort_values(['movement_mean_abs_training_scale','candidate_id']);expected_id=int(allowed.iloc[0].candidate_id)
   else:expected_id=-1
   record(beer,fold,'selection',selected,selected==expected_id)
   if selected>=0:
    chosen=g[g.candidate_id==selected];idx=chosen.index[0];err=np.max(np.abs(dst-sp[idx]));record(beer,fold,'selected_spectrum',err,err<=TOL)
   raw0,up0,_=base._q1_predict(pred,source[None,:]);raw1,up1,_=base._q1_predict(pred,dst[None,:]);err=max(max(abs(raw1[0,j]-float(e['after_raw_'+n])) for j,n in enumerate(targets)),max(abs(up1[0,j]-float(e['after_upper_'+n])) for j,n in enumerate(targets)));record(beer,fold,'profiles',err,err<=TOL)
   for f in q3.DEFECTS:
    j=q3._find_feature(names,f);record(beer,fold,'chem_'+f,dst[j]-source[j],dst[j]<=source[j]+TOL)
   for t in q3.SENSORY_DEFECTS:
    j=next(i for i,n in enumerate(targets) if n.lower()==t.lower());record(beer,fold,'raw_'+t,raw1[0,j]-raw0[0,j],raw1[0,j]<=raw0[0,j]+TOL);record(beer,fold,'upper_'+t,up1[0,j]-up0[0,j],up1[0,j]<=up0[0,j]+TOL)
   rec=q3._apply_selected_derived(dst[None,:],derived);src=q3._apply_selected_derived(source[None,:],derived)
   for j in derived:
    r=(dst[j]-rec[0,j])-(source[j]-src[0,j]);record(beer,fold,'derived_'+names[j],abs(r),abs(r)<=TOL)
   scores=b.decision_function(np.vstack([source,dst]));record(beer,fold,'style_b_replay',abs((scores[1]-scores[0])-e.style_b_gain),abs((scores[1]-scores[0])-e.style_b_gain)<=TOL)
 pd.DataFrame(checks).to_csv(path/'independent_checks.csv',index=False);report={'status':'passed' if not errors else 'failed','n_endpoints':len(ends),'n_candidates':len(c),'n_checks':len(checks),'errors':errors,'q1_frozen_verified':not any('frozen Q1' in x for x in errors)};(path/'verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False,indent=2));
 if errors:raise SystemExit(1)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);args=p.parse_args();verify(args.path.resolve())
