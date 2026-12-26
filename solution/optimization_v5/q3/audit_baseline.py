"""Apply V5 train-only trust post hoc to the frozen V3 600 baseline."""
from pathlib import Path
import json,sys
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data
TOL=1e-8

def run(path,coordinate=False):
 d=load_data();X=d['X_raw'];sty=d['styles'].astype(str);names=d['feature_names'].astype(str);split=np.load(ARTIFACTS/'splits.npz');base_dir=ROOT/'optimization_v3/q3/coordinate_cone_exploratory' if coordinate else ROOT/'optimization_v3/q3';data=pd.read_csv(base_dir/'q3v3_candidates.csv');sp=np.load(base_dir/'q3v3_candidate_spectra.npz')['candidate_spectra'];v5=pd.read_csv(path/'endpoints.csv');meta=json.loads((path/'metadata.json').read_text(encoding='utf8'));out=[]
 for fold in range(3):
  trainidx=split[f'train_{fold}'];train,med=q3._fit_imputer(X[trainidx]);st=sty[trainidx];internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([i for i in range(len(names)) if i not in set(internal)],int);xref=train[:,transfer];z=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(z[st==q3.SOURCE_STYLE],z[st==q3.TARGET_STYLE],z,q3.OUTER_TRANSFER_KAPPA);ds=max(float(np.std(q3._latent_target_distance(z[st==q3.TARGET_STYLE],par['mu_target'],par['cov_target']))),1e-6);a,_,_=base._fit_discriminator(train,st,meta['seed']+31*(fold+1));ascl=max(float(np.std(a.decision_function(train))),1e-6);sc=StandardScaler().fit(train[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(sc.transform(train[:,transfer]));ref=pca.transform(sc.transform(train[:,transfer]));nn=NearestNeighbors(n_neighbors=2).fit(ref);nlim=float(np.quantile(nn.kneighbors(ref)[0][:,1],.95));lw=LedoitWolf().fit(ref);delta=ref-lw.location_;mlim=float(np.quantile(np.einsum('ij,jk,ik->i',delta,lw.precision_,delta),.975));mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=train[mask];yy=(st[mask]==q3.TARGET_STYLE).astype(int);b=make_pipeline(StandardScaler(),PCA(n_components=min(10,len(xx)-int(np.ceil(len(xx)/3))-1),svd_solver='full'),SVC(C=1,kernel='rbf'));b.fit(xx,yy)
  for _,er in v5[v5.fold==fold].iterrows():
   beer=int(er.beer);gi=int(er.source_row_index);source=np.where(np.isfinite(X[gi]),X[gi],med);g=data[(data.scope=='outer_oof')&(data.fold==fold)&(data.beer==beer)&(data.method==('coordinate_cone_exploratory' if coordinate else 'fold_local_legacy_sparse'))].copy();indices=g.index.to_numpy();xx=sp[indices];pcs=pca.transform(sc.transform(xx[:,transfer]));nd=nn.kneighbors(pcs,n_neighbors=1)[0][:,0];dd=pcs-lw.location_;md=np.einsum('ij,jk,ik->i',dd,lw.precision_,dd);lo=np.minimum(np.quantile(train,.005,axis=0),source);hi=np.maximum(np.quantile(train,.995,axis=0),source);trust=np.isfinite(xx).all(axis=1)&((xx>=lo-TOL)&(xx<=hi+TOL)).all(axis=1)&(nd<=nlim+TOL)&(md<=mlim+TOL);gain_a=a.decision_function(xx)-a.decision_function(source[None,:])[0];strict=g.strict_feasible.to_numpy(bool);feasible=np.where(strict&trust)[0];joint=np.where(strict&trust&(gain_a>TOL))[0];front=[]
   for i in joint:
    vec=np.array([g.iloc[i].target_distance_reduction,gain_a[i],-g.iloc[i].movement_mean_abs_training_scale,-nd[i]]);dominated=False
    for j in joint:
     other=np.array([g.iloc[j].target_distance_reduction,gain_a[j],-g.iloc[j].movement_mean_abs_training_scale,-nd[j]])
     if np.all(other>=vec) and np.any(other>vec):dominated=True;break
    if not dominated:front.append(i)
   best_dist=min(feasible,key=lambda i:(g.iloc[i].candidate_target_mahalanobis,-g.iloc[i].movement_mean_abs_training_scale,g.iloc[i].candidate_id)) if len(feasible) else None
   if front:
    score={i:min(g.iloc[i].target_distance_reduction/ds,gain_a[i]/ascl) for i in front};mx=max(score.values());best_joint=min([i for i in front if score[i]>=.95*mx],key=lambda i:(g.iloc[i].movement_mean_abs_training_scale,g.iloc[i].candidate_id))
   else:best_joint=None
   for rule,ix in [('strict_plus_trust_distance',best_dist),('strict_plus_trust_A_pareto',best_joint)]:
    dst=xx[ix] if ix is not None else source;bb=b.decision_function(np.vstack([source,dst]));out.append({'fold':fold,'beer':beer,'rule':rule,'n_candidates':len(g),'n_original_strict':int(strict.sum()),'n_strict_plus_trust':int((strict&trust).sum()),'n_strict_trust_positive_A':int((strict&trust&(gain_a>TOL)).sum()),'success':bool(ix is not None),'candidate_id':int(g.iloc[ix].candidate_id) if ix is not None else -1,'distance_gain':float(g.iloc[ix].target_distance_reduction) if ix is not None else 0.,'style_A_gain':float(gain_a[ix]) if ix is not None else 0.,'style_B_gain':float(bb[1]-bb[0]),'style_B_support':bool(ix is not None and bb[1]-bb[0]>TOL),'trust_only_rejections':int((~trust).sum()),'note':'frozen V3 600 candidates; trust and selector applied post hoc; B queried only after selection'})
 pd.DataFrame(out).to_csv(path/('coordinate_same_trust.csv' if coordinate else 'baseline_same_trust.csv'),index=False);print(pd.DataFrame(out).groupby('rule').agg(success=('success','sum'),mean_distance_gain=('distance_gain','mean'),B_same_direction=('style_B_support','sum')).to_string())
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('path',type=Path);p.add_argument('--coordinate',action='store_true');a=p.parse_args();run(a.path.resolve(),a.coordinate)
