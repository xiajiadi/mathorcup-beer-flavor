"""Replay style audit on task endpoints using fold-only model fitting."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold,cross_val_score
HERE=Path(__file__).resolve().parent;SOL=HERE.parents[2];sys.path.insert(0,str(SOL))
import q3
import q3_optimize_v3 as base
from data import ARTIFACTS,load_data

def main():
 d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);names=d['feature_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');rows=[];errors=[]
 for fold in range(3):
  tr=splits[f'train_{fold}'];xt,_=q3._fit_imputer(X[tr]);st=styles[tr];mask=np.isin(st,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=xt[mask];yy=(st[mask]==q3.TARGET_STYLE).astype(int);seed=20261028+31*(fold+1);opt,_,_=base._fit_discriminator(xt,st,seed);svm=make_pipeline(StandardScaler(),PCA(n_components=min(10,len(xx)-int(np.ceil(len(xx)/3))-1),svd_solver='full'),SVC(C=1,kernel='rbf'));cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=seed);scores=cross_val_score(svm,xx,yy,cv=cv,scoring='balanced_accuracy',n_jobs=1);svm.fit(xx,yy);tar=xt[st==q3.TARGET_STYLE];ltrain=opt.decision_function(tar);strain=svm.decision_function(tar)
  for directory,method in [('results','neighbor'),('results_legacy','legacy')]:
   for rule in ['distance','semantic_max']:
    e=pd.read_csv(HERE/directory/(rule+'_endpoints.csv'))
    for _,r in e[e.fold==fold].iterrows():
     src=r[['source_'+n for n in names]].to_numpy(float);dst=r[names].to_numpy(float);vals=np.vstack([src,dst]);logit=opt.decision_function(vals);sv=svm.decision_function(vals);pr=opt.predict_proba(vals)[:,1];diff=max(abs(sv[0]-r.audit_svm_decision_source),abs(sv[1]-r.audit_svm_decision_after),abs(logit[0]-r.optimizer_logit_source),abs(logit[1]-r.optimizer_logit_after));
     if diff>1e-8:errors.append(f'{directory}/{rule}/{fold}/{r.beer}:{diff}')
     rows.append({'method':method,'rule':rule,'fold':fold,'beer':int(r.beer),'task_nonzero':bool(r.task_nonzero),'optimizer_prob_before':float(pr[0]),'optimizer_prob_after':float(pr[1]),'optimizer_logit_flip':bool(logit[0]<0 and logit[1]>=0),'optimizer_target_train_percentile_after':float(np.mean(ltrain<=logit[1])),'audit_svm_source':float(sv[0]),'audit_svm_after':float(sv[1]),'audit_svm_flip':bool(sv[0]<0 and sv[1]>=0),'audit_target_train_percentile_after':float(np.mean(strain<=sv[1])),'audit_cv_balanced_accuracy_mean':float(scores.mean()),'audit_cv_balanced_accuracy_min':float(scores.min()),'max_replay_difference':float(diff),'scope':'post-hoc, SVM unoptimized; empirical train percentile, not heldout generalization or sensory proof'})
 pd.DataFrame(rows).to_csv(HERE/'independent_style_replay.csv',index=False);(HERE/'style_audit_verification.json').write_text(json.dumps({'status':'passed' if not errors else 'failed','n_endpoints':len(rows),'errors':errors},indent=2),encoding='utf-8');print(json.dumps({'status':'passed' if not errors else 'failed','n_endpoints':len(rows),'errors':errors}));
 if errors:raise SystemExit(1)
if __name__=='__main__':main()
