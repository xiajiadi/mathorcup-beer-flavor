"""Train-only correlation modules, eigengenes and representative candidates."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import time,json,hashlib,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.spatial.distance import squareform
from scipy.cluster.hierarchy import linkage,fcluster
from sklearn.linear_model import Ridge
from joblib import Parallel,delayed
import q2_optimize_v4 as v4

OUT=v4.OUT/'hierarchical';OUT.mkdir(exist_ok=True)
SEED=60713001;CUT=.3;ALPHA=10.;METHODS=['marginal','within_style']; NPERM=3

def stylesamp(styles,scope,r):
 rng=np.random.default_rng(SEED+100003*scope+r); groups=[np.flatnonzero(styles==s) for s in np.unique(styles)]
 draw=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);oob=np.setdiff1d(np.arange(len(styles)),np.unique(draw));return draw.astype('int32'),oob.astype('int32')

def norm(a):
 mean=a.mean(axis=0);sd=a.std(axis=0);sd=np.where(sd>1e-12,sd,1.);return (a-mean)/sd,mean,sd

def network(a):
 # correlation and linkage use training rows only; symmetric, bounded metric
 ranks=rankdata(a,axis=0);z,_,_=norm(ranks);rho=(z.T@z)/len(a);np.fill_diagonal(rho,1);dist=np.clip(1-np.abs(rho),0,1);np.fill_diagonal(dist,0);dist=(dist+dist.T)/2
 lab=fcluster(linkage(squareform(dist,checks=False),method='average'),t=CUT,criterion='distance');return lab

def build(a,b):
 med=np.nanmedian(a,axis=0);med=np.nan_to_num(med);a=np.where(np.isfinite(a),a,med);b=np.where(np.isfinite(b),b,med);z,mean,sd=norm(a);zb=(b-mean)/sd;lab=network(a);groups=[np.flatnonzero(lab==j) for j in sorted(set(lab))]; tr=[];te=[];hub=np.zeros(a.shape[1]);var=[]
 for g in groups:
  if len(g)==1: vec=np.ones(1); ratio=float(np.var(z[:,g[0]])>1e-12)
  else:
   _,s,vt=np.linalg.svd(z[:,g],full_matrices=False);vec=vt[0];ratio=(s[0]**2)/max((s*s).sum(),1e-12)
  train=z[:,g]@vec;test=zb[:,g]@vec;tr.append(train);te.append(test);tv=(train-train.mean());den=np.linalg.norm(tv); hub[g]=np.abs(z[:,g].T@tv)/(np.maximum(np.linalg.norm(z[:,g],axis=0)*den,1e-12));var.append(ratio)
 return np.stack(tr,axis=1),np.stack(te,axis=1),groups,hub,np.array(var),z

def one(scope,rep,idx,xa,ya,styles,cidx,styidx):
 p=OUT/f'checkpoint_{scope}_{rep:03}.npz'
 if p.exists():return
 local=styles[idx];draw,oob=stylesamp(local,scope,rep);train=idx[draw];test=idx[oob];a=xa[train][:,cidx];b=xa[test][:,cidx]; tr,te,groups,hub,var,z=build(a,b);st=xa[train][:,styidx];se=xa[test][:,styidx];choices=np.zeros((2,50,3),np.int32);masks=np.zeros((2,50,217),bool);strength=np.empty((2,50,len(groups)),dtype='f');rng=np.random.default_rng(SEED+10000000+scope*100003+rep)
 for mi,method in enumerate(METHODS):
  ta=np.c_[tr,st] if mi else tr;tb=np.c_[te,se] if mi else te;model=Ridge(alpha=ALPHA).fit(ta,ya[train]);pred=model.predict(tb);base=((pred-ya[test])**2).mean(axis=0);coeff=model.coef_[:,:len(groups)]
  for gi in range(len(groups)):
   vals=[]
   for _ in range(NPERM):
    if mi:
     perm=te[:,gi].copy()
     for sty in np.unique(styles[test]):
      rows=np.flatnonzero(styles[test]==sty)
      if len(rows)>1:perm[rows]=te[rng.permutation(rows),gi]
    else:perm=te[rng.permutation(len(test)),gi]
    pp=pred+(perm-te[:,gi])[:,None]*coeff[:,gi][None,:];vals.append(((pp-ya[test])**2).mean(axis=0)-base)
   strength[mi,:,gi]=np.mean(vals,axis=0)
  yy=ya[train].copy()
  if mi:
   for sty in np.unique(styles[train]):
    mask=styles[train]==sty;yy[mask]-=yy[mask].mean(axis=0)
  yy=yy-yy.mean(axis=0); assoc=np.abs(z.T@yy)/(np.maximum(np.linalg.norm(z,axis=0)[:,None]*np.linalg.norm(yy,axis=0)[None,:],1e-12));weights=hub[:,None]*assoc
  for ti in range(50):
   for k,gi in enumerate(np.argsort(-strength[mi,ti],kind='stable')[:3]):
    g=groups[gi]; best=g[np.argmax(weights[g,ti])];choices[mi,ti,k]=best;masks[mi,ti,g]=True
 tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,scope_rows=idx,draw=draw,oob=oob,choices=choices,module_union=masks,labels=network(np.where(np.isfinite(a),a,np.nan_to_num(np.nanmedian(a,axis=0)))),pc1_variance=var,strength=strength);tmp.replace(p)

def counts(scope,n):return [np.load(OUT/f'checkpoint_{scope}_{r:03}.npz') for r in range(n)]
def runscope(scope,idx,n,xa,ya,styles,cidx,styidx,workers):
 for start in range(0,n,6):
  Parallel(n_jobs=workers)(delayed(one)(scope,r,idx,xa,ya,styles,cidx,styidx) for r in range(start,min(start+6,n)))
  print('scope',scope,min(start+6,n),'/',n,flush=True);(OUT/'progress.json').write_text(json.dumps({'scope':scope,'completed':min(start+6,n),'total':n,'status':'running'}),encoding='utf-8')

def aggregate(rs,xa,idx,cidx):
 draws=np.stack([r['choices'] for r in rs]); freq=np.stack([(draws==j).any(axis=-1).mean(axis=0) for j in range(217)],axis=-1)
 aa=xa[idx][:,cidx];med=np.nan_to_num(np.nanmedian(aa,axis=0));labs=network(np.where(np.isfinite(aa),aa,med)); sel=np.zeros((2,50,3),int)
 for mi in range(2):
  for t in range(50):
   chosen=[];used=set()
   for j in np.argsort(-freq[mi,t],kind='stable'):
    if labs[j] not in used:chosen.append(j);used.add(labs[j])
    if len(chosen)==3:break
   sel[mi,t]=chosen
 return sel,freq,labs

def evaluate(f,train,test,sel,xa,ya,styles,cidx,styidx):
 rows=[]
 for ti in range(50):
  for mi,method in enumerate(METHODS):
   for control in (False,True):
    cols=np.r_[cidx[sel[mi,ti]],styidx] if control else cidx[sel[mi,ti]]
    a=pd.DataFrame(xa[train][:,cols]);med=a.median().fillna(0);aa=a.fillna(med).to_numpy();bb=pd.DataFrame(xa[test][:,cols]).fillna(med).to_numpy();aa,mean,sd=norm(aa);bb=(bb-mean)/sd
    pred=Ridge(alpha=ALPHA).fit(aa,ya[train,ti]).predict(bb)
    for row,yp in zip(test,pred):rows.append({'fold':f,'target_index':ti,'selection':method,'model':'top3_style' if control else 'top3_chem','row':int(row),'observed':float(ya[row,ti]),'predicted':float(yp)})
  for model,cols in [('full_chem',np.setdiff1d(np.arange(xa.shape[1]),styidx)),('full_style',np.arange(xa.shape[1])),('style_only',styidx)]:
   a=pd.DataFrame(xa[train][:,cols]);med=a.median().fillna(0);aa=a.fillna(med).to_numpy();bb=pd.DataFrame(xa[test][:,cols]).fillna(med).to_numpy();aa,mean,sd=norm(aa);bb=(bb-mean)/sd;pred=Ridge(alpha=ALPHA).fit(aa,ya[train,ti]).predict(bb)
   for row,yp in zip(test,pred):rows.append({'fold':f,'target_index':ti,'selection':'baseline','model':model,'row':int(row),'observed':float(ya[row,ti]),'predicted':float(yp)})
 return rows

def main():
 p=argparse.ArgumentParser();p.add_argument('--pilot',action='store_true');p.add_argument('--workers',type=int,default=6);args=p.parse_args();x,y,styles,candidates,metadata,modules=v4.old._load();xa=x.to_numpy(float);ya=y.to_numpy(float);names=list(x.columns);cidx=np.array([names.index(c) for c in candidates]);styidx=np.array([i for i,n in enumerate(names) if n.startswith('style_')]);idx=np.arange(len(x));splits=np.load(Path(__file__).parent/'artifacts'/'splits.npz');start=time.perf_counter()
 if args.pilot:
  Parallel(n_jobs=4)(delayed(one)(99,r,idx,xa,ya,styles,cidx,styidx) for r in range(4));print(json.dumps({'four_rep_50_target_seconds':time.perf_counter()-start}));return
 for scope,n,ids in [(0,60,idx)]+[(f+1,20,splits[f'train_{f}']) for f in range(3)]:runscope(scope,ids,n,xa,ya,styles,cidx,styidx,args.workers)
 rr=counts(0,60);selections,freq,labs=aggregate(rr,xa,idx,cidx);rows=[];ev=[]
 for mi,method in enumerate(METHODS):
  for ti,t in enumerate(y.columns):
   for rank,j in enumerate(selections[mi,ti],1):rows.append({'selection':method,'target':t,'rank':rank,'feature':candidates[j],'frequency':freq[mi,ti,j],'training_module':int(labs[j])})
   for j,c in enumerate(candidates):ev.append({'selection':method,'target':t,'feature':c,'frequency':freq[mi,ti,j],'training_module':int(labs[j])})
 pd.DataFrame(rows).to_csv(OUT/'top3.csv',index=False);pd.DataFrame(ev).to_csv(OUT/'candidate_frequency.csv',index=False)
 stab=[]
 for mi,method in enumerate(METHODS):
  for ti,t in enumerate(y.columns):
   entity=[set(r['choices'][mi,ti]) for r in rr];masks=[r['module_union'][mi,ti] for r in rr];en=[];mo=[]
   for i in range(len(rr)):
    for j in range(i+1,len(rr)):
     en.append(len(entity[i]&entity[j])/len(entity[i]|entity[j]));inter=np.logical_and(masks[i],masks[j]).sum();union=np.logical_or(masks[i],masks[j]).sum();mo.append(inter/union)
   stab.append({'selection':method,'target':t,'entity_jaccard':np.mean(en),'module_union_jaccard':np.mean(mo)})
 pd.DataFrame(stab).to_csv(OUT/'stability.csv',index=False)
 folds=[];outerchoices=[]
 for f in range(3):
  train,test=splits[f'train_{f}'],splits[f'test_{f}'];ss,_,lab=aggregate(counts(f+1,20),xa,train,cidx)
  for mi,m in enumerate(METHODS):
   for ti,t in enumerate(y.columns):
    for rank,j in enumerate(ss[mi,ti],1):outerchoices.append({'fold':f,'selection':m,'target':t,'rank':rank,'feature':candidates[j],'training_module':int(lab[j])})
  folds.extend(evaluate(f,train,test,ss,xa,ya,styles,cidx,styidx))
 pd.DataFrame(outerchoices).to_csv(OUT/'outer_choices.csv',index=False);pred=pd.DataFrame(folds);pred['target']=pred.target_index.map(dict(enumerate(y.columns)));pred.to_csv(OUT/'outer_predictions.csv',index=False)
 metrics=[]
 for (selection,model,t),g in pred.groupby(['selection','model','target']):
  mse=float(np.mean((g.observed-g.predicted)**2));naive=float(np.var(g.observed,ddof=0));metrics.append({'selection':selection,'model':model,'target':t,'mse':mse,'r2':1-mse/max(naive,1e-12)})
 metrics=pd.DataFrame(metrics);metrics.to_csv(OUT/'outer_metrics.csv',index=False)
 summary={'status':'computed_pending_verification','scope':'exploratory after V3/V4','full_reps':60,'train_reps_each_fold':20,'candidates':217,'seed':SEED,'alpha':ALPHA,'mean_entity_jaccard':pd.DataFrame(stab).groupby('selection').entity_jaccard.mean().to_dict(),'mean_module_union_jaccard':pd.DataFrame(stab).groupby('selection').module_union_jaccard.mean().to_dict(),'median_r2':metrics.groupby(['selection','model']).r2.median().to_dict(),'runtime_seconds':time.perf_counter()-start}
 summary['median_r2']={str(k):v for k,v in summary['median_r2'].items()};(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
