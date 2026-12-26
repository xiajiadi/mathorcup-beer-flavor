"""Train-only marginal vs style-conditioned ExtraTrees selector comparison."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,time,json,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[4]));import q2_hierarchical_v4 as h
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.ensemble import ExtraTreesRegressor
out=h.OUT/'nonlinear_marginal';out.mkdir(exist_ok=True); TREES=80;SEED=81943017;METHODS=['marginal','within_style']
x,y,styles,candidates,_,_=h.v4.old._load();xa=x.to_numpy(float);ya=y.to_numpy(float);names=list(x.columns);ci=np.array([names.index(c) for c in candidates]);si=np.array([i for i,n in enumerate(names) if n.startswith('style_')]);chem=np.setdiff1d(np.arange(xa.shape[1]),si);splits={k:v.copy() for k,v in np.load(Path(__file__).resolve().parents[4]/'artifacts'/'splits.npz').items()}
def rep(scope,r):
 p=out/f'checkpoint_{scope}_{r:03}.npz'
 if p.exists():return
 with np.load(h.OUT/f'checkpoint_{scope}_{r:03}.npz') as z:idx=z['scope_rows'][z['draw']]
 im=np.zeros((2,50,217),dtype='f')
 for mi,cols in enumerate((chem,np.arange(xa.shape[1]))):
  df=pd.DataFrame(xa[idx][:,cols]);a=df.fillna(df.median().fillna(0)).to_numpy(); pos=np.array([np.flatnonzero(cols==j)[0] for j in ci])
  for ti in range(50):
   seed=SEED+scope*1000000+r*100+ti; model=ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1).fit(a,ya[idx,ti]);im[mi,ti]=model.feature_importances_[pos]
 temp=p.with_suffix('.tmp.npz');np.savez_compressed(temp,mdi=im,scope=scope,rep=r);temp.replace(p)
def ranks(scope,n):
 arr=[]
 for r in range(n):
  with np.load(out/f'checkpoint_{scope}_{r:03}.npz') as z:arr.append(z['mdi'])
 a=np.stack(arr); rank=np.argsort(np.argsort(-a,axis=-1,kind='stable'),axis=-1,kind='stable')+1; return rank,np.argsort(rank.mean(axis=0),axis=-1,kind='stable')[:,:,:3]
def pred(train,test,cols,ti,seed):
 d=pd.DataFrame(xa[train][:,cols]);med=d.median().fillna(0);a=d.fillna(med).to_numpy();b=pd.DataFrame(xa[test][:,cols]).fillna(med).to_numpy();return ExtraTreesRegressor(n_estimators=TREES,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1).fit(a,ya[train,ti]).predict(b)
def eval_one(f,ti,selected):
 train,test=splits[f'train_{f}'],splits[f'test_{f}']; rows=[]
 for mi,method in enumerate(METHODS):
  for ctrl in (False,True):
   cols=np.r_[ci[selected[mi,ti]],si] if ctrl else ci[selected[mi,ti]]; yp=pred(train,test,cols,ti,SEED+60000000+f*100000+ti*10+mi*2+ctrl)
   for row,v in zip(test,yp):rows.append({'fold':f,'target':y.columns[ti],'selection':method,'model':'top3_style' if ctrl else 'top3_chem','row':int(row),'observed':float(ya[row,ti]),'predicted':float(v)})
 for k,(method,cols) in enumerate((('full_chem',chem),('full_style',np.arange(xa.shape[1])),('style_only',si))):
  yp=pred(train,test,cols,ti,SEED+70000000+f*100000+ti*10+k)
  for row,v in zip(test,yp):rows.append({'fold':f,'target':y.columns[ti],'selection':'baseline','model':method,'row':int(row),'observed':float(ya[row,ti]),'predicted':float(v)})
 return rows
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--workers',type=int,default=6);args=ap.parse_args();t=time.perf_counter()
 if args.pilot:
  Parallel(n_jobs=2)(delayed(rep)(99,r) for r in range(2));print('pilot seconds',time.perf_counter()-t);return
 for scope,n in [(0,60),(1,20),(2,20),(3,20)]:
  for start in range(0,n,6):
   Parallel(n_jobs=args.workers)(delayed(rep)(scope,r) for r in range(start,min(n,start+6))); print('scope',scope,min(n,start+6),'/',n,flush=True);(out/'progress.json').write_text(json.dumps({'scope':scope,'completed':min(n,start+6),'total':n}),encoding='utf-8')
 rank,full=ranks(0,60);st=[];ev=[];tops=[]
 for mi,m in enumerate(METHODS):
  for ti,tgt in enumerate(y.columns):
   top=rank[:,mi,ti]<=3;mat=top.astype('int16');inter=mat@mat.T;union=6-inter;ii=np.triu_indices(len(mat),1);st.append({'selection':m,'target':tgt,'entity_jaccard':float(np.mean((inter/union)[ii]))})
   for j,c in enumerate(candidates):ev.append({'selection':m,'target':tgt,'feature':c,'selection_frequency':float(top[:,j].mean()),'mean_rank':float(rank[:,mi,ti,j].mean())})
   for k,j in enumerate(full[mi,ti],1):tops.append({'selection':m,'target':tgt,'rank':k,'feature':candidates[j]})
 pd.DataFrame(st).to_csv(out/'stability.csv',index=False);pd.DataFrame(ev).to_csv(out/'candidate_frequency.csv',index=False);pd.DataFrame(tops).to_csv(out/'top3.csv',index=False)
 predictions=[];choices=[]
 for f in range(3):
  _,selection=ranks(f+1,20)
  for mi,m in enumerate(METHODS):
   for ti,tgt in enumerate(y.columns):
    for k,j in enumerate(selection[mi,ti],1):choices.append({'fold':f,'selection':m,'target':tgt,'rank':k,'feature':candidates[j]})
  chunks=Parallel(n_jobs=args.workers)(delayed(eval_one)(f,ti,selection) for ti in range(50));predictions.extend([row for chunk in chunks for row in chunk])
 pd.DataFrame(choices).to_csv(out/'outer_choices.csv',index=False);p=pd.DataFrame(predictions);p.to_csv(out/'outer_predictions.csv',index=False);metrics=[]
 for (selection,model,tgt),g in p.groupby(['selection','model','target']):
  mse=np.mean((g.observed-g.predicted)**2);metrics.append({'selection':selection,'model':model,'target':tgt,'mse':float(mse),'r2':float(1-mse/np.var(g.observed))})
 met=pd.DataFrame(metrics);met.to_csv(out/'outer_metrics.csv',index=False);summary={'status':'computed_pending_verification','full_reps':60,'outer_train_reps':20,'trees':80,'seed':SEED,'mean_entity_jaccard':pd.DataFrame(st).groupby('selection').entity_jaccard.mean().to_dict(),'median_r2':{str(k):float(v) for k,v in met.groupby(['selection','model']).r2.median().items()},'runtime_seconds':time.perf_counter()-t,'note':'Same draws as hierarchical; no chemical conditional permutation, exploratory after previous results. All unmodified measurements retained.'};(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

