"""Exploratory same-draw same-seed ExtraTrees size comparison."""
import json,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));import q2_optimize_v4 as q
import numpy as np,pandas as pd
from joblib import Parallel,delayed
from sklearn.ensemble import ExtraTreesRegressor
out=q.OUT/'tree_count';out.mkdir(exist_ok=True)
x,y,styles,candidates,_,_=q.old._load(); xa=x.to_numpy(float);ya=y.to_numpy(float); names=list(x.columns);cidx=np.array([names.index(c) for c in candidates]);
def one(rep):
 p=out/f'rep_{rep:03}.npz'
 if p.exists():return
 draw,_=q.draw_for(styles,0,rep); d=pd.DataFrame(xa[draw]); a=d.fillna(d.median().fillna(0)).to_numpy(); im=np.zeros((3,50,217),dtype='f')
 for ti in range(50):
  seed=q.BASE_SEED+20000000+rep*100+ti
  model=ExtraTreesRegressor(n_estimators=240,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1).fit(a,ya[draw,ti])
  # sklearn averages each individually normalized tree importance and renormalizes.
  mats=np.stack([t.feature_importances_ for t in model.estimators_]);
  for k,n in enumerate((40,80,240)):
   val=mats[:n].mean(axis=0);val=val/val.sum() if val.sum()>0 else val;im[k,ti]=val[cidx]
 temp=p.with_suffix('.tmp.npz');np.savez_compressed(temp,draw=draw,mdi=im);temp.replace(p)
if __name__=='__main__':
 t=time.perf_counter()
 for i in range(0,30,2):
  Parallel(n_jobs=2)(delayed(one)(r) for r in range(i,i+2));(out/'progress.json').write_text(json.dumps({'completed':i+2,'total':30,'trees':[40,80,240]}),encoding='utf-8');print('tree comparison',i+2,flush=True)
 a=np.stack([np.load(out/f'rep_{r:03}.npz')['mdi'] for r in range(30)]); top=np.argsort(-a,axis=-1,kind='stable')[...,:3]; rows=[]
 for k,n in enumerate((40,80,240)):
  for ti,tgt in enumerate(y.columns):
   sets=[set(z) for z in top[:,k,ti]];v=[len(s&t)/len(s|t) for i,s in enumerate(sets) for t in sets[i+1:]];rows.append({'trees':n,'target':tgt,'jaccard':float(np.mean(v))})
 pd.DataFrame(rows).to_csv(out/'jaccard.csv',index=False)
 m=np.stack([np.load(q.OUT/f'checkpoint_0_{i:03}.npz')['mdi'] for i in range(30)]);difference=float(np.max(np.abs(a[:,1]-m)));print('tree80 mdi max diff',difference,'elapsed',time.perf_counter()-t);assert difference<1e-7
 (out/'summary.json').write_text(json.dumps({'status':'complete','elapsed_seconds':time.perf_counter()-t,'mean_jaccard':pd.DataFrame(rows).groupby('trees').jaccard.mean().to_dict(),'tree80_max_abs_difference_from_v4':difference,'caveat':'exploratory same sample, paired identical draws and tree seeds'},indent=2),encoding='utf-8')
