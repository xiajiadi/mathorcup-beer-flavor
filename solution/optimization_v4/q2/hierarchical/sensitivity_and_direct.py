"""Same-bootstrap direct ridge control and train-range clipping sensitivity."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import q2_hierarchical_v4 as h
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
out=h.OUT;x,y,styles,c,_,_=h.v4.old._load();xa=x.to_numpy(float);ya=y.to_numpy(float);names=list(x.columns);ci=np.array([names.index(v) for v in c]);si=np.array([i for i,n in enumerate(names) if n.startswith('style_')]);splits=np.load(Path(__file__).resolve().parents[3]/'artifacts'/'splits.npz')
def direct(scope,n):
 res=[]
 for r in range(n):
  with np.load(out/f'checkpoint_{scope}_{r:03}.npz') as z:ix=z['scope_rows'][z['draw']]
  a=pd.DataFrame(xa[ix][:,ci]);med=a.median().fillna(0);a=a.fillna(med).to_numpy();z,_,_=h.norm(a);chosen=[]
  for mode in (0,1):
   xx=np.c_[z,xa[ix][:,si]] if mode else z;model=Ridge(alpha=h.ALPHA).fit(xx,ya[ix]);chosen.append(np.argsort(-np.abs(model.coef_[:,:217]),axis=1,kind='stable')[:,:3])
  res.append(chosen)
 return np.array(res)
def aggr(a):
 freq=np.stack([(a==j).any(axis=-1).mean(axis=0) for j in range(217)],axis=-1)
 return np.argsort(-freq,axis=-1,kind='stable')[:,:,:3]
def pred(train,test,cols,ti,clip):
 df=pd.DataFrame(xa[train][:,cols]);med=df.median().fillna(0);a=df.fillna(med).to_numpy();b=pd.DataFrame(xa[test][:,cols]).fillna(med).to_numpy()
 if clip:b=np.clip(b,a.min(axis=0),a.max(axis=0))
 a,mean,sd=h.norm(a);b=(b-mean)/sd
 return Ridge(alpha=h.ALPHA).fit(a,ya[train,ti]).predict(b)
def main():
 t=time.perf_counter();full=direct(0,60);st=[]
 for mi,m in enumerate(h.METHODS):
  for ti,tgt in enumerate(y.columns):
   sets=[set(row) for row in full[:,mi,ti]]; vals=[len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[i+1:]];st.append({'selection':'direct_'+m,'target':tgt,'entity_jaccard':float(np.mean(vals))})
 pd.DataFrame(st).to_csv(out/'direct_stability.csv',index=False); rows=[];choices=[];full_choices=aggr(full)
 for mi,m in enumerate(h.METHODS):
  for ti,tgt in enumerate(y.columns):
   for rank,j in enumerate(full_choices[mi,ti],1):choices.append({'scope':'full','selection':'direct_'+m,'target':tgt,'rank':rank,'feature':c[j]})
 for f in range(3):
  train,test=splits[f'train_{f}'],splits[f'test_{f}'];dsel=aggr(direct(f+1,20));hsel,_,_=h.aggregate(h.counts(f+1,20),xa,train,ci)
  for mi,m in enumerate(h.METHODS):
   for ti,tgt in enumerate(y.columns):
    for rank,j in enumerate(dsel[mi,ti],1):choices.append({'scope':str(f),'selection':'direct_'+m,'target':tgt,'rank':rank,'feature':c[j]})
  for ti,tgt in enumerate(y.columns):
   for clip in (False,True):
    for sels,source in ((hsel,'hierarchical'),(dsel,'direct')):
     for mi,m in enumerate(h.METHODS):
      for control in (False,True):
       cols=np.r_[ci[sels[mi,ti]],si] if control else ci[sels[mi,ti]]; pp=pred(train,test,cols,ti,clip)
       for row,v in zip(test,pp):rows.append({'fold':f,'target':tgt,'selection':source+'_'+m,'model':'top3_style' if control else 'top3_chem','clip_training_range':clip,'row':int(row),'observed':float(ya[row,ti]),'predicted':float(v)})
    for model,cols in [('full_chem',np.setdiff1d(np.arange(xa.shape[1]),si)),('full_style',np.arange(xa.shape[1])),('style_only',si)]:
     pp=pred(train,test,cols,ti,clip)
     for row,v in zip(test,pp):rows.append({'fold':f,'target':tgt,'selection':'baseline','model':model,'clip_training_range':clip,'row':int(row),'observed':float(ya[row,ti]),'predicted':float(v)})
 pd.DataFrame(choices).to_csv(out/'direct_choices.csv',index=False);o=pd.DataFrame(rows);o.to_csv(out/'sensitivity_predictions.csv',index=False)
 mets=[]
 for (sel,model,clip,tgt),g in o.groupby(['selection','model','clip_training_range','target']):
  mse=np.mean((g.observed-g.predicted)**2);mets.append({'selection':sel,'model':model,'clip_training_range':clip,'target':tgt,'mse':float(mse),'r2':float(1-mse/max(np.var(g.observed),1e-12))})
 m=pd.DataFrame(mets);m.to_csv(out/'sensitivity_metrics.csv',index=False);print(m.groupby(['selection','model','clip_training_range']).r2.median().to_string());print('direct J',pd.DataFrame(st).groupby('selection').entity_jaccard.mean().to_dict(),'seconds',time.perf_counter()-t)
 (out/'sensitivity_metadata.json').write_text(json.dumps({'status':'computed_pending_verification','clip':'heldout predictor values clipped to corresponding training fold observed minimum and maximum; model sensitivity only; no source-data change','direct_control':'same bootstrap draws as hierarchical, standardized candidate linear Ridge coefficient magnitude, no module constraint','runtime_seconds':time.perf_counter()-t},indent=2),encoding='utf-8')
if __name__=='__main__':main()
