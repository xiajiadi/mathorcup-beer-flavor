"""Outer-test conditional-residual permutation; diagnostic only, never for selection."""
import sys,json
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('v5_adaptive',Path(__file__).parent/'experiment.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
import numpy as np,pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
out=q.OUT;top=pd.read_csv(out/'pilot_top3.csv');rows=[]
for fold in range(3):
 train=q.splits[f'train_{fold}'];test=q.splits[f'test_{fold}'];
 for mode in q.MODES:
  with np.load(out/f'consensus_{fold+1}_{mode}.npz') as z:labs=z['labels'].copy()
  for tgt in top.target.unique():
   ti=list(q.y.columns).index(tgt);sel=top[(top.scope==fold+1)&(top['mode']==mode)&(top.target==tgt)].sort_values('rank');selected=[q.candidates.index(x) for x in sel.feature];cols=np.r_[q.ci[selected],q.si] if mode=='within_style' else q.ci[selected]
   a,b=q.impute(q.xa[train][:,cols],q.xa[test][:,cols]);model=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,random_state=q.SEED+900000+fold*1000+ti*2+(mode=='within_style'),n_jobs=1).fit(a,q.ya[train,ti]);yp=model.predict(b);base=np.mean((yp-q.ya[test,ti])**2)
   for k,j in enumerate(selected):
    peers=np.flatnonzero((labs==labs[j])&(np.arange(217)!=j));cc=np.r_[q.ci[peers],q.si];ct,cv=q.impute(q.xa[train][:,cc],q.xa[test][:,cc]);ct,cv=q.scaled(ct,cv);tj,vj=q.impute(q.xa[train][:,[q.ci[j]]],q.xa[test][:,[q.ci[j]]]);rr=Ridge(alpha=10).fit(ct,tj[:,0]);fit=rr.predict(cv);resid=vj[:,0]-fit;rng=np.random.default_rng(q.SEED+3000000+fold*10000+ti*100+k);delta=[]
    for rep in range(5):
     perm=resid.copy()
     for sty in np.unique(q.styles[test]):
      g=np.flatnonzero(q.styles[test]==sty)
      if len(g)>1:perm[g]=resid[rng.permutation(g)]
     bb=b.copy();bb[:,k]=fit+perm;pred=model.predict(bb);delta.append(float(np.mean((pred-q.ya[test,ti])**2)-base))
    rows.append({'fold':fold,'mode':mode,'target':tgt,'feature':q.candidates[j],'module_size':len(peers)+1,'delta_mse_mean':float(np.mean(delta)),'delta_mse_sd':float(np.std(delta,ddof=1)),'n_repeats':len(delta),'purpose':'heldout_diagnostic_only'})
pd.DataFrame(rows).to_csv(out/'pilot_conditional_diagnostic.csv',index=False);(out/'conditional_metadata.json').write_text(json.dumps({'status':'complete','note':'outer-test residual permutation is a diagnostic only; never used for selection or weighting','regressor':'Ridge module peers plus style, train-only','repeats':5},indent=2),encoding='utf-8');print('conditional diagnostics',len(rows))
