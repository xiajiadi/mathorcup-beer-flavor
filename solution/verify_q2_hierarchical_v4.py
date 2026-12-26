"""Independent hierarchical resample and outer evidence audit."""
import sys,json
from pathlib import Path
import numpy as np,pandas as pd
import q2_hierarchical_v4 as h

def main():
 x,y,styles,c,_,_=h.v4.old._load();xa=x.to_numpy(float);ya=y.to_numpy(float);names=list(x.columns);ci=np.array([names.index(v) for v in c]);splits=np.load(Path(__file__).parent/'artifacts'/'splits.npz');out=h.OUT
 for scope,n in [(0,60),(1,20),(2,20),(3,20)]:
  train=np.arange(len(x)) if scope==0 else splits[f'train_{scope-1}'];test=[] if scope==0 else splits[f'test_{scope-1}']
  for r in range(n):
   with np.load(out/f'checkpoint_{scope}_{r:03}.npz') as z:
    assert np.array_equal(z['scope_rows'],train);draw,oob=h.stylesamp(styles[train],scope,r);assert np.array_equal(draw,z['draw']) and np.array_equal(oob,z['oob']);assert not np.intersect1d(train[draw],test).size
    labs=z['labels'];choices=z['choices']; masks=z['module_union']
    for mi in range(2):
     for ti in range(50):
      cs=choices[mi,ti];assert len(set(cs))==3 and len(set(labs[cs]))==3
      assert np.array_equal(masks[mi,ti],np.isin(labs,labs[cs]))
 with np.load(out/'checkpoint_0_000.npz') as z:
  a=xa[z['scope_rows'][z['draw']]][:,ci];b=xa[z['scope_rows'][z['oob']]][:,ci]; _,_,groups,hub,var,zz=h.build(a,b);assert np.allclose(var,z['pc1_variance'],atol=1e-6)
  med=np.nan_to_num(np.nanmedian(a,axis=0));assert np.array_equal(h.network(np.where(np.isfinite(a),a,med)),z['labels'])
 top=pd.read_csv(out/'top3.csv');assert len(top)==300 and not top.duplicated(['selection','target','feature']).any()
 choices=pd.read_csv(out/'outer_choices.csv');assert len(choices)==3*2*50*3
 for _,g in choices.groupby(['fold','selection','target']):assert len(g)==3 and g.training_module.nunique()==3
 o=pd.read_csv(out/'outer_predictions.csv');assert len(o)==7*50*250
 for f in range(3):assert set(o[o.fold==f].row)==set(splits[f'test_{f}'])
 metrics=pd.read_csv(out/'outer_metrics.csv').set_index(['selection','model','target'])
 for key,g in o.groupby(['selection','model','target']):
  mse=np.mean((g.observed-g.predicted)**2); assert np.isclose(metrics.loc[key,'mse'],mse) and np.isclose(metrics.loc[key,'r2'],1-mse/np.var(g.observed))
 st=pd.read_csv(out/'stability.csv').set_index(['selection','target']);files=h.counts(0,60);zz=[{k:z[k].copy() for k in ('choices','module_union')} for z in files]
 for z in files:z.close()
 for mi,method in enumerate(h.METHODS):
  for ti,tgt in enumerate(y.columns):
   vals=[];uv=[]
   for i,a in enumerate(zz):
    for b in zz[i+1:]:
     aa=set(a['choices'][mi,ti]);bb=set(b['choices'][mi,ti]);vals.append(len(aa&bb)/len(aa|bb));aa=a['module_union'][mi,ti];bb=b['module_union'][mi,ti];uv.append((aa&bb).sum()/(aa|bb).sum())
   assert np.isclose(st.loc[(method,tgt),'entity_jaccard'],np.mean(vals));assert np.isclose(st.loc[(method,tgt),'module_union_jaccard'],np.mean(uv))
 sp=pd.read_csv(out/'sensitivity_predictions.csv');sm=pd.read_csv(out/'sensitivity_metrics.csv').set_index(['selection','model','clip_training_range','target']);assert len(sp)==11*2*50*250
 for key,g in sp.groupby(['selection','model','clip_training_range','target']):
  mse=np.mean((g.observed-g.predicted)**2);assert np.isclose(sm.loc[key,'mse'],mse) and np.isclose(sm.loc[key,'r2'],1-mse/np.var(g.observed))
 # Original, unclipped results reproduced by separate sensitivity implementation.
 a=o.copy();a['selection']=a.selection.replace({'marginal':'hierarchical_marginal','within_style':'hierarchical_within_style'});keys=['fold','target','selection','model','row'];a=a.set_index(keys).sort_index();b=sp[~sp.clip_training_range].set_index(keys).sort_index().loc[a.index];assert np.allclose(a.predicted,b.predicted,atol=1e-9)
 # Independently refit the direct coefficient control on identical draws.
 import importlib.util
 spec=importlib.util.spec_from_file_location('h_direct',out/'sensitivity_and_direct.py');direct=importlib.util.module_from_spec(spec);spec.loader.exec_module(direct)
 d=direct.direct(0,60);dst=pd.read_csv(out/'direct_stability.csv').set_index(['selection','target'])
 for mi,method in enumerate(h.METHODS):
  for ti,tgt in enumerate(y.columns):
   sets=[set(z) for z in d[:,mi,ti]];vals=[len(a&b)/len(a|b) for i,a in enumerate(sets) for b in sets[i+1:]]
   assert np.isclose(dst.loc[('direct_'+method,tgt),'entity_jaccard'],np.mean(vals))
 summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));summary['status']='verified';summary['verification_status']='passed';(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 (out/'verification.json').write_text(json.dumps({'status':'passed','checks':['120 scopes exact train-only bootstrap draw and oob','per-bootstrap selected entities from three distinct local modules and correct module unions','full replicate network and eigengene variance replay','all target entity and module union jaccards','outer rows and metrics','original vs independent no-clipping prediction replay','clipped and raw metrics','same draw direct ridge refit and stability']},indent=2),encoding='utf-8');print('hierarchical verification passed')
if __name__=='__main__':main()
