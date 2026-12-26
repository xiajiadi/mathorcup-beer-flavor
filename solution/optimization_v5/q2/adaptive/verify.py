"""Audit CPSS half splits, train-only scope, and raw-set metrics."""
import json
import numpy as np,pandas as pd
from pathlib import Path
import importlib.util
spec=importlib.util.spec_from_file_location('v5_adaptive',Path(__file__).parent/'experiment.py');q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)

def main():
 out=q.OUT;proto=json.loads((out/'protocol.json').read_text(encoding='utf-8'));targets=proto['target_names'];ids=[list(q.y.columns).index(t) for t in targets];scopes=[(0,np.arange(len(q.x)))]+[(f+1,q.splits[f'train_{f}']) for f in range(3)];stab=pd.read_csv(out/'pilot_stability.csv').set_index(['scope','mode','target']);tops=pd.read_csv(out/'pilot_top3.csv')
 for scope,idx in scopes:
  for mode in q.MODES:
   with np.load(out/f'consensus_{scope}_{mode}.npz') as z:
    labels=z['labels']; assert np.array_equal(z['scope_rows'],idx); co=z['co_cluster'];assert np.allclose(co,co.T) and np.allclose(np.diag(co),1)
   for ti in ids:
    with np.load(out/f'pilot_{scope}_{mode}_{ti:02}.npz') as z:
     assert np.array_equal(z['scope_rows'],idx)
     for r in range(q.PAIRS):
      a,b=q.pairs(idx,scope,r);assert not np.intersect1d(a,b).size;assert np.array_equal(np.sort(np.r_[a,b]),np.sort(idx));assert np.array_equal(np.flatnonzero(z['half_membership'][2*r]),np.sort(a));assert np.array_equal(np.flatnonzero(z['half_membership'][2*r+1]),np.sort(b))
     mod=z['mod'];ent=z['entity'];direct=z['direct'];assert np.all(mod.sum(axis=1)<=3);assert np.array_equal(mod.sum(axis=1),ent.sum(axis=1));assert np.all(direct.sum(axis=1)==3)
     row=stab.loc[(scope,mode,q.y.columns[ti])];assert np.isclose(row.entity_jaccard,q.pair_j(ent),equal_nan=True);assert np.isclose(row.module_jaccard,q.pair_j(mod),equal_nan=True);assert np.isclose(row.direct_jaccard,q.pair_j(direct))
     assert row.empty_sets==int((ent.sum(axis=1)==0).sum()); sel,freq=q.final(z,labels);actual=tops[(tops.scope==scope)&(tops['mode']==mode)&(tops.target==q.y.columns[ti])].sort_values('rank');assert list(actual.feature)==[q.candidates[j] for j in sel] and np.allclose(actual.frequency,freq)
     if scope==0 and mode=='marginal' and ti==ids[0]:
      a,b=q.pairs(idx,scope,0);mm,ee,dd=q.half(a,labels,mode,ti,float(z['l1']),float(z['alpha']));assert set(mm)==set(np.flatnonzero(mod[0])) and set(ee)==set(np.flatnonzero(ent[0])) and set(dd)==set(np.flatnonzero(direct[0]))
 o=pd.read_csv(out/'pilot_outer_predictions.csv');assert len(o)==2*5*len(targets)*250;metric=pd.read_csv(out/'pilot_outer_metrics.csv').set_index(['mode','model','target'])
 for f in range(3):assert set(o[o.fold==f].row)==set(q.splits[f'test_{f}'])
 for key,g in o.groupby(['mode','model','target']):
  mse=np.mean((g.observed-g.predicted)**2);assert np.isclose(metric.loc[key,'mse'],mse) and np.isclose(metric.loc[key,'r2'],1-mse/np.var(g.observed))
 (out/'verification.json').write_text(json.dumps({'status':'passed','checks':['all true complementary disjoint half-pairs and scope isolation','train-only co-clustering symmetry','actual half-set sizes/frequencies and jaccards','one full-scope half-fit replay','training-only final rankings','all outer rows and metrics']},indent=2),encoding='utf-8');print('V5 pilot verification passed')
if __name__=='__main__':main()
