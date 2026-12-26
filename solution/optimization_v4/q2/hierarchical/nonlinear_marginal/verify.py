"""Replay nonlinear marginal selector and its three-fold outputs."""
import sys,importlib.util,json
from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).resolve().parent;spec=importlib.util.spec_from_file_location('nl',p/'experiment.py');nl=importlib.util.module_from_spec(spec);spec.loader.exec_module(nl)
def main():
 for scope,n in [(0,60),(1,20),(2,20),(3,20)]:
  for r in range(n):
   with np.load(p/f'checkpoint_{scope}_{r:03}.npz') as z:assert int(z['scope'])==scope and int(z['rep'])==r and z['mdi'].shape==(2,50,217)
 rank,sel=nl.ranks(0,60);s=pd.read_csv(p/'stability.csv').set_index(['selection','target']);ev=pd.read_csv(p/'candidate_frequency.csv').set_index(['selection','target','feature'])
 for mi,m in enumerate(nl.METHODS):
  for ti,tgt in enumerate(nl.y.columns):
   mask=rank[:,mi,ti]<=3;mat=mask.astype('int16');inter=mat@mat.T;ix=np.triu_indices(60,1);assert np.isclose(s.loc[(m,tgt),'entity_jaccard'],(inter/(6-inter))[ix].mean()); assert np.allclose(ev.loc[(m,tgt),:].selection_frequency,mask.mean(axis=0))
 top=pd.read_csv(p/'top3.csv');assert len(top)==300 and not top.duplicated(['selection','target','feature']).any()
 choices=pd.read_csv(p/'outer_choices.csv');o=pd.read_csv(p/'outer_predictions.csv');assert len(o)==7*50*250
 for f in range(3):
  assert set(o[o.fold==f].row)==set(nl.splits[f'test_{f}']);_,selected=nl.ranks(f+1,20)
  for mi,m in enumerate(nl.METHODS):
   for ti,tgt in enumerate(nl.y.columns):
    a=choices[(choices.fold==f)&(choices.selection==m)&(choices.target==tgt)].sort_values('rank');assert list(a.feature)==[nl.candidates[j] for j in selected[mi,ti]]
  replay=pd.DataFrame(nl.eval_one(f,0,selected));saved=o[(o.fold==f)&(o.target==nl.y.columns[0])];keys=['selection','model','row'];a=replay.set_index(keys).sort_index();b=saved.set_index(keys).sort_index();assert np.allclose(a.predicted,b.predicted,atol=1e-10)
 metrics=pd.read_csv(p/'outer_metrics.csv').set_index(['selection','model','target'])
 for key,g in o.groupby(['selection','model','target']):
  mse=np.mean((g.observed-g.predicted)**2); assert np.isclose(metrics.loc[key,'mse'],mse) and np.isclose(metrics.loc[key,'r2'],1-mse/np.var(g.observed))
 summary=json.loads((p/'summary.json').read_text(encoding='utf-8'));summary['status']='verified';(p/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');(p/'verification.json').write_text(json.dumps({'status':'passed','checks':['120 cache metadata','candidate frequency and entity jaccard','fold-specific selection and rows','replay seven estimators per fold on first target','outer metric recalculation']},indent=2),encoding='utf-8');print('nonlinear verification passed')
if __name__=='__main__':main()

