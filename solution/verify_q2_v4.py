"""Independent replay and reduction of Q2 V4 saved outputs."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import mean_squared_error
import q2_optimize_v4 as q

def main():
 out=q.OUT;x,y,styles,candidates,_,_=q.old._load();names=list(x.columns);cidx=np.array([names.index(c) for c in candidates]);xa=x.to_numpy(float);ya=y.to_numpy(float)
 splits=np.load(Path(__file__).parent/'artifacts'/'splits.npz'); reductions=[]
 for scope,n in [(0,60),(1,20),(2,20),(3,20)]:
  valid=np.arange(len(x)) if scope==0 else splits[f'train_{scope-1}']; target_test=[] if scope==0 else splits[f'test_{scope-1}']
  for r in range(n):
   with np.load(out/f'checkpoint_{scope}_{r:03}.npz') as z:
    assert np.array_equal(z['scope_rows'],valid)
    draw,oob=q.draw_for(styles[valid],scope,r);assert np.array_equal(draw,z['draw']) and np.array_equal(oob,z['oob'])
    assert len(np.intersect1d(valid[draw],target_test))==0
    assert all(z[k].shape==(50,217) for k in ['mdi','shap','perm']) and z['skill'].shape==(50,)
  if scope==0:
   rr=q.read_reps(0,60);top,sc=q.top_rows(rr)
   for mi,method in enumerate(q.METHODS):
    for ti,target in enumerate(y.columns):
     b=np.zeros((60,217),dtype='int16'); b[np.arange(60)[:,None],top[mi,:,ti,:]]=1
     inter=b@b.T; un=6-inter;ii=np.triu_indices(60,1);j=(inter/un)[ii].mean();reductions.append((method,target,j))
 st=pd.read_csv(out/'independent_seed_stability.csv').set_index(['method','target'])
 assert all(np.isclose(st.loc[(m,t),'mean_pairwise_jaccard'],v) for m,t,v in reductions)
 # Exact first-target first-replicate model replay (same draw, SHAP and random stream).
 with np.load(out/'checkpoint_0_000.npz') as z:
  replay=q.fit_rep(0,0,xa,ya[:,:1],styles,names,cidx,[0])
  assert all(np.allclose(replay[k][0],z[k][0],rtol=1e-6,atol=1e-7) for k in ['mdi','shap','perm'])
 assert len(pd.read_csv(out/'all_candidate_evidence.csv'))==3*50*217
 final=pd.read_csv(out/'final_top3.csv');assert len(final)==3*50*3 and not final.duplicated(['method','target','feature']).any()
 oo=pd.read_csv(out/'outer_predictions.csv'); assert len(oo)==4*50*250
 for f in range(3):assert set(oo[oo.fold==f].row)==set(splits[f'test_{f}'])
 assert not oo.duplicated(['fold','target','method','row']).any()
 # Refit and replay all four models for one held-out target/fold.
 f=0; ti=0; fold_rows=pd.read_csv(out/'outer_fold_top3.csv'); choices=np.zeros((3,1,3),dtype=int)
 for mi,method in enumerate(q.METHODS):
  selected=fold_rows[(fold_rows.fold==f)&(fold_rows.method==method)&(fold_rows.target==y.columns[ti])].sort_values('rank')
  choices[mi,0]=[candidates.index(v) for v in selected.feature]
 replay_outer=pd.DataFrame(q.fit_outer(f,splits['train_0'],splits['test_0'],xa,ya[:,[ti]],styles,names,cidx,choices,[ti]))
 for method,g in replay_outer.groupby('method'):
  expected=oo[(oo.fold==f)&(oo.target==y.columns[ti])&(oo.method==method)].sort_values('row')
  assert np.array_equal(g.sort_values('row').row.to_numpy(),expected.row.to_numpy())
  assert np.allclose(g.sort_values('row').predicted,expected.predicted,atol=1e-10)
 met=pd.read_csv(out/'outer_metrics.csv').set_index(['method','target'])
 for key,g in oo.groupby(['method','target']):
  mse=mean_squared_error(g.observed,g.predicted);base=mean_squared_error(g.observed,g.style_baseline)
  assert np.isclose(met.loc[key,'mse'],mse) and np.isclose(met.loc[key,'incremental_skill'],1-mse/base)
 summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));summary['status']='verified';summary['verification_status']='passed';(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 (out/'verification.json').write_text(json.dumps({'status':'passed','checks':['120 checkpoint scope, seeds and heldout isolation','first full replicate first target actual fit replay mdi shap permutation','independent seed pairwise jaccard','all outputs shapes and unique targets/features','outer test fold rows, one target all four models replay, and metric recalculation']},indent=2),encoding='utf-8')
 print('V4 verification passed')
if __name__=='__main__':main()
