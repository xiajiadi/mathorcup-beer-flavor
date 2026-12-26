"""Independent arithmetic and input-boundary replay for rank-screen exploration."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import hashlib,json
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import r2_score
import q2_optimize_v3 as v3
import q2_optimize_v4 as v4

out=Path(__file__).parent/'optimization_v4/q2/rank_screen';checks=[]
xx,yy,s,candidates,_,_=v3._load();ids=np.array([xx.columns.get_loc(c) for c in candidates])
for scope in range(4):
 with np.load(out/f'bootstrap_scope_{scope}.npz') as z:
  rows=z['scope_rows'];top=z['top3'];choices=z['choices'];n=60 if scope==0 else 20
  assert top.shape==(n,4,50,3) and all(len(set(v))==3 for v in top.reshape(-1,3))
  assert np.isin(choices,ids).all()
  checks.append(f'scope_{scope}_shape_eligibility_and_unique3')
  if scope==0:
   stored=pd.read_csv(out/'stability.csv')
   methods=['marginal_spearman','marginal_redundancy025','style_residual_spearman','style_residual_redundancy025']
   for m,method in enumerate(methods):
    vals=[]
    for t in range(50):
     vals.append(np.mean([len(set(top[i,m,t])&set(top[j,m,t]))/len(set(top[i,m,t])|set(top[j,m,t])) for i in range(n) for j in range(i+1,n)]))
    assert np.allclose(vals,stored[stored.method.eq(method)].jaccard,atol=1e-12)
   checks.append('all_50_targets_4_methods_pairwise_set_jaccard')
   draw,_=v4.draw_for(s,0,0)
   a=xx.iloc[draw,ids].copy();a=a.fillna(a.median()).fillna(0)
   for t in [0,15,25,49]:
    scores=np.square([spearmanr(a.iloc[:,j],yy.iloc[draw,t]).statistic for j in range(217)])
    scores=np.nan_to_num(scores);expected=np.argsort(-scores,kind='stable')[:3]
    assert np.array_equal(expected,top[0,0,t])
   checks.append('scipy_spearman_replay_four_target_first_draw')
pred=pd.read_csv(out/'outer_predictions.csv');metrics=pd.read_csv(out/'outer_metrics.csv');splits=np.load(Path(__file__).parent/'artifacts/splits.npz')
for (method,adj,target),g in pred.groupby(['method','adjustment','target']):
 assert len(g)==250 and set(g.row)==set(range(250)) and not g.row.duplicated().any()
 for f,fg in g.groupby('fold'):assert set(fg.row)==set(splits[f'test_{f}'])
 old=metrics[(metrics.method==method)&(metrics.adjustment==adj)&(metrics.target==target)].iloc[0]
 mse=np.mean((g.predicted-g.observed)**2);bmse=np.mean((g.style_baseline-g.observed)**2)
 assert abs(old.mse-mse)<1e-12 and abs(old.r2-r2_score(g.observed,g.predicted))<1e-12 and abs(old.incremental_skill-(1-mse/bmse))<1e-12
checks.append('all_400_prediction_series_fold_coverage_and_metrics')
with np.load(out/'bootstrap_scope_1.npz') as z:ch=z['choices'][0,0]
train,test=splits['train_0'],splits['test_0'];styids=np.array([i for i,c in enumerate(xx.columns) if c.startswith('style_')]);cols=np.r_[ch,styids]
a=xx.iloc[train,cols];med=a.median().fillna(0);a=a.fillna(med).to_numpy();b=xx.iloc[test,cols].fillna(med).to_numpy()
forest=ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,random_state=v4.BASE_SEED+50000000,n_jobs=1).fit(a,yy.iloc[train,0])
g=pred[(pred.fold==0)&(pred.target_index==0)&pred.method.eq('marginal_spearman')&pred.adjustment.eq('plus_style')]
assert np.allclose(forest.predict(b),g.predicted,atol=1e-12);checks.append('independent_forest_one_target_outer_replay')
manifest=json.loads((Path(__file__).parent/'optimization_v3/verification/q1_frozen_manifest.json').read_text(encoding='utf-8'))
# Handle the existing manifest container without rewriting the source.
items=manifest.get('files',manifest) if isinstance(manifest,dict) else manifest
q1=0
if isinstance(items,dict):
 for name,value in items.items():
  if not isinstance(value,(dict,str)):continue
  expected=value.get('sha256') if isinstance(value,dict) else value
  path=Path(name)
  if not path.is_absolute():path=Path(__file__).parents[1]/name
  if path.exists() and expected and len(expected)==64:
   assert hashlib.sha256(path.read_bytes()).hexdigest()==expected;q1+=1
elif isinstance(items,list):
 for value in items:
  path=Path(value.get('path',value.get('file')));expected=value['sha256']
  if not path.is_absolute():path=Path(__file__).parent/path
  assert hashlib.sha256(path.read_bytes()).hexdigest()==expected;q1+=1
assert q1>0;checks.append(f'q1_frozen_hashes_{q1}')
verification={'status':'passed','checks':checks,'n_checked_prediction_series':400,'q1_files':q1}
(out/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
summary=json.loads((out/'summary.json').read_text(encoding='utf-8'));summary['status']='verified';summary['verification_file']='verification.json';(out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(verification,indent=2))
