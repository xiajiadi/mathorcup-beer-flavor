"""Read-only historical caches -> independent chance-adjusted stability audit."""
import json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
import q2_cluster_mcr_challenger as control
ROOT=Path(__file__).parent;OUT=control.OUT;OUT.mkdir(parents=True,exist_ok=True)
_,yy,_,candidates,_,_=control.source._load();targets=list(yy.columns);records=[];inputs=[]
def source_hash(path):inputs.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
def add(method,mask,ts,unit,resampling):
 for ti,t in enumerate(ts):records.append(dict(method=method,target=t,unit=unit,resampling=resampling,n_replicates=mask.shape[0],universe=mask.shape[2],**control.stats(mask[:,ti])))
v4=ROOT/'optimization_v4/q2';cache=[]
for rep in range(60):
 p=v4/f'checkpoint_0_{rep:03}.npz';source_hash(p)
 with np.load(p) as z:cache.append((z['mdi'],z['shap'],z['perm'],z['skill']))
import q2_optimize_v4 as prior
sc=prior.scores(*[np.stack([r[k] for r in cache]) for k in range(4)])
for mi,name in enumerate(prior.METHODS):
 top=np.argsort(-sc[mi],axis=-1,kind='stable')[:,:,:3];mask=np.zeros((60,50,217),bool);np.put_along_axis(mask,top,True,axis=2);add('V4_'+name,mask,targets,'molecule','V4 same60 stratified bootstrap')
p=ROOT/'optimization_v4/q2/rank_screen/bootstrap_scope_0.npz';source_hash(p)
with np.load(p) as z:top=z['top3']
for mi,name in enumerate(['marginal_spearman','marginal_redundancy025','style_residual_spearman','style_residual_redundancy025']):
 mask=np.zeros((60,50,217),bool);np.put_along_axis(mask,top[:,mi],True,axis=2);add('rank_'+name,mask,targets,'molecule','V4 same60 stratified bootstrap')
for path,label in [(ROOT/'optimization_v5/q2','V5_initial'),(ROOT/'optimization_v5/q2/adaptive','V5_adaptive')]:
 for mode in ['marginal','within_style']:
  for p in sorted(path.glob(f'pilot_0_{mode}_*.npz')):
   ti=int(p.stem.split('_')[-1]);source_hash(p)
   with np.load(p) as z:
    add(label+'_'+mode,z['entity'][:,None,:],[targets[ti]],'molecule','V5 stratified complementary near-half, unequal halves possible')
    add(label+'_'+mode,z['mod'][:,None,:],[targets[ti]],'fixed_scope_cluster','V5 stratified complementary near-half, unequal halves possible')
out=pd.DataFrame(records);out.to_csv(OUT/'historical_chance_stability.csv',index=False);agg=out.groupby(['method','unit','resampling'],as_index=False).agg(n_targets=('target','size'),mean_jaccard=('jaccard','mean'),mean_nogueira=('nogueira','mean'),mean_set_size=('mean_set_size','mean'),total_empty=('empty_sets','sum'));agg.to_csv(OUT/'historical_chance_summary.csv',index=False)
# Formula sanity controls include chance correction and degenerate handling.
fixed=np.zeros((50,217),bool);fixed[:,:3]=True;assert control.chance_stability(fixed)==1.
rng=np.random.default_rng(144);random=np.zeros((10000,217),bool)
for row in random:row[rng.choice(217,3,replace=False)]=True
random_score=control.chance_stability(random);assert abs(random_score)<.005
assert control.chance_stability(np.zeros((50,217),bool)) is None
assert control.chance_stability(np.ones((50,217),bool)) is None
manifest={'status':'passed','script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'inputs':inputs,'no_old_output_modified':True,'sanity_fixed':1,'sanity_random':random_score,'undefined_all_empty_or_full':'null, not converted to 1','warning':'points on different resampling or feature universes must not be presented as paired method improvement'};(OUT/'chance_audit_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(agg.to_string(index=False))
