"""Unsupervised TOM-cut sensitivity: no response y or held-out outer data."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]));import q2_optimize_v5 as q
import numpy as np,pandas as pd
from sklearn.metrics import adjusted_rand_score
cuts=[.90,.95,.98,.99]; records=[];start=time.perf_counter()
for scope,idx in [(0,np.arange(len(q.x)))]+[(f+1,q.splits[f'train_{f}']) for f in range(3)]:
 for mode in q.MODES:
  rng=np.random.default_rng(q.SEED+scope*100003+3000000+1000*(mode=='within_style'));groups=[np.flatnonzero(q.styles[idx]==s) for s in np.unique(q.styles[idx])];parts=[]
  for b in range(40):
   sub=np.concatenate([rng.choice(g,max(1,int(np.ceil(.8*len(g)))),replace=False) for g in groups]);ids=idx[sub];a,_=q.transform_style(q.xa[ids][:,q.ci],q.xa[ids][:,q.ci],q.styles[ids],q.styles[ids],mode);tom=q.network(a);parts.append([q.partition(tom,cut) for cut in cuts])
  for k,cut in enumerate(cuts):
   co=np.mean([parts[b][k][:,None]==parts[b][k][None,:] for b in range(20)],axis=0);labels=q.partition(co,.5);sizes=np.unique(labels,return_counts=True)[1];aris=[adjusted_rand_score(labels,parts[b][k]) for b in range(20,40)];records.append({'scope':scope,'mode':mode,'tom_distance_cut':cut,'train_partition_count':20,'holdout_partition_count':20,'n_modules':len(sizes),'singleton_count':int((sizes==1).sum()),'fraction_in_nonsingleton':float(sizes[sizes>1].sum()/217),'max_module_fraction':float(max(sizes)/217),'holdout_partition_ari_mean':float(np.mean(aris)),'holdout_partition_ari_sd':float(np.std(aris,ddof=1))})
  print('unsupervised network sensitivity',scope,mode,flush=True)
p=pd.DataFrame(records);p.to_csv(q.OUT/'network_preservation_sensitivity.csv',index=False);(q.OUT/'network_preservation_metadata.json').write_text(json.dumps({'status':'complete','data':'each training scope X only; no y used','training_networks':20,'separately_seeded_holdout_networks':20,'cuts':cuts,'seconds':time.perf_counter()-start,'note':'ARI can favor trivial partitions; inspect singleton and max cluster fractions before any choice; exploratory candidate cut evaluation'},indent=2),encoding='utf-8');print(p.to_string(index=False))
