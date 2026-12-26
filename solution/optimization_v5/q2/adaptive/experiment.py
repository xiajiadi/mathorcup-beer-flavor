"""Consensus modules and complementary-pairs pilot; all test data untouched during selection."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,time,json,argparse
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import rankdata
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.linear_model import ElasticNet,Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesRegressor
from joblib import Parallel,delayed
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import q2_optimize_v4 as old
OUT=Path(__file__).parent;OUT.mkdir(parents=True,exist_ok=True)
SEED=90243817;MNET=80;PAIRS=20;MODES=['marginal','within_style'];L1=[.25,.5,.75,.9];ALPHAS=[.01,.05,.2]
x,y,styles,candidates,_,_=old.old._load();names=list(x.columns);xa=x.to_numpy(float);ya=y.to_numpy(float);ci=np.array([names.index(c) for c in candidates]);si=np.array([i for i,v in enumerate(names) if v.startswith('style_')]);chem=np.setdiff1d(np.arange(x.shape[1]),si);splits=np.load(Path(__file__).resolve().parents[3]/'artifacts'/'splits.npz')

def impute(a,b):
 d=pd.DataFrame(a);med=d.median().fillna(0).to_numpy();return np.where(np.isfinite(a),a,med),np.where(np.isfinite(b),b,med)
def transform_style(a,b,trainstyle,teststyle,mode):
 a,b=impute(a,b)
 if mode=='within_style':
  a=a.copy();b=b.copy();globalmean=a.mean(axis=0)
  for s in np.unique(trainstyle):
   m=a[trainstyle==s].mean(axis=0);a[trainstyle==s]-=m;b[teststyle==s]-=m
  for s in set(teststyle)-set(trainstyle):b[teststyle==s]-=globalmean
 return a,b

def scaled(a,b):
 mu=a.mean(axis=0);sd=a.std(axis=0);sd[sd<1e-12]=1.;return (a-mu)/sd,(b-mu)/sd

def network(a):
 r=rankdata(a,axis=0);z,_=scaled(r,r);rho=z.T@z/len(a);np.fill_diagonal(rho,1);adj=np.clip(abs(rho),0,1)**4;np.fill_diagonal(adj,0);k=adj.sum(axis=0);den=np.minimum(k[:,None],k[None,:])+1-adj;tom=(adj@adj+adj)/np.maximum(den,1e-12);np.fill_diagonal(tom,1);return np.clip((tom+tom.T)/2,0,1)
def partition(sim,cut):
 dist=1-sim;np.fill_diagonal(dist,0);return fcluster(linkage(squareform(dist,checks=False),method='average'),t=cut,criterion='distance').astype('int32')
def consensus(scope,idx,mode):
 p=OUT/f'consensus_{scope}_{mode}.npz'
 if p.exists():
  with np.load(p) as z:return z['labels']
 pres=pd.read_csv(OUT.parent/'network_preservation_sensitivity.csv');options=pres[(pres.scope==scope)&(pres['mode']==mode)].copy();valid=options[(options.fraction_in_nonsingleton>=.70)&(options.max_module_fraction<=.30)];
 if len(valid):chosen=valid.sort_values('holdout_partition_ari_mean',ascending=False).iloc[0]
 else:
  options['violation']=(.70-options.fraction_in_nonsingleton).clip(lower=0)+(options.max_module_fraction-.30).clip(lower=0);chosen=options.sort_values(['violation','holdout_partition_ari_mean'],ascending=[True,False]).iloc[0]
 cut=float(chosen.tom_distance_cut)
 count=np.zeros((217,217),float);rng=np.random.default_rng(SEED+scope*100003+1000*(mode=='within_style'));groups=[np.flatnonzero(styles[idx]==s) for s in np.unique(styles[idx])]
 for b in range(MNET):
  sub=np.concatenate([rng.choice(g,max(1,int(np.ceil(.8*len(g)))),replace=False) for g in groups]);ii=idx[sub];a,_=transform_style(xa[ii][:,ci],xa[ii][:,ci],styles[ii],styles[ii],mode);lab=partition(network(a),cut);count+=(lab[:,None]==lab[None,:])
 mat=count/MNET;lab=partition(mat,.5);tmp=p.with_suffix('.tmp.npz');np.savez_compressed(tmp,labels=lab,co_cluster=mat,scope_rows=idx,seed=SEED+scope*100003+1000*(mode=='within_style'));tmp.replace(p);return lab

def features(train,test,labels,mode):
 a,b=transform_style(xa[train][:,ci],xa[test][:,ci],styles[train],styles[test],mode);a,b=scaled(a,b);groups=[np.flatnonzero(labels==k) for k in sorted(set(labels))];tr=[];te=[]
 for g in groups:
  if len(g)==1:v=np.ones(1)
  else:_,_,vt=np.linalg.svd(a[:,g],full_matrices=False);v=vt[0]
  tr.append(a[:,g]@v);te.append(b[:,g]@v)
 return np.array(tr).T,np.array(te).T,a,groups

def y_resid(train,test,ti,mode):
 a=ya[train,ti].copy();b=ya[test,ti].copy();base=np.repeat(a.mean(),len(test))
 if mode=='within_style':
  for s in np.unique(styles[train]):
   v=a[styles[train]==s].mean();base[styles[test]==s]=v;a[styles[train]==s]-=v
  b-=base
 return a,b

def params(idx,labels,mode,ti):
 sk=StratifiedKFold(3,shuffle=True,random_state=SEED+4321);measure=[]
 for tr0,te0 in sk.split(idx,styles[idx]):
  tr,te=idx[tr0],idx[te0];a,b,_,_=features(tr,te,labels,mode);a,b=scaled(a,b);yt,yv=y_resid(tr,te,ti,mode)
  for l in L1:
   for alpha in ALPHAS:
    model=ElasticNet(alpha=alpha,l1_ratio=l,max_iter=5000,tol=.0001).fit(a,yt);measure.append((l,alpha,float(np.mean((model.predict(b)-yv)**2))))
 df=pd.DataFrame(measure,columns=['l1','alpha','mse']).groupby(['l1','alpha'],as_index=False).mse.mean().sort_values(['mse','l1','alpha'],kind='stable');return float(df.iloc[0].l1),float(df.iloc[0].alpha)

def pairs(idx,scope,r):
 rng=np.random.default_rng(SEED+scope*100003+200000+r);left=[];right=[]
 for s in np.unique(styles[idx]):
  group=idx[styles[idx]==s].copy();rng.shuffle(group);n=len(group)//2
  # Alternate odd groups to balance overall pair sizes.
  if len(group)%2 and rng.integers(2):n+=1
  left.extend(group[:n]);right.extend(group[n:])
 return np.array(left,dtype='int32'),np.array(right,dtype='int32')

def half(train,labels,mode,ti,l1,alpha):
 a,_,chemz,groups=features(train,train,labels,mode);a,_=scaled(a,a);yt,_=y_resid(train,train,ti,mode);e=ElasticNet(alpha=alpha,l1_ratio=l1,max_iter=5000).fit(a,yt);order=np.argsort(-np.abs(e.coef_),kind='stable');chosen=[int(j) for j in order if abs(e.coef_[j])>1e-10][:3];entities=[]
 for j in chosen:
  g=groups[j];z=chemz[:,g];model=Ridge(alpha=10).fit(z,yt);entities.append(int(g[np.argmax(np.abs(model.coef_))]))
 # Same half/mode direct compound Ridge comparison: same q=3 regardless of sparse CPSS set size.
 direct=Ridge(alpha=10).fit(chemz,yt);directsel=np.argsort(-abs(direct.coef_),kind='stable')[:3]
 return chosen,entities,directsel

def run_target(scope,idx,mode,ti,labels):
 pp=OUT/f'pilot_{scope}_{mode}_{ti:02}.npz'
 if pp.exists():return
 l1,alpha=params(idx,labels,mode,ti);nmods=int(labels.max());mod=np.zeros((PAIRS*2,nmods),bool);ent=np.zeros((PAIRS*2,217),bool);direct=np.zeros_like(ent);draws=[]
 for r in range(PAIRS):
  aa,bb=pairs(idx,scope,r);assert not np.intersect1d(aa,bb).size and len(aa)+len(bb)==len(idx)
  for k,sub in enumerate((aa,bb)):
   mm,ee,dd=half(sub,labels,mode,ti,l1,alpha);mod[2*r+k,mm]=True;ent[2*r+k,ee]=True;direct[2*r+k,dd]=True;draws.append(sub)
 # Each complementary pair partition is recoverable from the explicit inclusion mask.
 mask=np.zeros((PAIRS*2,len(x)),bool)
 for k,sub in enumerate(draws):mask[k,sub]=True
 tmp=pp.with_suffix('.tmp.npz');np.savez_compressed(tmp,mod=mod,entity=ent,direct=direct,half_membership=mask,l1=l1,alpha=alpha,scope_rows=idx);tmp.replace(pp)

def pair_j(mask):
 inter=mask.astype('int16')@mask.astype('int16').T;s=mask.sum(axis=1);union=s[:,None]+s[None,:]-inter;ix=np.triu_indices(len(mask),1);valid=union[ix]>0
 return float(np.mean(inter[ix][valid]/union[ix][valid])) if valid.any() else float('nan')

def final(z,labels):
 mf=z['mod'].mean(axis=0);ef=z['entity'].mean(axis=0); # use only candidates ever selected; fill rest transparently
 order=np.lexsort((np.arange(217),-ef,-mf[labels-1],-(ef>0).astype(int)));return order[:3],ef[order[:3]]
def predict(train,test,cols,ti,seed):
 a,b=impute(xa[train][:,cols],xa[test][:,cols]);return ExtraTreesRegressor(n_estimators=80,min_samples_leaf=2,max_features=.8,random_state=seed,n_jobs=1).fit(a,ya[train,ti]).predict(b)

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=2);args=parser.parse_args();t=time.perf_counter();stab=pd.read_csv(old.OUT/'independent_seed_stability.csv');s=stab[stab.method=='skill_positive_perm'].sort_values('mean_pairwise_jaccard');targets=list(s.target.head(5))+list(s.target.tail(5));tids=[list(y.columns).index(v) for v in targets]; scopes=[(0,np.arange(len(x)))]+[(f+1,splits[f'train_{f}']) for f in range(3)];records=[];outer=[];top=[]
 (OUT/'protocol.json').write_text(json.dumps({'status':'pilot','target_names':targets,'outer_scopes':4,'consensus_subsamples':MNET,'cpss_complementary_pairs':PAIRS,'fixed_modules':'unsupervised on each full training range only','candidate_count':217,'modes':MODES,'network_cut_rule':'training-X-only: nonsingleton >= .70, max cluster <= .30, maximize network-replicate ARI; if none minimize violation','alpha_grid':ALPHAS,'l1_ratio_grid':L1,'seed':SEED,'scope':'exploratory post V3/V4 and initial V5 pilot; network rule chosen after unsupervised sensitivity; no classical error control asserted','resampling_definition':'stratified complementary near-half split with all rows assigned; no exact equal-half claim or FDR/error-control guarantee','empty_set_jaccard':'exclude both-empty comparisons; record counts','module_jaccard':'fixed train-scope module labels, incomparable to dynamic module J without qualification'},indent=2),encoding='utf-8')
 for scope,idx in scopes:
  for mode in MODES:
   labs=consensus(scope,idx,mode); Parallel(n_jobs=args.workers)(delayed(run_target)(scope,idx,mode,ti,labs) for ti in tids)
   print('V5 pilot scope',scope,'mode',mode,'done; modules',len(set(labs)),flush=True);(OUT/'progress.json').write_text(json.dumps({'scope':scope,'mode':mode,'status':'running'}),encoding='utf-8')
   for ti in tids:
    with np.load(OUT/f'pilot_{scope}_{mode}_{ti:02}.npz') as z:
     selected,freq=final(z,labs);ents=z['entity'];mods=z['mod'];direct=z['direct'];records.append({'scope':scope,'mode':mode,'target':y.columns[ti],'entity_jaccard':pair_j(ents),'module_jaccard':pair_j(mods),'direct_jaccard':pair_j(direct),'mean_set_size':float(ents.sum(axis=1).mean()),'empty_sets':int((ents.sum(axis=1)==0).sum()),'unsupported_final':int((freq==0).sum()),'alpha':float(z['alpha']),'l1_ratio':float(z['l1'])})
     for rank,j in enumerate(selected,1):top.append({'scope':scope,'mode':mode,'target':y.columns[ti],'rank':rank,'feature':candidates[j],'module':int(labs[j]),'frequency':float(freq[rank-1]),'unsupported':bool(freq[rank-1]==0)})
     if scope:
      test=splits[f'test_{scope-1}'];train=idx
      for model,cols in [('top3_chem',ci[selected]),('top3_style',np.r_[ci[selected],si]),('full_chem',chem),('full_style',np.arange(x.shape[1])),('style_only',si)]:
       yp=predict(train,test,cols,ti,SEED+400000+scope*10000+ti*10+len(outer)%10)
       for row,val in zip(test,yp):outer.append({'fold':scope-1,'mode':mode,'target':y.columns[ti],'model':model,'row':int(row),'observed':float(ya[row,ti]),'predicted':float(val)})
 pd.DataFrame(records).to_csv(OUT/'pilot_stability.csv',index=False);pd.DataFrame(top).to_csv(OUT/'pilot_top3.csv',index=False);p=pd.DataFrame(outer);p.to_csv(OUT/'pilot_outer_predictions.csv',index=False);metrics=[]
 for (mode,model,target),g in p.groupby(['mode','model','target']):
  mse=float(np.mean((g.observed-g.predicted)**2));metrics.append({'mode':mode,'model':model,'target':target,'mse':mse,'r2':1-mse/max(np.var(g.observed),1e-12)})
 pd.DataFrame(metrics).to_csv(OUT/'pilot_outer_metrics.csv',index=False);summary={'status':'pilot_pending_verification','targets':targets,'scope0_mean_entity_jaccard':pd.DataFrame(records).query('scope==0').groupby('mode').entity_jaccard.mean().to_dict(),'scope0_mean_module_jaccard':pd.DataFrame(records).query('scope==0').groupby('mode').module_jaccard.mean().to_dict(),'scope0_mean_direct_jaccard':pd.DataFrame(records).query('scope==0').groupby('mode').direct_jaccard.mean().to_dict(),'median_outer_r2':{str(k):float(v) for k,v in pd.DataFrame(metrics).groupby(['mode','model']).r2.median().items()},'seconds':time.perf_counter()-t};(OUT/'pilot_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
