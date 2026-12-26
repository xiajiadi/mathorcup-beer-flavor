"""Strict-Proxy model-specific tree split challenger, isolated from V3/V4/V5."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np,pandas as pd,joblib
from scipy.stats import qmc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.covariance import LedoitWolf
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold,cross_val_score
from sklearn.svm import SVC
import q3
import q3_optimize_v3 as base
import q3_optimize_v5 as v5
from data import ARTIFACTS,load_data
ROOT=Path(__file__).resolve().parent;OUT=ROOT/'challengers_20261028/q3_tree_threshold';SEED=20261028;TOL=1e-8
PILOT=[230,209,119,90,124]
BANDED=False
STABLE=False
REPLAY=False
SECOND=False

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def diagnose():
 d=load_data();targets=d['target_names'].astype(str);beers=d['beers'];styles=d['styles'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');rows=[];components=[];freeze=json.loads((ROOT/'optimization_v3/verification/q1_frozen_manifest.json').read_text(encoding='utf8'))
 for f in freeze:
  if sha(ROOT/f['file'])!=f['sha256']:raise RuntimeError('Q1 frozen manifest mismatch: '+f['file'])
 raw=[('legacy_600',ROOT/'optimization_v3/q3/q3v3_candidates.csv','fold_local_legacy_sparse'),('coordinate_600',ROOT/'optimization_v3/q3/coordinate_cone_exploratory/q3v3_candidates.csv','coordinate_cone_exploratory'),('neighbor_600',ROOT/'optimization_v4/q3/neighbor/q3v3_candidates.csv','neighbor_module_v4')]
 for fold in range(3):
  predictor=joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib');ids=[i for i,t in enumerate(targets) if t.lower() in {x.lower() for x in q3.SENSORY_DEFECTS}]
  for k,model in enumerate(predictor.models):
   valid=np.flatnonzero(np.isfinite(model.builder.imputer_.statistics_));components.append({'fold':fold,'component_index':k,'family':model.family,'augmented':model.builder.augmented,'valid_original_count':len(valid),'all_original_numeric_present':bool(len(valid)==len(d['feature_names'])),'scaled_width':len(model.builder.scaler_.mean_),'missing_indicator_count':len(model.builder.imputer_.indicator_.features_),'module_count':len(model.builder.modules_),'risk_raw_weights_json':json.dumps({str(targets[i]):float(predictor.weights[i+50,k]) for i in ids})})
  cm=predictor.conformal[0];components.append({'fold':fold,'component_index':-1,'family':'conformal_'+cm.family,'augmented':cm.builder.augmented,'valid_original_count':int(np.isfinite(cm.builder.imputer_.statistics_).sum()),'all_original_numeric_present':bool(np.isfinite(cm.builder.imputer_.statistics_).sum()==len(d['feature_names'])),'scaled_width':len(cm.builder.scaler_.mean_),'missing_indicator_count':len(cm.builder.imputer_.indicator_.features_),'module_count':len(cm.builder.modules_),'risk_raw_weights_json':'upper_raw_guard_component'})
  for label,file,method in raw:
   allc=pd.read_csv(file);allc=allc[(allc.scope=='outer_oof')&(allc.fold==fold)&(allc.method==method)]
   for source_global in splits[f'test_{fold}']:
    if styles[source_global]!=q3.SOURCE_STYLE:continue
    beer=int(beers[source_global]);g=allc[allc.beer==beer];local=g[g.movement_mean_abs_training_scale<=.1];opp=local[(local.target_distance_reduction>TOL)&(local.movement_mean_abs_training_scale>=.01)];risk=[c for c in g if c.startswith('raw_delta_') or c.startswith('upper_delta_')];rec={'fold':fold,'beer':beer,'method':label,'n_saved_candidates':len(g),'n_local':len(local),'n_local_move_and_gain':len(opp),'n_local_strict':int(local.strict_feasible.sum()),'n_strict_all':int(g.strict_feasible.sum()),'max_local_gain':float(local.target_distance_reduction.max()) if len(local) else None,'diacetyl_missing':bool(not np.isfinite(d['X_raw'][source_global,q3._find_feature(d['feature_names'].astype(str),'X2.3.butanedione')])), 'note':'saved candidate conditional risk rates; not a proof of infeasibility'}
    for x in risk:rec['violation_rate_'+x]=float((opp[x]>TOL).mean()) if len(opp) else None
    rows.append(rec)
 pd.DataFrame(rows).to_csv(OUT/'eleven_source_existing_candidate_diagnostics.csv',index=False);pd.DataFrame(components).to_csv(OUT/'q1_component_mapping.csv',index=False);print('diagnostics',len(rows),'source_beers',len(set(x['beer'] for x in rows)))

def add_events(events,owner,builder,collection,source,scale,free):
 valid=np.flatnonzero(np.isfinite(builder.imputer_.statistics_));mean=builder.scaler_.mean_;std=builder.scaler_.scale_;valid_len=len(valid)
 for pos,thresholds in collection.items():
  if pos>=valid_len:continue  # missing indicators and derived extras not bijective
  j=int(valid[pos]);
  if not free[j] or not np.isfinite(std[pos]) or std[pos]<=0:continue
  arr=np.asarray(thresholds,float);arr=arr[np.isfinite(arr)]
  if not len(arr):continue
  raw=arr*std[pos]+mean[pos];delta=(raw-source[j])/scale[j];idx=np.where((np.abs(delta)>=(.10 if BANDED else .03))&(np.abs(delta)<=1.5))[0]
  if not len(idx):continue
  # Nearest threshold in either direction at multiple radii gives feasible
  # local candidates without assuming a tree's full active path.
  for side in [-1,1]:
   choices=idx[np.sign(delta[idx])==side]
   if len(choices):
    i=choices[np.argmin(np.abs(np.abs(delta[choices])-.30) if BANDED else np.abs(delta[choices]))];events.append({'feature_index':j,'component':owner,'builder_pos':int(pos),'threshold_scaled':float(arr[i]),'threshold_raw':float(raw[i]),'delta_train_scale':float(delta[i]),'scaler_mean':float(mean[pos]),'scaler_scale':float(std[pos])})

def extract_events(predictor,source,scale,free,riskids):
 events=[]
 for owner,model in [('catboost',predictor.models[4]),('catboost_network',predictor.models[5]),('upper_guard_catboost',predictor.conformal[0])]:
  assert model.family.startswith('CatBoost') and model.groups[2].min()<=riskids[0]+50;add_events(events,owner,model.builder,model.model[2].get_borders(),source,scale,free)
 # Risk-target-specific GradientBoosting trees; only original scaled slots.
 m=predictor.models[3];assert m.family=='Nature_GBR'
 for j in riskids:
  reg=m.model.estimators_[j+50];collect={}
  for tree in reg.estimators_.ravel():
   tr=tree.tree_;mask=tr.feature>=0
   for feature,threshold in zip(tr.feature[mask],tr.threshold[mask]):collect.setdefault(int(feature),[]).append(float(threshold))
  add_events(events,'gradient_boosting_'+str(j),m.builder,collect,source,scale,free)
 # ExtraTrees is a multioutput shared partition, so all of its original feature
 # splits are eligible; other ensemble members remain in real prediction.
 m=predictor.models[2];assert m.family=='ExtraTrees';collect={}
 for tree in m.model.estimators_:
  tr=tree.tree_;mask=tr.feature>=0
  for feature,threshold in zip(tr.feature[mask],tr.threshold[mask]):collect.setdefault(int(feature),[]).append(float(threshold))
 add_events(events,'extra_trees_shared',m.builder,collect,source,scale,free)
 return events

def run(pilot=False):
 from sklearn.linear_model import Ridge
 t0=time.perf_counter();OUT.mkdir(parents=True,exist_ok=True);out=OUT/('stable_seed20261029' if STABLE and SECOND else ('stable_replay' if STABLE and REPLAY else ('stable_pilot' if STABLE and pilot else ('stable_main' if STABLE else ('banded_pilot' if BANDED and pilot else ('banded_main' if BANDED else ('pilot' if pilot else 'main')))))));out.mkdir(parents=True,exist_ok=True);d=load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);targets=d['target_names'].astype(str);splits=np.load(ARTIFACTS/'splits.npz');rows=[];endpoints=[];spectra=[];eventrows=[];pareto=[];diag=[]
 (out/'progress.json').write_text(json.dumps({'status':'running','pilot':pilot}),encoding='utf8')
 for fold in range(3):
  tr=splits[f'train_{fold}'];te=splits[f'test_{fold}'];train,med=q3._fit_imputer(X[tr]);test=np.where(np.isfinite(X[te]),X[te],med);sty=styles[tr];predictor=v5.CountingPredictor(joblib.load(ARTIFACTS/f'q1_outer{fold}.joblib'));internal=np.asarray(q3._role_indices(names,'internal_standard'),int);transfer=np.asarray([i for i in range(len(names)) if i not in set(internal)],int);xref=train[:,transfer];zr=q3._empirical_to_gaussian(xref,xref);_,par=q3._gaussian_ot_anchor(zr[sty==q3.SOURCE_STYLE],zr[sty==q3.TARGET_STYLE],zr,q3.OUTER_TRANSFER_KAPPA);scale=q3._training_scale(train);_,all_d=q3._derived_spec(names);sel=pd.read_csv(ARTIFACTS/'q3_migration_outer_derived_selection.csv');sf=sel[(sel.outer_fold==fold)&sel.selected_for_reconstruction];choice=dict(zip(sf.feature.astype(str),sf.selected_model.astype(str)));derived=q3._fit_selected_derived(train,names,sorted(set(all_d+internal.tolist())),choice);free=np.ones(len(names),bool);free[internal]=False;free[list(derived)]=False
  a,amean,amin=base._fit_discriminator(train,sty,SEED+31*(fold+1));sc=StandardScaler().fit(train[:,transfer]);pca=PCA(n_components=10,svd_solver='full').fit(sc.transform(train[:,transfer]));ref=pca.transform(sc.transform(train[:,transfer]));nn=NearestNeighbors(n_neighbors=2).fit(ref);nlim=float(np.quantile(nn.kneighbors(ref)[0][:,1],.95));lw=LedoitWolf().fit(ref);dif=ref-lw.location_;mlim=float(np.quantile(np.einsum('ij,jk,ik->i',dif,lw.precision_,dif),.975));target=sty==q3.TARGET_STYLE;dscale=max(float(np.std(q3._latent_target_distance(zr[target],par['mu_target'],par['cov_target']))),1e-6);ascale=max(float(np.std(a.decision_function(train))),1e-6);ids=np.asarray([i for i,t in enumerate(targets) if t.lower() in {x.lower() for x in q3.SENSORY_DEFECTS}],int);lo0=np.quantile(train,.005,axis=0);hi0=np.quantile(train,.995,axis=0);frozen=[]
  for pos in np.where(styles[te]==q3.SOURCE_STYLE)[0]:
   gi=int(te[pos]);beer=int(beers[gi]);
   if pilot and beer not in PILOT:continue
   start=time.perf_counter();calls=predictor.calls;predictrows=predictor.rows;source=test[pos].copy();orig=X[gi];seed=SEED+(fold+1)*10000+beer;rng=np.random.default_rng(seed);source_z=q3._empirical_to_gaussian(source[None,transfer],xref);source_dist=float(q3._latent_target_distance(source_z,par['mu_target'],par['cov_target'])[0]);src_a=float(a.decision_function(source[None,:])[0]);lo=np.minimum(lo0,source);hi=np.maximum(hi0,source);gradient=(a[2].coef_[0]@a[1].components_)/a[0].scale_;events=extract_events(predictor,source,scale,free,ids)
   # Reject implausible inverse mappings and record precise affine roundtrip.
   builders={'catboost':predictor.models[4].builder,'catboost_network':predictor.models[5].builder,'upper_guard_catboost':predictor.conformal[0].builder,'extra_trees_shared':predictor.models[2].builder}
   accepted=[]
   for event in events:
    owner=event['component'];builder=builders.get(owner,predictor.models[3].builder);trans=float(builder.transform(source[None,:])[0,event['builder_pos']]);expected=float((source[event['feature_index']]-event['scaler_mean'])/event['scaler_scale']);err=abs(trans-expected)
    if err>1e-8:raise RuntimeError(f'invalid preprocessor mapping {fold}/{beer}/{owner}/{err}')
    j=event['feature_index'];event['mapping_replay_error']=err;event['style_direction_strength']=float(gradient[j]*scale[j]*np.sign(event['delta_train_scale']));event['source_missing_feature']=bool(not np.isfinite(orig[j]));accepted.append(event)
   # Keep at most one event per feature/side to avoid repeated component
   # borders crowding out directions. Select by scaled proximity with a mild
   # fold-only model-A directional preference, never by model B.
   accepted.sort(key=lambda x:((abs(abs(x['delta_train_scale'])-.30) if BANDED else abs(x['delta_train_scale']))/(1+.2*max(x['style_direction_strength'],0)),x['feature_index'],x['component']));unique=[];seen=set()
   for ev in accepted:
    key=ev['feature_index'] if BANDED else (ev['feature_index'],np.sign(ev['delta_train_scale']))
    if key in seen:continue
    seen.add(key);unique.append(ev)
    if len(unique)==96:break
   if len(unique)<96:raise RuntimeError(f'only {len(unique)} legal direct feature events for source {beer}')
   for k,ev in enumerate(unique):eventrows.append({'fold':fold,'beer':beer,'event_id':k,'feature':names[ev['feature_index']],**ev})
   raw_probes=[];probe_meta=[]
   for k,ev in enumerate(unique):
    eps=max(1e-4,8*abs(float(np.spacing(np.float32(ev['threshold_scaled'])))));j=ev['feature_index']
    for side in [-1,1]:
     v=source.copy();v[j]=ev['scaler_mean']+(ev['threshold_scaled']+side*eps)*ev['scaler_scale'];raw_probes.append(v);probe_meta.append({'event_id':k,'side':side,'epsilon_scaled':eps})
   def evaluate(candidates,offset,phase,extra):
    startphase=time.perf_counter();candidate=np.clip(np.asarray(candidates,float),lo,hi);candidate[:,~free]=source[~free];metadata=[{'candidate_id':offset+i,'evaluation_order':offset+i,'phase':phase,'coefficients_json':'[]','source_seed':seed,**extra[i]} for i in range(len(candidate))];rr,ff,_=base._project(candidate,source,orig,np.array([beer]),train,med,names,derived,internal,predictor,targets,xref,par['mu_target'],par['cov_target'],scale,a,pca,source_dist,fold,'tree_threshold_v1',ids,metadata,'outer_oof');pcs=pca.transform(sc.transform(ff[:,transfer]));nd=nn.kneighbors(pcs,n_neighbors=1)[0][:,0];dd=pcs-lw.location_;maha=np.einsum('ij,jk,ik->i',dd,lw.precision_,dd);aa=a.decision_function(ff)
    for i,r in enumerate(rr):
     r['v3_strict_feasible']=r.pop('strict_feasible');r['trust_nn_distance']=float(nd[i]);r['trust_nn_limit']=nlim;r['trust_mahalanobis_sq']=float(maha[i]);r['trust_mahalanobis_sq_limit']=mlim;r['within_fold_bounds']=bool(np.all(ff[i]>=lo-TOL) and np.all(ff[i]<=hi+TOL));r['trust_pass']=bool(np.isfinite(ff[i]).all() and r['within_fold_bounds'] and nd[i]<=nlim+TOL and maha[i]<=mlim+TOL);r['style_a_source']=src_a;r['style_a_after']=float(aa[i]);r['style_a_gain']=float(aa[i]-src_a);r['search_feasible']=bool(r['v3_strict_feasible'] and r['trust_pass']);r['distance_scale_train']=dscale;r['style_a_scale_train']=ascale
     if phase=='threshold_probe':
      ev=unique[extra[i]['event_id']];j=ev['feature_index'];actual=(ff[i,j]-ev['scaler_mean'])/ev['scaler_scale'];prior=(source[j]-ev['scaler_mean'])/ev['scaler_scale'];r['mapped_threshold_crossed_after_repair']=bool((prior<=ev['threshold_scaled'] and actual>ev['threshold_scaled']) or (prior>ev['threshold_scaled'] and actual<=ev['threshold_scaled']));r['mapped_threshold_value_after']=float(actual)
    return rr,ff,time.perf_counter()-startphase
   r0,f0,t0p=evaluate(raw_probes,0,'threshold_probe',probe_meta);selected_sides=[]
   def proposal_rank(r):
    if not STABLE:return v5.rank(r)
    return (not r['search_feasible'],int(not r['trust_pass']),r['raw_mean_violation_count']+r['upper_guard_violation_count'],r['chemical_violation_count'],round(max(r['max_sensory_violation']-TOL,0.),8),-round(r['style_a_gain'],8),-round(r['target_distance_reduction'],8),r['candidate_id'])
   def probe_rank(j):
    r=r0[j]
    if not STABLE:return (r['raw_mean_violation_count']+r['upper_guard_violation_count'],r['max_sensory_violation'],-r['style_a_gain'],-r['target_distance_reduction'],j)
    return (r['raw_mean_violation_count']+r['upper_guard_violation_count'],round(max(r['max_sensory_violation']-TOL,0.),8),-round(r['style_a_gain'],8),-round(r['target_distance_reduction'],8),j)
   for k in range(96):
    choices=[2*k,2*k+1];pick=min(choices,key=probe_rank);selected_sides.append(pick)
   selected_sides.sort(key=probe_rank);selected_sides=selected_sides[:32];U=qmc.Sobol(d=32,scramble=True,seed=seed).random_base2(8);comb=[];combmeta=[]
   for k,u in enumerate(U):
    m=(8+(k%25)) if BANDED else (1+(k%8));chosen=np.argsort(-u,kind='stable')[:m];v=source.copy();used=[]
    for idx in chosen:
     probe=selected_sides[int(idx)];ev=unique[probe//2];j=ev['feature_index'];v[j]=raw_probes[probe][j];used.append(int(probe//2))
    comb.append(v);combmeta.append({'event_ids':used,'sobol_raw_json':json.dumps(u.tolist())})
   r1,f1,t1=evaluate(comb,192,'sobol_combination',combmeta);allrows=r0+r1;allfinal=[f0,f1];allraw=np.vstack([raw_probes,comb]);ranked=sorted(range(len(allrows)),key=lambda i:proposal_rank(allrows[i]))[:8];rep=[];repmeta=[]
   for k in range(152):
    origin=ranked[k%len(ranked)];v=allraw[origin].copy();changed=np.where(np.abs(v-source)>1e-12)[0];action=k%3
    if action==0 and len(changed):v[changed[(k//8)%len(changed)]]=source[changed[(k//8)%len(changed)]]
    elif action==1:v=source+(v-source)*[.5,.75,1.25][(k//8)%3]
    else:
     ev=unique[(k*17)%96];j=ev['feature_index'];eps=max(1e-4,8*abs(float(np.spacing(np.float32(ev['threshold_scaled'])))));v[j]=ev['scaler_mean']+(ev['threshold_scaled']+(eps if (k//8)%2 else -eps))*ev['scaler_scale']
    rep.append(v);repmeta.append({'seed_candidate':int(origin),'repair_action':int(action)})
   r2,f2,t2=evaluate(rep,448,'risk_ranked_repair',repmeta);allrows+=r2;allfinal.append(f2);final=np.vstack(allfinal);assert len(allrows)==600;front=v5.frontier(allrows)
   if front:
    for k in front:
     rr=allrows[k];rr['endpoint_score']=float(min(rr['target_distance_reduction']/dscale,rr['style_a_gain']/ascale));pareto.append({'fold':fold,'beer':beer,'candidate_id':rr['candidate_id'],'score':rr['endpoint_score']})
    mx=max(allrows[k]['endpoint_score'] for k in front);best=min([k for k in front if allrows[k]['endpoint_score']>=.95*mx],key=lambda k:(allrows[k]['movement_mean_abs_training_scale'],allrows[k]['candidate_id']))
   else:best=None
   dest=final[best] if best is not None else source.copy();n=len(endpoints);base._endpoint(endpoints,scope='outer_oof',fold=fold,beer=beer,method='tree_threshold_v1',source=source,selected=dest,selected_row=allrows[best] if best is not None else None,predictor=predictor,targets=targets,internal=internal,names=names,xtrain=train,transfer=transfer,scaler=sc,pca=pca,trip=ref[target],disc=a,disc_cv=(amean,amin),candidate_rows=allrows);e=endpoints[n];source_pc=pca.transform(sc.transform(source[None,transfer]));sn=float(nn.kneighbors(source_pc,n_neighbors=1)[0][0,0]);sd=source_pc[0]-lw.location_;sm=float(sd@lw.precision_@sd);e.update({'source_row_index':gi,'source_seed':seed,'source_missing_diacetyl':bool(not np.isfinite(orig[q3._find_feature(names,'X2.3.butanedione')])),'source_trust_pass':bool(sn<=nlim+TOL and sm<=mlim+TOL),'trust_pass':bool(allrows[best]['trust_pass']) if best is not None else bool(sn<=nlim+TOL and sm<=mlim+TOL),'style_a_gain':float(a.decision_function(dest[None,:])[0]-src_a),'n_candidates':600});frozen.append((e,source,dest));rows.extend(allrows);spectra.append(final);diag.append({'fold':fold,'beer':beer,'n_candidates':600,'predict_calls':predictor.calls-calls,'predict_rows':predictor.rows-predictrows,'stage_seconds':{'threshold_probe':t0p,'sobol_combination':t1,'risk_repair':t2},'elapsed_seconds':time.perf_counter()-start,'original_event_count':len(events),'direct_mapped_events':len(accepted),'chosen_distinct_feature_side':len(unique),'after_repair_threshold_crossings':sum(r.get('mapped_threshold_crossed_after_repair',False) for r in r0),'train_indices':tr.tolist(),'test_indices':te.tolist(),'seed':seed,'fold_model_sha256':sha(ARTIFACTS/f'q1_outer{fold}.joblib')})
  # Frozen choices before previously seen B is fitted and evaluated.
  if frozen:
   mask=np.isin(sty,[q3.SOURCE_STYLE,q3.TARGET_STYLE]);xx=train[mask];yy=(sty[mask]==q3.TARGET_STYLE).astype(int);ncomp=min(10,len(xx)-int(np.ceil(len(xx)/3))-1);b=make_pipeline(StandardScaler(),PCA(n_components=ncomp,svd_solver='full'),SVC(C=1,kernel='rbf'));cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED+31*(fold+1));scores=cross_val_score(b,xx,yy,cv=cv,scoring='balanced_accuracy',n_jobs=1);b.fit(xx,yy)
   for e,src,dst in frozen:
    val=b.decision_function(np.vstack([src,dst]));e.update({'style_b_source':float(val[0]),'style_b_after':float(val[1]),'style_b_gain':float(val[1]-val[0]),'style_b_support':bool(e['strict_nonzero'] and val[1]-val[0]>TOL),'style_b_cv_balanced_mean':float(scores.mean()),'style_b_usage':'only after endpoint freeze; previously seen B is exploratory audit'})
  (out/'progress.json').write_text(json.dumps({'status':'running','finished_fold':fold,'n_candidates':len(rows)}),encoding='utf8')
 c=pd.DataFrame(rows);e=pd.DataFrame(endpoints);c.to_csv(out/'candidates.csv',index=False);e.to_csv(out/'endpoints.csv',index=False);pd.DataFrame(eventrows).to_csv(out/'threshold_events.csv',index=False);pd.DataFrame(pareto).to_csv(out/'pareto.csv',index=False);np.savez_compressed(out/'candidate_spectra.npz',candidate_spectra=np.vstack(spectra),feature_names=names,candidate_row=np.arange(len(c),dtype=np.int32));info={'status':'complete','pilot':pilot,'seed':SEED,'elapsed_seconds':time.perf_counter()-t0,'n_candidates':len(c),'n_endpoints':len(e),'script_sha256':sha(Path(__file__)),'protocol_sha256':sha(OUT/('protocol_seed20261029.json' if SECOND else ('protocol_stable.json' if STABLE else ('protocol_banded.json' if BANDED else 'protocol.json')))),'splits_sha256':sha(ARTIFACTS/'splits.npz'),'diagnostics':diag};(out/'metadata.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8');(out/'progress.json').write_text(json.dumps({'status':'complete','n_candidates':len(c)}),encoding='utf8');print(json.dumps({'status':'complete','n_candidates':len(c),'n_endpoints':len(e),'elapsed_seconds':info['elapsed_seconds']}))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--diagnose',action='store_true');p.add_argument('--pilot',action='store_true');p.add_argument('--banded',action='store_true');p.add_argument('--stable',action='store_true');p.add_argument('--replay',action='store_true');p.add_argument('--seed',type=int,default=20261028);a=p.parse_args();SEED=a.seed;SECOND=(a.seed==20261029);BANDED=a.banded or a.stable;STABLE=a.stable;REPLAY=a.replay;OUT.mkdir(parents=True,exist_ok=True)
 if a.diagnose:diagnose()
 else:run(a.pilot)
