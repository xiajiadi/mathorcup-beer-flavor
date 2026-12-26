"""Read-only original-data census and frozen historical controls."""
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).parent;SOL=HERE.parent;sys.path.insert(0,str(SOL));import data
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    out=HERE/'preflight';out.mkdir(parents=True,exist_ok=True);d=data.load_data();X=d['X_raw'];styles=d['styles'].astype(str);beers=d['beers'];names=d['feature_names'].astype(str);split=np.load(data.ARTIFACTS/'splits.npz');attach=data._attachment_dir();original=pd.read_csv(attach/'1.csv').set_index('beer').loc[beers];cal=pd.read_excel(attach/'8.xlsx',sheet_name='Calibrated chemical dataset').set_index('beer').loc[beers]
    assert len(set(beers))==250 and X.shape==(250,231) and np.allclose(original[list(names)].to_numpy(float),X,equal_nan=True) and np.array_equal(original.tasting_category_fine.astype(str),styles)
    fields=['DMS','X2.3.butanedione','X4VG','X.E..2.nonenal'];census=[];folds=[];measurement=[]
    for style in sorted(set(styles)):
        rows=np.flatnonzero(styles==style);a=X[rows];census.append(dict(style=style,n=len(rows),complete_chemical_spectra=int(np.isfinite(a).all(axis=1).sum()),complete_fraction=float(np.isfinite(a).all(axis=1).mean()),missing_cells=int((~np.isfinite(a)).sum()),cell_missing_rate=float((~np.isfinite(a)).mean())))
        for f in range(3):
            tr,te=split[f'train_{f}'],split[f'test_{f}'];folds.append(dict(style=style,fold=f,n_train=int((styles[tr]==style).sum()),n_test=int((styles[te]==style).sum()),complete_train=int(np.isfinite(X[tr[styles[tr]==style]]).all(axis=1).sum()),complete_test=int(np.isfinite(X[te[styles[te]==style]]).all(axis=1).sum())))
    for i,beer in enumerate(beers):
        for field in fields:
            j=list(names).index(field);v=X[i,j];c=float(cal.iloc[i][field]);transform='log10' if field in ('DMS','X4VG') else 'identity';unit='ug/L' if field=='DMS' else 'mg/L';expected=np.log10(c) if transform=='log10' and c>0 else c;floor=(field=='X4VG' and np.isfinite(v) and abs(v-np.log10(.009701583345085071))<=1e-8)
            verified=bool(np.isfinite(v) and np.isfinite(c) and (c>0 or transform=='identity') and np.isclose(v,expected,atol=5.01e-8,rtol=1e-8))
            measurement.append(dict(beer=int(beer),style=styles[i],field=field,source_model_value=float(v),calibrated_value=c,source_missing=bool(not np.isfinite(v)),source_transform=transform,metadata_unit=unit,paired_value_transform_verified=verified,source_4vg_floor_code=floor,source_4vg_calibrated_zero=bool(field=='X4VG' and c==0),evidence='missing: imputed-relative proxy only' if not np.isfinite(v) else ('floor-coded: concentration not directly observed' if floor else ('paired values agree' if verified else 'unverified mismatch')),no_measured_safety_claim=True))
    pd.DataFrame(census).to_csv(out/'style_census.csv',index=False);pd.DataFrame(folds).to_csv(out/'style_fold_coverage.csv',index=False);pd.DataFrame(measurement).to_csv(out/'measurement_evidence_all_beers.csv',index=False)
    pairs=[('Pils/Lager','Tripel','anchor'),('Kriek','Tripel','main'),('Pils/Lager','Kriek','main'),('Lambic','Tripel','sensitivity')];admission=[]
    cf=pd.DataFrame(census).set_index('style');ff=pd.DataFrame(folds)
    for src,tgt,role in pairs:
        minsrc=int(ff[ff.style==src].n_train.min());mintgt=int(ff[ff.style==tgt].n_train.min());passed=bool(cf.loc[src,'n']>=10 and cf.loc[tgt,'n']>=10 and minsrc>=5 and mintgt>=5)
        admission.append(dict(source=src,target=tgt,role=role,n_source=int(cf.loc[src,'n']),n_target=int(cf.loc[tgt,'n']),min_training_source=minsrc,min_training_target=mintgt,admitted=passed,reason='prespecified full>=10, eachfold training>=5; finite small target remains uncertain' if passed else 'failed prespecified sample gate',not_distribution_reliability_proof=True))
    pd.DataFrame(admission).to_csv(out/'pair_admission.csv',index=False)
    manifest=[];paths=[SOL/e['file'] for e in json.loads((SOL/'optimization_v3/verification/q1_frozen_manifest.json').read_text())]
    paths+=list(SOL.glob('q3*.py'))+[SOL/'artifacts/splits.npz',SOL/'artifacts/data_bundle.npz',SOL/'tables/feature_dictionary.csv',SOL/'artifacts/q3_migration_outer_derived_selection.csv']
    for parent in ['optimization_v3/q3','optimization_v4/q3','optimization_v5/q3','challengers_20261028/q3_tree_threshold']:
        p=SOL/parent
        for pattern in ['*summary*.json','*summary*.csv','*endpoints*.csv','*verification*.json','*protocol*.json']:paths+=list(p.rglob(pattern))
    for p in sorted(set(paths)):
        if p.is_file():manifest.append(dict(path=str(p.resolve()),sha256=digest(p),bytes=p.stat().st_size))
    target=out/'frozen_prior_controls.json'
    if target.exists():assert json.loads(target.read_text())==manifest
    else:target.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    summary={'status':'passed','raw_attachment_alignment':'all250×231 with missing entries and source styles exact','original_style_counts':cf.n.to_dict(),'admission':admission,'n_frozen_prior_files':len(manifest),'prior_manifest_sha256':digest(target),'source_file_sha256':digest(__file__),'no_original_files_written':True,'sample_gate_caveat':'Kriek target has only6--7 training beers per fold; shrinkage can run, but distribution/classifier reliability is not guaranteed'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8');print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
