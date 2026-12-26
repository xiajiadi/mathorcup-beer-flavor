"""Freeze the reviewed full-batch specification before its first execution."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    pre=json.loads((HERE/'preflight/summary.json').read_text());smoke=json.loads((HERE/'review/smoke_v2_verification.json').read_text());assert pre['status']=='passed' and smoke['status']=='passed' and all(r['admitted'] for r in pre['admission'])
    prior=json.loads((HERE/'preflight/frozen_prior_controls.json').read_text());assert all(sha(p['path'])==p['sha256'] for p in prior)
    v2=json.loads((HERE/'protocol_v2.json').read_text());code={name:sha(HERE/name) for name in ['engine.py','methods.py','run_experiments.py']};assert code==v2['code_sha256']
    protocol={'status':'frozen_before_full_batch','version':'cross_style_final_v1','authoritative_scope':'SPEC.md','native_methods_definition':v2,'code_sha256':code,
        'pairs':[{'source':r['source'],'target':r['target'],'role':r['role'],'n_source':r['n_source'],'n_target':r['n_target'],'min_training_source':r['min_training_source'],'min_training_target':r['min_training_target']} for r in pre['admission']],
        'seeds':[20261028,20261029],'source_style_instances_per_seed':43,'methods':['A_sparse_copula','B_conditional_ot','C_legacy_sparse'],'n_source_method_seed_jobs':258,'search_q1_budget_per_job':600,'n_source_anchor_rows_per_job':1,'n_new_proposals_per_job':599,'search_q1_total_rows':154800,
        'budget_rule':'All actual complete Q1 search rows including repeated spectra and source count; no cache, no free solver/probe Q1. Independent replay rows logged separately and never used in selection.',
        'covariate_policy':'All fitted imputation, copula, covariance, derived, scale and trust quantities from original training fold only. Heldout source chemistry permitted for design, no heldout sensory response.',
        'classification_policy':'No style classifier drives candidate selection in these three methods. Previously examined RBF-SVM family B is fit only after all endpoints frozen. Observed smoke B cannot tune full methods/endpoints; all are exploratory, not a blind test.',
        'nonzero_threshold':{'mean_absolute_training_scale':.01,'training_scale':'max(IQR,.1SD)'},'tolerance':1e-8,
        'endpoint_selection':'Four chemical nonincrease + ten mean/upper proxy nonincrease + fixed + residual-derived + same fixed train trust + movement>=.01 + distance gain>1e-8; minimal target distance, then movement, then candidate_id; else retain source and all-source gain0.',
        'metrics':'per source all distinct layers, four pairs/seed/method: mean all-source gain failure0, conditional success mean, B direction/support, counts/scale/OOD/missing, constraints and budgets; macro across primary3 pairs, source-count weighted, separate sensitivity4pair overview; seeds are repeats not new subjects.',
        'C_selection_rationale':'Audited simple historical three-direction V3 reference with complete implementation. No historical algorithm jointly dominates distance, coverage and independent style evidence, so C is not asserted universally best. Historical original11/600-proposal results remain separate from new600-row ledger.',
        'prespecified_descriptive_sensitivity':'Without reselecting endpoints, mark max per-field scaled movement>1/3/5/10 and total adjusted fields; report unit-verified vs unverified and source missing/floor-code. Do not retrospectively modify main feasibility thresholds.',
        'exclusions':'None of the four prespecified pairs failed engineering sample gate; Kriek target small6--7 training samples explicitly uncertain.',
        'smoke_review':'review/smoke_v2_verification.json','preflight_sha256':sha(HERE/'preflight/summary.json'),'prior_controls_manifest_sha256':sha(HERE/'preflight/frozen_prior_controls.json'),'scope_sha256':sha(HERE/'SPEC.md'),
        'restriction':'Numerical results and research conclusions only; paper/PDF/Word/formal plots/support packaging remain paused.'}
    path=HERE/'protocol_final.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:path.write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'status':'frozen','protocol_sha256':sha(path),'jobs':258,'actual_Q1_search_rows':154800},indent=2))
if __name__=='__main__':main()
