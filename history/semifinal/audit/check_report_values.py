"""Check representative results across the local paper, tables and replay evidence."""

import json
from pathlib import Path
import re

from openpyxl import load_workbook
import pandas as pd


AUDIT = Path(__file__).resolve().parent
ROOT = AUDIT.parents[1]


def close(value, expected):
    assert abs(float(value) - float(expected)) < 1e-8, (value, expected)


def rows(sheet, header_row):
    records = sheet.iter_rows(min_row=header_row, values_only=True)
    header = next(records)
    return [dict(zip(header, row)) for row in records if row[0] is not None]


def main():
    manifest = json.loads((AUDIT / 'FROZEN_INITIAL_MANIFEST.json').read_text('utf-8'))
    paper = (AUDIT / 'initial_pdf_body.txt').read_text('utf-8')
    paper_lines = [re.sub(r'\s+', '', line) for line in paper.splitlines()]
    workbook_file = ROOT / manifest['local_upload_candidates'][1]['path']
    workbook = load_workbook(workbook_file, read_only=True, data_only=True)
    q1 = json.loads((ROOT / 'solution/artifacts/q1_run_summary.json').read_text('utf-8'))
    q2 = json.loads((AUDIT / 'Q2_V3_REPLAY_SUMMARY.json').read_text('utf-8'))
    q3 = pd.read_csv(ROOT / 'solution/optimization_cross_style_final/analysis/method_comparison.csv')
    ledger = {}
    try:
        models = {row['model']: row for row in rows(workbook['模型比较'], 4)}
        baseline = json.loads((ROOT / 'solution/artifacts/q1_strong_comparison.json').read_text('utf-8'))
        for row in baseline['models']:
            assert f"{row['macro_r2']:.4f}" in paper
        for name in ('Mean', 'CatBoost', 'Adaptive_ensemble'):
            expected = next(row for row in q1['summary'] if row['model'] == name)
            for key in ('r2_macro', 'mae_macro', 'rmse_macro', 'grade_accuracy', 'grade_within1'):
                close(models[name][key], expected[key])
            assert f"{expected['r2_macro']:.4f}" in paper
            ledger[name] = {key: models[name][key] for key in ('r2_macro', 'mae_macro', 'grade_accuracy', 'grade_within1')}
        for key in ('mean_mdi_pairwise_jaccard', 'mean_consensus_pairwise_jaccard'):
            assert f'{q2[key]:.4f}' in paper
        q2top = pd.read_csv(ROOT / 'solution/optimization_v3/q2/q2_top3_consensus.csv')
        q2_actual = rows(workbook['融合对照_200轮'], 1)
        assert len(q2top) == len(q2_actual) == 150
        for row, expected in zip(q2_actual, q2top.to_dict('records'), strict=True):
            assert (row['target'], row['feature'], row['consensus_rank']) == (expected['target'], expected['feature'], expected['consensus_rank'])
            close(row['consensus_top3_frequency'], expected['consensus_top3_frequency'])
        ledger['Q2'] = {'jaccard_mdi': q2['mean_mdi_pairwise_jaccard'], 'jaccard_consensus': q2['mean_consensus_pairwise_jaccard'], 'workbook_keys_and_frequencies_checked': len(q2_actual)}
        actual_q3 = {(r['source'], r['target'], r['seed'], r['method']): r for r in rows(workbook['方法比较_24项'], 1)}
        assert len(actual_q3) == len(q3) == 24
        method_order = ['A_sparse_copula', 'B_conditional_ot', 'C_legacy_sparse']
        for (source, target, seed), group in q3.groupby(['source', 'target', 'seed'], sort=False):
            joint = []
            for row in group.set_index('method').loc[method_order].reset_index().to_dict('records'):
                observed = actual_q3[(row['source'], row['target'], row['seed'], row['method'])]
                for field in ('n_sources', 'n_target_improving', 'n_B_supported', 'mean_gain_all_sources'):
                    close(observed[field], row[field])
                joint.append(f"{row['n_target_improving']}/{row['n_sources']}，{row['n_B_supported']}，{row['mean_gain_all_sources']:.4f}")
            prefix = f'{source}→{target}{seed}'
            assert prefix + ''.join(joint) in paper_lines, (prefix, joint)
        ledger['Q3'] = {'workbook_cells_and_paper_display_rows_checked': len(actual_q3)}
    finally:
        workbook.close()
    (AUDIT / 'VALUE_TRACE.json').write_text(json.dumps({'status': 'passed', 'ledger': ledger}, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
