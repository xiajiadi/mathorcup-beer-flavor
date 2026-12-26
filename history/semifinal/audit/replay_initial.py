"""Read-only initial round audit. Outputs are confined to this audit folder."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import zipfile

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pypdf import PdfReader
from sklearn.metrics import r2_score


AUDIT = Path(__file__).resolve().parent
ROOT = AUDIT.parents[1]
SOLUTION = ROOT / 'solution'
DROP = ROOT / 'deliverables/MCB2603302_正式上传_20261029'


def fingerprint(path):
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    return {'path': path.relative_to(ROOT).as_posix(), 'bytes': path.stat().st_size, 'sha256': digest}


def write_json(name, payload):
    (AUDIT / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def package_audit():
    manifest = json.loads((DROP / '提交前校验清单.json').read_text('utf-8-sig'))
    paths = [DROP / entry['path'] for entry in manifest['files']]
    result = {'local_upload_candidates': [], 'platform_receipt_verified': False}
    for path, entry in zip(paths, manifest['files'], strict=True):
        observed = fingerprint(path)
        observed['matches_20261029_manifest'] = observed['sha256'] == entry['sha256'] and observed['bytes'] == entry['size']
        assert observed['matches_20261029_manifest'], path.name
        result['local_upload_candidates'].append(observed)
    pdf = PdfReader(paths[0])
    result['pdf_pages'] = len(pdf.pages)
    assert result['pdf_pages'] == manifest['merged_pages']
    body = '\n'.join(f'\n--- PDF page {i + 1} ---\n{p.extract_text()}' for i, p in enumerate(pdf.pages[:30]))
    (AUDIT / 'initial_pdf_body.txt').write_text(body, encoding='utf-8')
    frozen = SOLUTION / 'paper_visual_revision_v3/code_revision/source_programs'
    with zipfile.ZipFile(paths[2]) as archive:
        assert archive.testzip() is None
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        python_names = [name for name in names if name.endswith('.py')]
        result['zip_files'] = len(names)
        result['zip_python_files'] = len(python_names)
        result['zip_contains_model'] = any(name.lower().endswith(('.pkl', '.joblib')) for name in names)
        result['zip_contains_disclosure_pdf'] = any(name.lower().endswith('.pdf') for name in names)
        for name in python_names:
            ast.parse(archive.read(name), filename=name)
        result['frozen_program_ast'] = {}
        for entry in manifest['source_semantic_comparison_with_team_zip']:
            relative = entry['path']
            matches = [name for name in python_names if name == relative or name.endswith('/' + relative)]
            expected = ast.dump(ast.parse((frozen / relative).read_bytes()), include_attributes=False)
            same = [name for name in matches if ast.dump(ast.parse(archive.read(name)), include_attributes=False) == expected]
            result['frozen_program_ast'][relative] = same
            assert same, relative
    workbook = load_workbook(paths[1], read_only=True, data_only=True)
    try:
        assert workbook.sheetnames == manifest['result_sheets']
        selected = ['模型比较', '强GBR基线', '融合对照_200轮', '主对及宏平均', '种子一致性', '方法比较_24项']
        result['workbook_sheets'] = len(workbook.sheetnames)
        result['workbook_extract'] = {name: list(workbook[name].iter_rows(min_row=1, max_row=27, values_only=True)) for name in selected}
        result['workbook_error_cells'] = {
            ws.title: [cell.coordinate for row in ws.iter_rows() for cell in row if cell.data_type == 'e']
            for ws in workbook
        }
        result['workbook_error_cells'] = {k: v for k, v in result['workbook_error_cells'].items() if v}
    finally:
        workbook.close()
    return result


def asset_inventory():
    files = []
    for group in ('analysis', 'deliverables', 'incoming', 'references', 'solution', 'tmp'):
        for path in sorted((ROOT / group).rglob('*')):
            relative = path.relative_to(ROOT)
            if any(part in {'node_modules', '__pycache__', 'joblib_temp'} for part in relative.parts) or not path.is_file():
                continue
            files.append({'path': relative.as_posix(), 'bytes': path.stat().st_size})
    official = sorted(ROOT.glob('2026*/**/*'))
    files.extend({'path': p.relative_to(ROOT).as_posix(), 'bytes': p.stat().st_size} for p in official if p.is_file())
    files.extend({'path': p.name, 'bytes': p.stat().st_size} for p in sorted(ROOT.iterdir()) if p.is_file())
    pd.DataFrame(files).to_csv(AUDIT / 'ASSET_INVENTORY.csv', index=False, encoding='utf-8-sig')
    critical = [p for p in official if p.is_file() and ('赛道A' in str(p) or p.suffix.lower() == '.pdf')]
    critical += list((SOLUTION / 'artifacts').glob('*.joblib'))
    critical += [SOLUTION / 'artifacts' / name for name in ('data_bundle.npz', 'splits.npz', 'q1_outer_predictions.npz', 'q1_fullfit_predictions.npz', 'q1_run_summary.json', 'q1_strong_comparison.json')]
    critical += sorted((ROOT / 'references/zenodo_v4_2026-10-24').glob('*.csv'))
    critical += sorted((ROOT / 'incoming/2026-10-27').glob('*.zip'))
    critical += sorted((ROOT / 'deliverables').glob('**/AMCB2603302.pdf'))
    critical += sorted((ROOT / 'deliverables').glob('**/AMCB2603302计算结果.xlsx'))
    critical += sorted((ROOT / 'deliverables').glob('**/AMCB2603302附件.zip'))
    critical += [p for p in (SOLUTION / 'artifacts/q1_cache').glob('*_identity.json')]
    return {'indexed_files': len(files), 'inventory_exclusions': ['.venv', '.ruff_cache', 'semifinal', 'node_modules', '__pycache__', 'joblib_temp'], 'fingerprints': [fingerprint(path) for path in dict.fromkeys(critical)]}


def replay():
    sys.path.insert(0, str(SOLUTION))
    import verify_core
    import verify_q2

    start = time.perf_counter()
    to_csv = pd.DataFrame.to_csv

    def local_audit_csv(frame, path, *args, **kwargs):
        assert Path(path).name == 'attachment_barcode_precision_audit.csv'
        return to_csv(frame, AUDIT / Path(path).name, *args, **kwargs)

    with patch.object(pd.DataFrame, 'to_csv', local_audit_csv):
        core = verify_core.verify()
    d = verify_core.data.load_data()
    artifacts = SOLUTION / 'artifacts'
    q1 = joblib.load(artifacts / 'q1_predictor.joblib')
    q3_models = joblib.load(artifacts / 'q3_derived_models.joblib')
    with np.load(artifacts / 'splits.npz') as split:
        styles = d['styles'].astype(str)
        y = d['y_z']
        style_pred = np.zeros_like(y)
        fold_sizes = []
        for i in range(3):
            train, test = split[f'train_{i}'], split[f'test_{i}']
            fold_sizes.append([len(train), len(test)])
            means = {name: y[train][styles[train] == name].mean(axis=0) for name in np.unique(styles[train])}
            style_pred[test] = [means.get(name, y[train].mean(axis=0)) for name in styles[test]]
    sample = pd.read_csv(artifacts / 'q3_generated.csv').iloc[:3].copy()
    matrix = sample.reindex(columns=q1.feature_names).to_numpy(float)
    expected = q1.predict(matrix)
    with tempfile.TemporaryDirectory(prefix='initial-replay-', dir=AUDIT) as scratch:
        scratch = Path(scratch)
        copied = scratch / 'solution'
        (copied / 'artifacts').mkdir(parents=True)
        for name in ('q1.py', 'common.py', 'data.py', 'run_all.py'):
            shutil.copy2(SOLUTION / name, copied / name)
        shutil.copy2(artifacts / 'q1_predictor.joblib', copied / 'artifacts')
        input_csv, output_csv = scratch / 'test.csv', scratch / 'output.csv'
        sample.to_csv(input_csv, index=False)
        env = {key: value for key, value in os.environ.items() if key not in {'MATHORCUP_DATA_DIR', 'MATHORCUP_RAW_SENSORY', 'PYTHONPATH'}}
        cmd = [sys.executable, '-B', '-X', 'utf8', str(copied / 'run_all.py'), '--predict', str(input_csv), '--output', str(output_csv)]
        inference_started = time.perf_counter()
        subprocess.run(cmd, env=env, cwd=scratch, capture_output=True, check=True, timeout=120)
        actual = pd.read_csv(output_csv)
        inference_seconds = time.perf_counter() - inference_started
        assert len(actual) == 150 and actual['target'].to_list() == list(q1.target_names) * 3
        comparisons = {col: float(np.max(np.abs(actual[col].to_numpy() - expected[key].ravel()))) for col, key in (('predicted_z', 'z'), ('predicted_raw_mean', 'raw'), ('consensus_grade', 'grade'), ('lower95_raw', 'lower_raw'), ('upper95_raw', 'upper_raw'))}
        assert max(comparisons.values()) < 1e-10
        pd.DataFrame({'unknown': [0]}).to_csv(input_csv, index=False)
        rejected = subprocess.run(cmd, env=env, cwd=scratch, capture_output=True, timeout=120)
        assert rejected.returncode != 0 and b'no recognized chemical fields' in rejected.stderr
    with patch.object(verify_q2, 'VERIFY_DIR', AUDIT):
        q2_check = verify_q2.verify()
    return {'core': core, 'q2': q2_check, 'derived_models_type': type(q3_models).__name__, 'fold_sizes': fold_sizes, 'style_mean_oof_r2_macro': float(r2_score(y, style_pred)), 'cli_without_raw_data': {'outputs': len(actual), 'seconds_including_startup': inference_seconds, 'maximum_deviations': comparisons, 'rejects_unknown_schema': True}, 'elapsed_seconds': time.perf_counter() - start}


if __name__ == '__main__':
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('mode', choices=['freeze', 'replay'])
    if args.parse_args().mode == 'freeze':
        write_json('FROZEN_INITIAL_MANIFEST.json', package_audit() | asset_inventory())
    else:
        write_json('INDEPENDENT_REPLAY.json', replay())
