"""Inspect a local table and compare its schema and observed distribution to a reference."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


MISSING = {'', 'na', 'n/a', 'nan', 'null', 'none', '<na>'}
UNIT = re.compile(r'[\[(]([^\])]+)[\])]\s*$')


def read_table(path, encoding, sheet):
    suffix = path.suffix.lower()
    if suffix in {'.csv', '.tsv'}:
        frame = pd.read_csv(path, sep='\t' if suffix == '.tsv' else ',', dtype=str,
                            encoding=encoding, header=None, keep_default_na=False,
                            on_bad_lines='error')
    elif suffix == '.xlsx':
        frame = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0,
                              dtype=str, header=None, keep_default_na=False)
    else:
        raise ValueError(f'unsupported table type: {suffix}')
    if frame.empty:
        raise ValueError(f'no header found: {path.name}')
    names = [str(name).strip() for name in frame.iloc[0]]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if '' in names or duplicates:
        raise ValueError(f'blank or duplicate headers: {duplicates}')
    frame = frame.iloc[1:].set_axis(names, axis=1).reset_index(drop=True)
    frame = frame.apply(lambda col: col.astype(str).str.strip())
    return frame.mask(frame.apply(lambda col: col.str.lower().isin(MISSING)))


def declared_unit(spec, name):
    value = spec.get('columns', {}).get(name, {}).get('unit')
    match = UNIT.search(name)
    return (value, 'schema') if value else ((match[1], 'header_hint') if match else (None, 'unknown'))


def profile(path, frame, spec):
    issues = []
    cols = {}
    arrays = {}
    if len(frame) == 0:
        issues.append('no data rows')
    declared_columns = spec.get('columns', {})
    for name, rule in declared_columns.items():
        if rule.get('required', False) and name not in frame:
            issues.append(f'missing required column: {name}')
    for name, series in frame.items():
        clean = series.dropna()
        rule = declared_columns.get(name, {})
        unit, unit_source = declared_unit(spec, name)
        numeric = pd.to_numeric(clean, errors='coerce').to_numpy(float)
        valid = np.isfinite(numeric)
        numeric_share = float(valid.mean()) if len(clean) else None
        declared_kind = rule.get('type')
        if declared_kind not in {None, 'numeric', 'category', 'id'}:
            raise ValueError(f'invalid schema type for {name}: {declared_kind}')
        kind = declared_kind or ('empty' if not len(clean) else ('numeric' if valid.all() else ('mixed' if valid.any() else 'category')))
        cols[name] = {'type': kind, 'unit': unit, 'unit_evidence': unit_source,
                      'n_missing': int(series.isna().sum()), 'missing_fraction': float(series.isna().mean()) if len(frame) else None,
                      'distinct_observed': int(clean.nunique()), 'finite_numeric_fraction': numeric_share}
        if kind == 'numeric':
            values = numeric[valid]
            arrays[name] = values
            if not valid.all():
                issues.append(f'{name}: {int((~valid).sum())} nonnumeric or non-finite observed values')
            if len(values):
                q = np.quantile(values, [0, .05, .25, .5, .75, .95, 1])
                cols[name]['quantiles'] = dict(zip(['min', 'p05', 'p25', 'median', 'p75', 'p95', 'max'], map(float, q), strict=True))
                cols[name]['zero_count'] = int(np.count_nonzero(values == 0))
                cols[name]['negative_count'] = int(np.count_nonzero(values < 0))
                if 'min' in rule or 'max' in rule:
                    out = int(np.count_nonzero((values < rule.get('min', -np.inf)) | (values > rule.get('max', np.inf))))
                    if out:
                        issues.append(f'{name}: {out} values outside declared bounds')
        elif kind == 'category' and rule.get('allowed') is not None:
            bad = int((~clean.isin(rule['allowed'])).sum())
            if bad:
                issues.append(f'{name}: {bad} values outside declared levels')
    for name in spec.get('key', []):
        if name not in frame:
            issues.append(f'missing key column: {name}')
    keys = spec.get('key', [])
    key_status = None
    if keys and set(keys) <= set(frame.columns):
        key_frame = frame[keys]
        missing_keys = int(key_frame.isna().any(axis=1).sum())
        duplicate_keys = int(key_frame.dropna().duplicated(keep=False).sum())
        key_status = {'columns': keys, 'missing_rows': missing_keys, 'duplicate_rows': duplicate_keys}
        if missing_keys or duplicate_keys:
            issues.append(f'key has {missing_keys} incomplete rows and {duplicate_keys} duplicate rows')
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    summary = {'file': path.name, 'sha256': digest, 'rows': len(frame), 'columns': cols,
               'duplicate_complete_rows': int(frame.duplicated().sum()), 'key': key_status, 'issues': issues}
    return summary, arrays


def compare(current, reference, current_values, reference_values, current_frame, reference_frame):
    left, right = current['columns'], reference['columns']
    common = sorted(left.keys() & right.keys())
    out = {'added': sorted(left.keys() - right.keys()), 'removed': sorted(right.keys() - left.keys()),
           'relative_column_order_changed': [k for k in left if k in right] != [k for k in right if k in left], 'shared': {}}
    for col in common:
        new, old = left[col], right[col]
        row = {'type_change': [old['type'], new['type']] if old['type'] != new['type'] else None,
               'unit_status': 'unknown' if not old['unit'] or not new['unit'] else ('match' if old['unit'] == new['unit'] else 'mismatch'),
               'reference_unit': old['unit'], 'current_unit': new['unit']}
        if old['missing_fraction'] is not None and new['missing_fraction'] is not None:
            row['missing_fraction_delta'] = new['missing_fraction'] - old['missing_fraction']
        if col in current_values and col in reference_values and row['unit_status'] != 'mismatch':
            a, b = current_values[col], reference_values[col]
            if len(a) and len(b):
                row['observed_ks_distance'] = float(ks_2samp(a, b).statistic)
                row['median_delta'] = float(np.median(a) - np.median(b))
        if old['type'] == new['type'] == 'category':
            a = current_frame[col].value_counts(normalize=True)
            b = reference_frame[col].value_counts(normalize=True)
            if len(a) and len(b):
                row['category_total_variation'] = float((a.subtract(b, fill_value=0).abs().sum()) / 2)
                row['new_category_count'] = len(a.index.difference(b.index))
        out['shared'][col] = row
    return out


def load_schema(path):
    return json.loads(path.read_text('utf-8-sig')) if path else {}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('input', type=Path)
    cli.add_argument('--schema', type=Path)
    cli.add_argument('--reference', type=Path)
    cli.add_argument('--reference-schema', type=Path)
    cli.add_argument('--sheet')
    cli.add_argument('--reference-sheet')
    cli.add_argument('--encoding', default='utf-8-sig')
    cli.add_argument('--reference-encoding', default='utf-8-sig')
    cli.add_argument('--output', type=Path)
    cli.add_argument('--fail-on-issues', action='store_true')
    args = cli.parse_args()
    current_frame = read_table(args.input, args.encoding, args.sheet)
    current, current_values = profile(args.input, current_frame, load_schema(args.schema))
    result = {'current': current}
    if args.reference:
        reference_frame = read_table(args.reference, args.reference_encoding, args.reference_sheet)
        reference, reference_values = profile(args.reference, reference_frame, load_schema(args.reference_schema))
        result['reference'] = reference
        result['comparison'] = compare(current, reference, current_values, reference_values, current_frame, reference_frame)
    content = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    if args.output:
        protected = [args.input, args.reference, args.schema, args.reference_schema]
        if any(path is not None and path.resolve() == args.output.resolve() for path in protected):
            cli.error('--output must be distinct from every input')
        args.output.write_text(content, encoding='utf-8')
    else:
        print(content, end='')
    has_issues = bool(current['issues'] or result.get('reference', {}).get('issues'))
    if 'comparison' in result:
        has_issues |= any(item['unit_status'] == 'mismatch' for item in result['comparison']['shared'].values())
    return 2 if args.fail_on_issues and has_issues else 0


if __name__ == '__main__':
    raise SystemExit(main())
