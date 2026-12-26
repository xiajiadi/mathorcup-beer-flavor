"""Reproduce the semifinal data audit without training or labeling beer samples."""

import hashlib
import json
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from pypdf import PdfReader


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EVIDENCE = HERE / 'evidence'
OFFICIAL = ROOT / '2026年MathorCup大数据挑战赛-赛道A复赛'
INITIAL = ROOT / '2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题' / '2026年MathorCup大数据挑战赛-赛道A初赛' / '附件'
PREP = ROOT / 'analysis/preparation'
CHEM_META = ['beer', 'beer_id', 'tasting_category_fine']
LOW = 'Low/No alcohol'
EPS = 1e-7


def digest(path, algorithm='sha256'):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def write_json(name, value):
    (EVIDENCE / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def csv_out(frame, path):
    frame.to_csv(path, index=False, encoding='utf-8-sig')


def read_sample_table(path):
    return pd.read_csv(path, dtype={'beer_id': str})


def agreement(left, right):
    return bool(left.astype(str).tolist() == right.astype(str).tolist())


def supported_strata(frame, key):
    counts = frame.groupby(key, dropna=False)['is_low'].agg(['size', 'sum']).reset_index()
    return [{'category': str(r[0]), 'count': int(r[1]), 'low': int(r[2]), 'other': int(r[1] - r[2])} for r in counts.itertuples(index=False, name=None)]


def align_sources(chem, sensory, reviews, prices):
    for frame in (chem, sensory, reviews, prices):
        assert frame['beer'].is_unique and frame['beer'].notna().all()
        assert set(frame['beer']) == set(chem['beer'])
    aligned = {name: frame.set_index('beer').loc[chem['beer']].copy().reset_index() for name, frame in [('4.csv', sensory), ('7.csv', reviews), ('8.xlsx Beer Prices', prices)]}
    out = {}
    for name, frame in aligned.items():
        exact = chem['beer_id'].eq(frame['beer_id'])
        rounded = 0
        for a, b in zip(chem.loc[~exact, 'beer_id'], frame.loc[~exact, 'beer_id'], strict=True):
            candidate = Decimal(b)
            rounded += abs(Decimal(a) - candidate) <= Decimal(5).scaleb(candidate.as_tuple().exponent - 1)
        out[name] = {'beer_keys': len(frame), 'barcode_exact': int(exact.sum()), 'barcode_rounded_compatible': int(rounded), 'fine_labels_equal': agreement(chem['tasting_category_fine'], frame['tasting_category_fine']) if 'tasting_category_fine' in frame else None}
    return out


def raw_panel_audit(path, sensory, chem):
    aliases = {'A_ester_fruity': 'A_esters_fruity', 'F_ester_fruity': 'F_esters_fruity'}
    raw = pd.read_csv(path, encoding='cp1252').rename(columns=aliases)
    features = list(sensory.columns[3:])
    source = json.loads((PREP / 'raw_sensory_v4_audit.json').read_text('utf-8'))
    stable = [row['target'] for row in source['target_details'] if row['reproduced_within_tolerance']]
    transformed = raw.groupby('taster')[features].transform(lambda values: (values - values.mean()) / values.std(ddof=1))
    aggregated = transformed.assign(beer_name=raw['beer_name']).groupby('beer_name')[features].mean()
    diff = np.max(np.abs(aggregated[stable].to_numpy()[:, None, :] - sensory[stable].to_numpy()[None, :, :]), axis=2)
    hit = diff <= EPS
    assert hit.sum(axis=1).tolist() == [1] * len(aggregated) and hit.sum(axis=0).tolist() == [1] * len(sensory)
    official_pos = hit.argmax(axis=1)
    m = pd.DataFrame({'beer_name': aggregated.index, 'beer': sensory.iloc[official_pos]['beer'].to_numpy()})
    categories = raw[['beer_name', 'beer_category']].drop_duplicates()
    assert categories['beer_name'].is_unique, 'Panel category changes for the same product'
    catalog = categories.merge(m, on='beer_name', validate='one_to_one').merge(chem[CHEM_META], on='beer', validate='one_to_one')
    catalog['is_low'] = catalog['tasting_category_fine'].eq(LOW)
    residual = np.abs(aggregated.to_numpy() - sensory.iloc[official_pos][features].to_numpy())
    replay = {'rows': len(raw), 'beers': int(raw['beer_name'].nunique()), 'tasters': int(raw['taster'].nunique()), 'panel_dates': int(raw['date'].nunique()), 'date_role': 'sensory session', 'panel_position_only': 'Beer', 'rating_min': int(raw[features].min().min()), 'rating_max': int(raw[features].max().max()), 'zero_ratings': int(raw[features].eq(0).sum().sum()), 'rows_by_product_min': int(raw.groupby('beer_name').size().min()), 'rows_by_product_max': int(raw.groupby('beer_name').size().max()), 'multi_session_products': int(raw.groupby('beer_name')['date'].nunique().gt(1).sum()), 'fingerprint_attributes': len(stable), 'fingerprint_max_abs_error': float(diff[hit].max()), 'unreconciled_z_attributes': [c for j, c in enumerate(features) if np.max(residual[:, j]) > EPS], 'max_residual_all': float(residual.max()), 'strata': supported_strata(catalog, 'beer_category'), 'sha256': digest(path)}
    return replay, raw.columns.tolist(), m


def audit_panel_versions(previous, current, sensory, chem):
    older = pd.read_csv(previous, encoding='cp1252')
    newer = pd.read_csv(current, encoding='cp1252')
    assert digest(current, 'md5') == 'eab925f3906b83ca852dd338f327ea89'
    assert older.drop(columns='beer_name').equals(newer.drop(columns='beer_name'))
    renumbered = pd.DataFrame({'v4_id': older['beer_name'], 'v5_id': newer['beer_name']}).drop_duplicates()
    assert renumbered['v4_id'].is_unique and renumbered['v5_id'].is_unique
    v4, _, map4 = raw_panel_audit(previous, sensory, chem)
    v5, raw_fields, map5 = raw_panel_audit(current, sensory, chem)
    old_map = pd.read_csv(ROOT / 'solution/tables/raw_beer_mapping.csv')
    assert agreement(map4['beer'], old_map['official_beer'])
    joined = renumbered.merge(map4.rename(columns={'beer_name': 'v4_id', 'beer': 'official_beer_via_v4'}), on='v4_id', validate='one_to_one')
    joined = joined.merge(map5.rename(columns={'beer_name': 'v5_id', 'beer': 'official_beer_via_v5'}), on='v5_id', validate='one_to_one')
    assert joined['official_beer_via_v4'].equals(joined['official_beer_via_v5'])
    csv_out(joined.sort_values('v5_id'), EVIDENCE / 'PANEL_ID_CROSSWALK.csv')
    v5.update(v4_sha256=v4['sha256'], v4_same_initial_crosswalk=True,
              rows_with_changed_ids=int(older['beer_name'].ne(newer['beer_name']).sum()),
              unchanged_non_id_columns=len(older.columns) - 1,
              mapped_products=len(joined),
              v5_id_direct_matches_official_beer=int(joined['v5_id'].eq(joined['official_beer_via_v5']).sum()))
    return v5, raw_fields


def followup_archive_audit(path):
    """Check the identity and group semantics of the separate follow-up dataset."""
    assert digest(path, 'md5') == '2db54785ea1ec77f8896fc41bc264b70'
    study = pd.read_csv(path, encoding='latin1')
    assert len(study) == 174 and study['sample'].is_unique and study['ABV'].notna().all()
    marked_low = study['low_non_alcohol'].eq('NABLAB')
    measured_low = study['ABV'].lt(.5)
    workbook = PREP / 'source_research/supplement.xlsx'
    return {
        'followup_doi': '10.5281/zenodo.23353985', 'followup_sha256': digest(path),
        'rows': len(study), 'columns': study.shape[1], 'styles': int(study['style'].nunique()),
        'published_groups': {str(k): int(v) for k, v in study['low_non_alcohol'].value_counts().items()},
        'rows_strictly_below_0_5_abv': int(measured_low.sum()),
        'group_and_strict_cut_disagree': study.loc[marked_low.ne(measured_low), ['sample', 'style', 'ABV', 'low_non_alcohol']].to_dict(orient='records'),
        'same_md5_initial_local_and_v5_source_workbook': digest(workbook, 'md5') == '52645e38d90aafda272532e19e2fea1c',
        'scope': 'Public archive schema and group counts. Local sample numbers have no documented product identity link.',
    }


def profile(values):
    result = {'row_count': len(values), 'missing_count': int(values.isna().sum()), 'distinct_observed': int(values.nunique(dropna=True))}
    if pd.api.types.is_numeric_dtype(values):
        finite = values[np.isfinite(values)]
        result['nonfinite_count'] = int(values.notna().sum() - len(finite))
        result['zero_count'] = int(finite.eq(0).sum())
        result['negative_count'] = int(finite.lt(0).sum())
        if len(finite):
            q1, mid, q3 = map(float, finite.quantile([.25, .5, .75]))
            spread = q3 - q1
            result.update(minimum=float(finite.min()), median=mid, maximum=float(finite.max()), iqr_3_tail_count=int(((finite < q1 - 3 * spread) | (finite > q3 + 3 * spread)).sum()) if spread else None)
    return result


def transform_checks(chem, calibrated, thresholds):
    paired = calibrated.set_index('beer').reindex(chem['beer'])
    assert agreement(chem['beer_id'], paired['beer_id'])
    checks = []
    for field in chem.columns[3:]:
        if field not in paired:
            continue
        x, raw = chem[field].to_numpy(float), paired[field].to_numpy(float)
        both = np.isfinite(x) & np.isfinite(raw)
        pos = both & (raw > 0)
        zero = both & (raw == 0)
        cases = [('identity', both, x, raw), ('log10_positive', pos, x[pos], np.log10(raw[pos])), ('ln_positive', pos, x[pos], np.log(raw[pos]))]
        counts = {}
        for name, mask, a, b in cases:
            delta = np.abs(a[mask] - b[mask]) if name == 'identity' else np.abs(a - b)
            counts[name] = {'matched': int(np.count_nonzero(delta <= EPS)), 'eligible': int(mask.sum()), 'max_error': float(delta.max()) if len(delta) else None}
        direct = counts['identity']
        best = 'identity' if direct['eligible'] and direct['matched'] == direct['eligible'] else next((name for name in ['log10_positive', 'ln_positive'] if counts[name]['eligible'] and counts[name]['matched'] == counts[name]['eligible']), 'inconsistent_or_unverified')
        options = [name for name, stats in counts.items() if stats['eligible'] and stats['matched'] == stats['eligible']]
        if len(options) > 1:
            top_support = max(counts[name]['eligible'] for name in options)
            if sum(counts[name]['eligible'] == top_support for name in options) > 1:
                best = 'ambiguous_candidate_transforms'
        floors = np.unique(x[zero])
        checks.append({'field': field, 'both_observed': int(both.sum()), 'chem_missing': int(np.isnan(x).sum()), 'calibrated_missing': int(np.isnan(raw).sum()), 'compared_scale': best, 'fit_identity_n': direct['matched'], 'fit_log10_n': counts['log10_positive']['matched'], 'fit_ln_n': counts['ln_positive']['matched'], 'comparison_pos_n': int(pos.sum()), 'zero_n_calibrated_with_chem': int(zero.sum()), 'chem_values_where_calibrated_zero': '|'.join(map(str, floors[:8])), 'half_min_positive_floor_agreement': bool(len(floors) == 1 and pos.any() and np.isclose(10.0 ** floors[0], raw[pos].min() / 2, rtol=1e-6)) if len(floors) else None, 'identity_outlier_beers': '|'.join(chem.loc[both & (np.abs(x - raw) > EPS), 'beer'].astype(str)) if field in {'X2.3.butanedione','X.E..2.nonenal'} else ''})
    check_frame = pd.DataFrame(checks)
    csv_out(check_frame, EVIDENCE / 'TRANSFORM_RECHECK.csv')
    return check_frame, thresholds.set_index('field_name_R')


def correlation_replay(folder, chem, sensory):
    name_maps = {domain: pd.read_csv(PREP / 'tables' / f'a_{domain}_name_map.csv').set_index('display_name')['field_name'].to_dict() for domain in ['chemical', 'sensory']}
    result = {}
    for n in [2, 5, 6]:
        table = pd.read_csv(folder / f'{n}.csv', index_col=0)
        table.index = table.index.str.replace('\r\n', '\n', regex=False)
        table.columns = table.columns.str.replace('\r\n', '\n', regex=False)
        def fields(labels, domain):
            mapping = {k.replace('\r\n', '\n'): v for k, v in name_maps[domain].items()}
            return [mapping[x] for x in labels]
        sx = 'sensory' if n == 5 else 'chemical'
        sy = 'chemical' if n == 2 else 'sensory'
        left = (chem if sx == 'chemical' else sensory)[fields(table.index, sx)].reset_index(drop=True)
        right = (chem if sy == 'chemical' else sensory)[fields(table.columns, sy)].reset_index(drop=True)
        joint = pd.concat([left, right], axis=1)
        def delta(method):
            corr = joint.corr(method=method).to_numpy()[:left.shape[1], left.shape[1]:]
            err = np.abs(corr - table.to_numpy())
            return {'max_abs': float(np.nanmax(err)), 'matched_under_1e_7': int(np.count_nonzero(err <= EPS)), 'compared_cells': int(np.isfinite(err).sum())}
        result[str(n)] = {'rows': len(table), 'columns': table.shape[1], 'pearson': delta('pearson'), 'spearman': delta('spearman')}
    return result


def card_audit(path, known_targets):
    formula = load_workbook(path, read_only=True, data_only=False)
    values = load_workbook(path, read_only=True, data_only=True)
    mapping = json.loads((ROOT / 'solution/tables/template_map.json').read_text('utf-8'))
    try:
        grid = list(formula['summary'].iter_rows(values_only=True))
        cached_rows = list(values['summary'].iter_rows(values_only=True))[1:]
        fields = mapping['fields']
        summary = [v for v in grid[0][1:] if v is not None]
        assert len(summary) == len(fields) == 51
        for record in fields:
            assert formula['summary'][record['template_summary_column'] + '2'].value == record['template_summary_formula_example']
            assert formula['beer_1'][record['card_output_cell']].value == record['card_output_formula']
        measured = {r['official_attachment4_target'] for r in fields if r['official_attachment4_target'] is not None}
        assert measured == set(known_targets)
        return {'sheets': formula.sheetnames, 'card_count': len(formula.sheetnames) - 1, 'summary_fields': len(summary), 'summary_cells_with_formulas': sum(isinstance(v, str) and v.startswith('=') for row in grid[1:] for v in row[1:]), 'formula_cache_nonzero': sum(isinstance(v, (int, float)) and v != 0 for row in cached_rows for v in row[1:]), 'mapped_panel_targets': len(measured), 'summary_link_corrections': [r['template_field'] for r in fields if r.get('mapping_correction')], 'unlinked': mapping['unlinked_unmeasured_card_outputs'], 'mapping_keys': list(fields[0]), 'mapping': fields}
    finally:
        formula.close()
        values.close()


def dictionary(folder, samples, checked_transforms, template, raw_fields, threshold_lookup):
    metadata = pd.read_csv(ROOT / 'solution/tables/feature_dictionary.csv', dtype=str).set_index('field_name').fillna('')
    sensorymeta = pd.read_csv(PREP / 'tables/a_target_dictionary.csv').set_index('R_name').fillna('')
    measured_scales = checked_transforms.set_index('field')['compared_scale'].to_dict()
    rows = []
    for source, frame in samples.items():
        for i, (name, values) in enumerate(frame.items(), start=1):
            role, scale, unit, meaning, provenance = '', '', '', '', f'{source} header #{i}'
            if name in CHEM_META:
                role = 'key' if name in CHEM_META[:2] else 'fine_style_target'
                scale = 'identifier/category'
                meaning = 'beer 测量对象；beer_id 跨表可有舍入；风格不可作风格任务输入'
            elif source == '1.csv':
                m = metadata.loc[name]
                role, unit, meaning = m['role'], m['unit'], m['display_name']
                scale = measured_scales.get(name, 'unverified_in_calibrated_sheet')
                provenance += '; 8.xlsx calibrated & thresholds; solution/tables/feature_dictionary.csv'
            elif source == '4.csv':
                role, scale, unit = 'panel_target', 'panel_standardized', 'dimensionless'
                if name in sensorymeta.index:
                    meaning = str(sensorymeta.loc[name, 'CleanName_PaperLong'])
                provenance += '; 8.xlsx Sensory names'
            elif source == '7.csv':
                role, scale, unit = 'consumer_review_descriptor', 'derived_centered_or_standardized', 'unknown_numeric'
                meaning = '论坛评论派生，勿作为训练品评员原分或出厂预测输入'
            else:
                is_axis = i == 1
                role, scale, unit = ('correlation_axis' if is_axis else 'whole_cohort_rank_correlation'), ('axis label' if is_axis else 'spearman_rho'), ('text' if is_axis else 'dimensionless')
                meaning = '全样本相关，建模折内重估；6.csv 涉及感官目标'
            row = dict(source=source, field=name, ordinal=i, role=role, scale=scale, unit=unit, meaning=meaning, provenance=provenance, **profile(values))
            if source == '1.csv' and name in threshold_lookup.index:
                refs = threshold_lookup.loc[name, ['threshold_median', 'threshold_mean']]
                row.update(reference_threshold_median=refs['threshold_median'], reference_threshold_mean=refs['threshold_mean'])
                if refs.notna().any():
                    row['reference_threshold_note'] = '附件 8 文献感知参考。单位为校准尺度。不是 LOD 或官方质量标签'
            rows.append(row)
    for record in template['mapping']:
        name = record['template_field']
        rows.append(dict(source='3.xlsx/summary',field=name, ordinal=record['template_summary_column'],role='template',scale='0–6 ordinal configured' if record['official_attachment4_target'] else 'free text',unit='grade' if record['official_attachment4_target'] else '',meaning=record['field_status'],provenance=f"summary!{record['template_summary_column']} / {record['card_output_cell']}", mapped_field=record['official_attachment4_target']))
    for record in template['unlinked']:
        rows.append(dict(source='3.xlsx/card',field=record['label'],ordinal=record['output_cell'],role='unlinked_card_slot',scale='0–6 ordinal configured',unit='grade',meaning='原卡存在，汇总未提供对应目标',provenance=f"beer_i!{record['output_cell']}"))
    book = pd.ExcelFile(folder / '8.xlsx')
    try:
        for sheet in book.sheet_names:
            frame = pd.read_excel(book, sheet_name=sheet)
            for i, (name, values) in enumerate(frame.items(), start=1):
                role, scale, unit = 'reference_metadata', 'as_published', 'see_source'
                if sheet == 'Beer Prices' and name == 'tasting_category':
                    role = 'official_coarse_named_catalog_label'
                if sheet == 'Beer Prices' and name == 'ABV':
                    role, unit = 'catalog_ABV', '%v/v as catalogued'
                if sheet == 'Calibrated chemical dataset' and name in metadata.index:
                    role, unit = 'calibrated_measurement', metadata.loc[name,'unit']
                if sheet.startswith('GBM'):
                    role = 'same_source_model_diagnostic'
                rows.append(dict(source=f'8.xlsx/{sheet}',field=str(name),ordinal=i,role=role,scale=scale,unit=unit,meaning='参考表，依角色核对可用时间和单位',provenance=f'8.xlsx/{sheet} column {i}',**profile(values)))
    finally:
        book.close()
    for i, name in enumerate(raw_fields, start=1):
        panel_metadata = {'date', 'beer_name', 'beer_category', 'taster', 'Beer', 'comments'}
        rows.append(dict(source='Zenodo 23765927/raw panel',field=name,ordinal=i,role='panel_metadata' if name in panel_metadata else 'raw_panel_rating',scale='as_published' if name in panel_metadata else '0–6 observed ordinal',unit='' if name in panel_metadata else 'grade',meaning='外部同源补充，单行是一次品评',provenance='https://zenodo.org/records/23765927'))
    return pd.DataFrame(rows)


def main():
    EVIDENCE.mkdir(exist_ok=True)
    a = OFFICIAL / '附件'
    paths = sorted(a.iterdir())
    frozen = {r['file']: r['sha256'] for r in json.loads((PREP / 'a_audit.json').read_text(encoding='utf-8'))['inputs']}
    hashes = [{'name': p.name, 'bytes': p.stat().st_size, 'semifinal_sha256': digest(p), 'initial_sha256': digest(INITIAL / p.name), 'prior_audit_sha256': frozen[p.name]} for p in paths]
    assert len(hashes) == 9 and all(r['semifinal_sha256'] == r['initial_sha256'] == r['prior_audit_sha256'] for r in hashes)
    csv_out(pd.DataFrame(hashes), EVIDENCE / 'ATTACHMENT_SHA256.csv')
    paper = next(OFFICIAL.glob('*.pdf'))
    reader = PdfReader(paper)
    (EVIDENCE / 'OFFICIAL_PROMPT_EXTRACT.txt').write_text('\n'.join(f'--- p.{i} ---\n{p.extract_text()}' for i, p in enumerate(reader.pages, 1)), encoding='utf-8')
    datasets = {f'{n}.csv': read_sample_table(a / f'{n}.csv') for n in [1, 2, 4, 5, 6, 7]}
    chem, sensory, reviews = (datasets[f'{i}.csv'] for i in [1, 4, 7])
    prices = pd.read_excel(a / '8.xlsx', sheet_name='Beer Prices', dtype={'beer_id': str})
    joins = align_sources(chem, sensory, reviews, prices)
    c = chem[CHEM_META + ['ethanol..v.v.']].merge(prices[['beer', 'tasting_category','ABV']], on='beer', validate='one_to_one')
    c['is_low'] = c['tasting_category_fine'].eq(LOW)
    low = c[c['is_low']]
    pricing = {'bidirectional_single_mapping': bool(c.groupby('tasting_category')['tasting_category_fine'].nunique().eq(1).all() and c.groupby('tasting_category_fine')['tasting_category'].nunique().eq(1).all()), 'strata': supported_strata(c, 'tasting_category'), 'low_catalog_label_ABV': sorted(map(float, low['ABV'])), 'low_measured_ethanol_inverse': sorted(map(float, 10.0 ** low['ethanol..v.v.'])), 'counts_below_0p5': {'catalog_low_beers': int(low['ABV'].lt(.5).sum()), 'instrument_low_beers_if_log10': int((10.0 ** low['ethanol..v.v.']).lt(.5).sum())}}
    rawpath = ROOT / 'references/zenodo_v4_2026-10-24/Raw sensory data anonymized.csv'
    raw_stamp = json.loads(rawpath.with_name('source_manifest.json').read_text('utf-8'))
    assert raw_stamp['sha256'] == digest(rawpath)
    panel, raw_fields = audit_panel_versions(rawpath, EVIDENCE / 'zenodo_v5_raw_sensory.csv', sensory, chem)
    calibrated = pd.read_excel(a / '8.xlsx', sheet_name='Calibrated chemical dataset', dtype={'beer_id': str})
    thresholds = pd.read_excel(a / '8.xlsx', sheet_name='Sensory thresholds')
    checked, lookup = transform_checks(chem, calibrated, thresholds)
    card = card_audit(a / '3.xlsx', sensory.columns[3:])
    csv_out(pd.DataFrame(card['mapping']), EVIDENCE / 'CARD_FIELD_MAP.csv')
    corr = correlation_replay(a, chem, sensory)
    table = dictionary(a, datasets, checked, card, raw_fields, lookup)
    card.pop('mapping')
    csv_out(table, HERE / 'DATA_DICTIONARY.csv')
    trans = checked.set_index('field')
    key_scales = ['ethanol..v.v.', 'acetaldehyde', 'DMS', 'X4VG', 'X2.3.butanedione', 'X.E..2.nonenal', 'CO2.PSI.', 'pH', 'color.EBC.', 'bitterness']
    scales = json.loads(trans.loc[key_scales].to_json(orient='index', force_ascii=False))
    for field in key_scales:
        for key in ['unit','threshold_median','threshold_mean']:
            value = lookup.loc[field,key]
            scales[field][key] = None if pd.isna(value) else value
    missing_data = chem.iloc[:,3:].isna()
    stats = {'attachment_comparison_count': len(hashes), 'paper': {'name': paper.name, 'pages': len(reader.pages), 'sha256': digest(paper)}, 'shape': {k: {'rows': len(x), 'columns': x.shape[1], 'missing': int(x.isna().sum().sum()), 'duplicate_rows': int(x.duplicated().sum())} for k,x in datasets.items()}, 'joins': joins, 'fine_style_counts': {str(k): int(v) for k,v in chem['tasting_category_fine'].value_counts().items()}, 'chemical_missing_total': int(missing_data.sum().sum()), 'chemical_rows_with_missing': int(missing_data.any(axis=1).sum()), 'chem_low_missing_by_row': sorted(map(int, missing_data.loc[chem['tasting_category_fine'].eq(LOW)].sum(axis=1))), 'chemical_columns_with_missing': int(missing_data.any(axis=0).sum()), 'chemical_most_missing_fields': {str(k):int(v) for k,v in missing_data.sum().nlargest(8).items()}, 'columns_constant_1': chem.columns[chem.nunique().eq(1)].tolist(), 'all_missing_7': reviews.columns[reviews.isna().all()].tolist(), 'prices': pricing, 'raw_panel': panel, 'correlation': corr, 'template': card, 'calibrated_fields_checked': len(checked), 'scale_categories': {k:int(v) for k,v in checked['compared_scale'].value_counts().items()}, 'key_scales': scales, 'dictionary_rows': len(table)}
    assert not any(s['low'] and s['other'] for s in pricing['strata'] + panel['strata'])
    write_json('DATA_AUDIT_RESULTS.json', stats)
    write_json('FOLLOWUP_ARCHIVE_CHECK.json', followup_archive_audit(EVIDENCE / 'followup_research_data.csv'))
    print(json.dumps({'attachments': len(hashes), 'dictionary_rows': len(table), 'coarse_overlap': 0, 'raw_panel': panel['rows'], 'correlations': corr}, ensure_ascii=False))


if __name__ == '__main__':
    main()
