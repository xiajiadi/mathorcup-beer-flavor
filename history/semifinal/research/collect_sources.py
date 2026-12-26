"""Fetch public bibliographic metadata, citation links and authors' open PDFs."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import re
from difflib import SequenceMatcher
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen


HERE = Path(__file__).resolve().parent
REF = HERE.parent / 'references' / 'literature'
DB = HERE / 'LITERATURE_DATABASE.csv'


def request(url):
    headers = {'User-Agent': 'MathorCup-preparation-public-bibliography/1.0'}
    req = Request(url, headers=headers)
    with urlopen(req, timeout=20) as response:
        return response.read(25_000_001), response.geturl()


def get_json(url):
    return json.loads(request(url)[0])


def call(job):
    key, url = job
    try:
        return key, {'url': url, 'data': get_json(url)}
    except (OSError, ValueError) as err:
        return key, {'url': url, 'error': str(err)}


def open_pdf(row):
    if not row['public_pdf']:
        return None
    name = row['id'] + '.pdf'
    path = REF / name
    try:
        if path.is_file():
            content, resolved = path.read_bytes(), row['public_pdf']
        else:
            content, resolved = request(row['public_pdf'])
        if len(content) > 25_000_000 or not content.startswith(b'%PDF-') or b'%%EOF' not in content[-8192:]:
            raise ValueError('response was not a complete PDF')
        if not path.is_file():
            path.write_bytes(content)
        return {'file': name, 'url': resolved, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    except (OSError, ValueError) as err:
        return {'url': row['public_pdf'], 'error': str(err)}


def title(value):
    return re.sub(r'<[^>]+>', '', value).strip()


def comparable_title(value):
    return re.sub(r'[^a-z0-9]+', '', value.casefold())


def cached_entries(filename):
    path = REF / filename
    return json.loads(path.read_text('utf-8')) if path.exists() else {}


def main():
    REF.mkdir(parents=True, exist_ok=True)
    with (HERE / 'source_selection.tsv').open(encoding='utf-8', newline='') as stream:
        rows = list(csv.DictReader(stream, delimiter='\t'))
    queries = {
        'beer chemistry': 'beer volatile compounds sensory aroma chemometrics',
        'mixture perception': 'odor mixture interactions threshold wine beer sensory ethanol phenolics',
        'preference': 'consumer preference sensory descriptive panel beer coffee wine',
        'small sample': 'sparse partial least squares chemometrics multiresponse small sample',
        'stability': 'feature selection stability correlated variables permutation importance',
        'inverse design': 'offline model based optimization conservative inverse design',
        'uncertainty': 'conformal prediction covariate shift risk control regression',
        'materials transfer': 'materials inverse design closed loop Bayesian optimization experiments',
    }
    jobs = [
        ('forward_Schreurs_2024', 'https://www.ebi.ac.uk/europepmc/webservices/rest/MED/38531860/citations?format=json&pageSize=100'),
        ('backward_Schreurs_2024', 'https://www.ebi.ac.uk/europepmc/webservices/rest/MED/38531860/references?format=json&pageSize=100'),
    ]
    jobs.extend(('query:' + name, 'https://api.crossref.org/works?' + urlencode({'query.bibliographic': query, 'rows': 14, 'select': 'DOI,title,author,issued,container-title,URL,type'})) for name, query in queries.items())
    jobs.extend((row['id'], 'https://api.crossref.org/works/' + quote(row['doi'], safe='/')) for row in rows if row['doi'])
    cached = cached_entries('search_evidence.json') | cached_entries('metadata_evidence.json')
    responses = {k: cached[k] for k, url in jobs if k in cached and cached[k]['url'] == url and 'data' in cached[k]}
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses.update(pool.map(call, (job for job in jobs if job[0] not in responses)))
        downloads = list(pool.map(open_pdf, rows))
    results = {row['id']: result for row, result in zip(rows, downloads, strict=True) if result}
    for row in rows:
        meta = responses.get(row['id'], {}).get('data', {}).get('message', {})
        if meta and SequenceMatcher(None, comparable_title(row['title']), comparable_title(title(meta['title'][0]))).ratio() < .8:
            raise ValueError(f"{row['id']}: DOI title mismatch: {meta['title'][0]}")
        row['metadata_source'] = responses.get(row['id'], {}).get('url', row['primary_url'])
        row['metadata_status'] = 'Crossref exact DOI' if meta else 'primary source fallback'
        row['title'] = title(meta.get('title', [row['title']])[0])
        row['authors'] = '; '.join(' '.join(p.get(field, '') for field in ('given', 'family')).strip() or p.get('name', '') for p in meta.get('author', [])) or row['authors']
        row['year'] = meta.get('published', meta.get('issued', {})).get('date-parts', [[row['year']]])[0][0]
        row['venue'] = meta.get('container-title', [row['venue']])[0] or row['venue']
        entry = results.get(row['id'], {})
        row['local_fulltext'] = ('../references/literature/' + entry['file']) if 'file' in entry else ''
        row['download_status'] = 'saved' if 'file' in entry else entry.get('error', 'no download URL selected')
        if not row['primary_url'] and row['doi']:
            row['primary_url'] = 'https://doi.org/' + row['doi']
    with DB.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    query_results = {k: v for k, v in responses.items() if k.startswith('query:') or k.endswith('Schreurs_2024')}
    screened = {item.get('DOI', '').lower() for key, result in query_results.items() if key.startswith('query:') for item in result.get('data', {}).get('message', {}).get('items', [])} - {''}
    for filename, data in [('search_evidence.json', query_results), ('metadata_evidence.json', {k: v for k, v in responses.items() if k not in query_results}), ('download_manifest.json', results)]:
        (REF / filename).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'curated_rows': len(rows), 'discovery_unique_crossref_dois': len(screened), 'doi_metadata': sum(row['metadata_status'] == 'Crossref exact DOI' for row in rows), 'downloaded_pdf': sum('file' in entry for entry in results.values()), 'query_errors': {k: v['error'] for k, v in query_results.items() if 'error' in v}}, ensure_ascii=False))


if __name__ == '__main__':
    main()
