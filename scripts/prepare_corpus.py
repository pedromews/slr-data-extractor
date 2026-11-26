"""Freeze ten article inputs once; no model or network calls."""
import argparse
from dataclasses import asdict
import hashlib
import json
from importlib.metadata import version, PackageNotFoundError
import platform
from pathlib import Path
import re
import shutil

from slr_data_extraction.chunking import PageText, build_chunks
from slr_data_extraction.parsing.pdf_parser import parse_pdf
from slr_data_extraction.definitions.schema_definition import load_schema
from slr_data_extraction.execution.audit import write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(source, target, schema_path):
    source, target, schema_path = map(Path, (source, target, schema_path))
    schema = load_schema(schema_path)
    inputs = {}
    for number in range(1, 11):
        candidates = [p for p in source.iterdir() if p.is_file()
                      and re.match(rf'^[AP]{number}[-.]', p.name)
                      and p.suffix.lower() in {'.json', '.pdf'}]
        jsons = [p for p in candidates if p.suffix.lower() == '.json']
        choices = jsons or candidates
        if len(choices) != 1:
            raise ValueError(f'A{number}: expected one source, found {choices}')
        inputs[f'A{number}'] = choices[0]
    target.mkdir(parents=True, exist_ok=False)
    (target / 'sources').mkdir()
    shutil.copyfile(schema_path, target / 'schema.json')
    packages = {}
    for name in ['pypdf', 'fonttools']:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    manifest = {'preparation_environment': {'python': platform.python_version(), 'packages': packages},
                'status': 'preparing', 'schema_sha256': digest(target / 'schema.json'),
                'schema_version': schema.schema_version, 'max_chars': 2500,
                'overlap_chars': 250, 'articles': []}
    try:
        for sid, original in inputs.items():
            archived = target / 'sources' / f'{sid}{original.suffix.lower()}'
            shutil.copyfile(original, archived)
            row = {'study_id': sid, 'source_filename': original.name,
                   'source_file': str(archived.relative_to(target)),
                   'source_sha256': digest(archived)}
            manifest['articles'].append(row)
            try:
                article = (parse_pdf(archived, study_id=sid) if archived.suffix == '.pdf'
                           else json.loads(archived.read_text()))
                if archived.suffix == '.json' and article.get('study_id') not in (sid, 'P'+sid[1:]):
                    raise ValueError('JSON identity differs from source filename')
                article['study_id'] = sid
                if archived.suffix == '.pdf' and article['title'] == sid:
                    article['title'] = re.sub(r'^[AP][0-9]+[-.]', '', original.stem).replace('-', ' ')
                    row['title_source'] = 'source filename (PDF metadata title unavailable)'
                if archived.suffix == '.pdf':
                    article['source']['filename'] = original.name
                output = target / f'{sid}-article.json'
                write_json(output, article)
                row.update(article_file=output.name, article_sha256=digest(output),
                           page_count=len(article['pages']))
                pages = article['pages']
                if [p['page'] for p in pages] != list(range(1, len(pages)+1)):
                    raise ValueError('Expected physical PDF pages in order')
                if (not pages or article.get('requires_review') or
                        any(p.get('status', 'ok') != 'ok' or not p['text'].strip() for p in pages)):
                    raise ValueError('Article requires review: inspect pages and parser warnings')
                chunks = build_chunks([PageText(p['page'], p['text'], tuple(p.get('sections', [])))
                                       for p in pages], max_chars=2500, overlap_chars=250)
                if not chunks:
                    raise ValueError('No usable chunks')
                chunks_path = target / f'{sid}-chunks.json'
                write_json(chunks_path, [asdict(c) for c in chunks])
                row.update(status='ready', chunks_file=chunks_path.name,
                           chunks_sha256=digest(chunks_path), chunk_count=len(chunks),
                           calls_per_model=len(schema.fields)*len(chunks))
            except Exception as exc:
                row.update(status='requires_review', error=str(exc))
            print(sid, row['status'], row.get('chunk_count', ''), row.get('error', ''), flush=True)
        manifest['status'] = ('ready' if all(r['status']=='ready' for r in manifest['articles'])
                              else 'requires_review')
        manifest['planned_calls_per_model'] = sum(r.get('calls_per_model', 0) for r in manifest['articles'])
    finally:
        write_json(target / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--schema', type=Path, default=Path('config/gender_and_beyond_schema.json'))
    args = parser.parse_args()
    result = prepare(args.input_dir, args.output_dir, args.schema)
    print('Corpus:', args.output_dir, result['status'])
    return 0 if result['status']=='ready' else 1


if __name__ == '__main__':
    raise SystemExit(main())
