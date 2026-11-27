"""Run one model over a frozen A1--A10 corpus; never retry attempted articles."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import urlparse

import httpx

from slr_data_extraction.execution.audit import write_json
from slr_data_extraction.execution.cli import code_hash

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_corpus(corpus):
    manifest = json.loads((corpus / 'manifest.json').read_text())
    if manifest['status'] != 'ready':
        raise ValueError('Corpus is not ready; resolve preparation errors first')
    rows = manifest['articles']
    if [r['study_id'] for r in rows] != [f'A{n}' for n in range(1,11)]:
        raise ValueError('Expected exactly A1--A10 in order')
    if digest(corpus / 'schema.json') != manifest['schema_sha256']:
        raise ValueError('Corpus schema changed')
    for row in rows:
        if row['status'] != 'ready':
            raise ValueError('Article is not ready')
        for key in ['article', 'source', 'chunks']:
            path = (corpus / row[key+'_file']).resolve()
            if not path.is_relative_to(corpus.resolve()) or digest(path) != row[key+'_sha256']:
                raise ValueError(f'{row["study_id"]}: changed corpus {key}')
        article = json.loads((corpus / row['article_file']).read_text())
        if article['study_id'] != row['study_id']:
            raise ValueError('Article identity changed')
    return manifest


def identity(corpus, config_path, config, corpus_manifest):
    scripts = ['run_experiment.py', 'run_article.py', 'run_batch_field.py',
               'prepare_full_article.py', 'check_batch_tokens.py']
    if (config['max_chars'], config['overlap_chars']) != (
            corpus_manifest['max_chars'], corpus_manifest['overlap_chars']):
        raise ValueError('Model profile chunking differs from frozen corpus')
    return {'corpus_sha256': digest(corpus / 'manifest.json'),
            'schema_sha256': corpus_manifest['schema_sha256'],
            'config_sha256': digest(config_path), 'source_sha256': code_hash(),
            'scripts': {name: digest(ROOT / 'scripts' / name) for name in scripts}}


def verify_server(config, logs):
    launch = json.loads((logs / 'launch.json').read_text())
    for key in ['model_id', 'model_revision', 'dtype', 'max_model_len', 'vllm_version',
                'structured_outputs_config']:
        if launch['config'].get(key) != config.get(key):
            raise ValueError(f'Server launch differs from profile: {key}')
    base = config['base_url'].rstrip('/')
    if urlparse(base).hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('Expected a local server')
    with httpx.Client(timeout=15, trust_env=False) as http:
        versions = http.get(base.removesuffix('/v1')+'/version')
        versions.raise_for_status()
        models = http.get(base+'/models')
        models.raise_for_status()
    if versions.json()['version'] != config['vllm_version']:
        raise ValueError('Unexpected live vLLM version')
    if not any(m['id']==config['model_id'] and m.get('max_model_len')==config['max_model_len']
               for m in models.json()['data']):
        raise ValueError('Expected model/context is not served')
    return {'launch_sha256': digest(logs / 'launch.json'),
            'live_version': versions.json(), 'live_models': models.json()}


def execute_articles(corpus, target, rows, state, *, prepare_only=False):
    """A directory or a recorded attempt is sufficient to prohibit resending."""
    env = dict(os.environ, PYTHONPATH=str(ROOT / 'src'))
    for row in rows:
        sid = row['study_id']
        directory = target / 'articles' / sid
        record = state['articles'].get(sid)
        if record is not None or directory.exists():
            if record is not None and record['status']=='completed':
                output = target/'outputs'/f'{sid}-pipeline-output.json'
                if not output.is_file() or digest(output) != record.get('output_sha256'):
                    state['articles'][sid] = {'status': 'failed', 'error': 'Export missing or changed; no retry'}
                    write_json(target/'manifest.json', state)
            if record is None or record['status']=='running':
                state['articles'][sid] = {'status': 'interrupted', 'error': 'Previous attempt preserved; no retry'}
                write_json(target / 'manifest.json', state)
            print(sid, 'previously attempted; skipped', flush=True)
            continue
        # Check source bytes again immediately before the article subprocess.
        if digest(corpus / row['article_file']) != row['article_sha256']:
            raise ValueError(f'{sid}: input changed after preflight')
        state['articles'][sid] = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat()}
        write_json(target / 'manifest.json', state)
        command = [sys.executable, str(ROOT/'scripts/run_article.py'),
                   '--input', str((corpus/row['article_file']).resolve()),
                   '--schema', str((target/'schema.json').resolve()),
                   '--config', str((target/'config.json').resolve()),
                   '--run-dir', str(directory.resolve())]
        if prepare_only:
            command.append('--prepare-only')
        try:
            with (target / f'{sid}.log').open('x') as log:
                process = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT)
            article_manifest = json.loads((directory/'manifest.json').read_text())
            chunks = directory/'prepared/chunks.json'
            if not chunks.is_file() or digest(chunks) != row['chunks_sha256']:
                raise ValueError('Prepared chunks differ from frozen corpus')
            if prepare_only:
                success = process.returncode==0 and article_manifest['status']=='prepared_token_verified'
                status = 'prepared' if success else 'failed'
            else:
                success = (process.returncode==0 and article_manifest['status']=='completed'
                           and article_manifest.get('article_complete') is True)
                status = 'completed' if success else 'failed'
                if success:
                    result = json.loads((directory/'result.json').read_text())
                    expected = [f['name'] for f in json.loads((target/'schema.json').read_text())['fields']]
                    if (result['study_id']!=sid or result['model_id']!=state['model_id']
                            or [f['field_name'] for f in result['fields']] != expected):
                        raise ValueError('Complete result identity or fields differ')
                    shutil.copyfile(directory/'result.json', target/'outputs'/f'{sid}-pipeline-output.json')
            record = {'status': status, 'returncode': process.returncode,
                      'article_status': article_manifest['status'], 'log': f'{sid}.log'}
            if success and not prepare_only:
                record['output_sha256'] = digest(target/'outputs'/f'{sid}-pipeline-output.json')
        except Exception as exc:
            record = {'status': 'failed', 'error': str(exc), 'log': f'{sid}.log'}
        state['articles'][sid] = record
        write_json(target / 'manifest.json', state)
        print(sid, record['status'], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', required=True, type=Path)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--server-log-dir', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--resume', action='store_true', help='Skip every attempted article, including failures')
    parser.add_argument('--prepare-only', action='store_true', help='Check tokens for all articles without generation; use a separate run directory')
    args = parser.parse_args()
    corpus = args.corpus.resolve()
    corpus_manifest = verify_corpus(corpus)
    config = json.loads(args.config.read_text())
    ident = identity(corpus, args.config, config, corpus_manifest)
    server = verify_server(config, args.server_log_dir)
    target = args.run_dir.resolve()
    if args.resume:
        if not (target/'manifest.json').is_file():
            raise ValueError('Cannot resume without an existing experiment manifest')
    else:
        target.mkdir(parents=True, exist_ok=False)
    with (target/'experiment.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.resume:
            state = json.loads((target/'manifest.json').read_text())
            if state['identity']!=ident or state['prepare_only']!=args.prepare_only:
                raise ValueError('Corpus, configuration, code, or execution mode changed')
            if digest(target/'config.json')!=ident['config_sha256'] or digest(target/'schema.json')!=ident['schema_sha256']:
                raise ValueError('Experiment snapshots changed')
        else:
            shutil.copyfile(args.config, target/'config.json')
            shutil.copyfile(corpus/'schema.json', target/'schema.json')
            shutil.copyfile(corpus/'manifest.json', target/'corpus-manifest.json')
            (target/'articles').mkdir()
            (target/'outputs').mkdir()
            state = {'status': 'running', 'model_id': config['model_id'], 'identity': ident,
                     'prepare_only': args.prepare_only, 'articles': {},
                     'failure_policy': 'No retries; resume skips every attempted article',
                     'started_at': datetime.now(timezone.utc).isoformat(), 'server_checks': []}
        state['server_checks'].append(server)
        for name in ['launch.json', 'environment.txt', 'gpu.txt']:
            path = args.server_log_dir/name
            if path.exists():
                destination = target/'server-evidence'/server['launch_sha256']
                destination.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination/name)
        write_json(target/'manifest.json', state)
        try:
            execute_articles(corpus, target, corpus_manifest['articles'], state, prepare_only=args.prepare_only)
            wanted = 'prepared' if args.prepare_only else 'completed'
            state['status'] = ('prepared' if args.prepare_only else 'completed') if all(
                r['status']==wanted for r in state['articles'].values()) else 'completed_with_errors'
        except BaseException:
            state['status'] = 'interrupted_or_failed'
            raise
        finally:
            write_json(target/'manifest.json', state)
    print('Saved:', target, state['status'])
    return 0 if state['status'] in {'prepared', 'completed'} else 1


if __name__ == '__main__':
    raise SystemExit(main())
