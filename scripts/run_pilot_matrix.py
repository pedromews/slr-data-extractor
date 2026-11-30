"""Six opt-in Qwen pilots on A1/A8, with a fresh baseline and paired reuse."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import sys
from urllib.parse import urlparse

import httpx
from openai import OpenAI

from slr_data_extraction.pilots import PilotPipeline, apply_merge, merge_request, source_items
from slr_data_extraction.definitions.result_definition import FieldExtraction
from slr_data_extraction.execution.audit import Audit, write_json
from slr_data_extraction.execution.cli import code_hash
from slr_data_extraction.execution.response import separate_content
from run_batch_field import consolidate
from run_experiment import verify_corpus, verify_server

ROOT = Path(__file__).resolve().parents[1]
SETUPS = {'old-small': (False, 1), 'new-small': (True, 1),
          'old-large': (False, 2), 'new-large': (True, 2)}
VARIANTS = {'baseline': ('old-small', False), '1-new-prompt': ('new-small', False),
            '2-merge': ('old-small', True), '3-larger-batches': ('old-large', False),
            '4-new-prompt-merge': ('new-small', True), '5-new-prompt-larger': ('new-large', False),
            '6-all': ('new-large', True)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def token_budget(http, config, request):
    base = config['base_url'].rstrip('/').removesuffix('/v1')
    payload = {'model': request['model'], 'messages': request['messages'], 'add_generation_prompt': True,
               'chat_template_kwargs': request.get('extra_body', {}).get('chat_template_kwargs', {})}
    response = http.post(base + '/tokenize', json=payload)
    response.raise_for_status()
    data = response.json()
    limit = min(config['max_model_len'], data['max_model_len'])
    return {'input_tokens': data['count'], 'reserved_output_tokens': request['max_tokens'],
            'context_limit': limit, 'fits': data['count'] + request['max_tokens'] <= limit}


def prepare(target, corpus, config_path, studies):
    manifest = verify_corpus(corpus)
    config = load(config_path)
    if (config['max_chars'], config['overlap_chars']) != (manifest['max_chars'], manifest['overlap_chars']):
        raise ValueError('Pilot must preserve frozen corpus chunks')
    if config['model_id'] != 'Qwen/Qwen3-14B-AWQ' or config.get('constrained_generation'):
        raise ValueError('These pilots use the existing unconstrained Qwen profile')
    if urlparse(config['base_url']).hostname not in {'127.0.0.1', 'localhost', '::1'}:
        raise ValueError('Expected local model server')
    target.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config_path, target/'config.json')
    shutil.copyfile(corpus/'schema.json', target/'schema.json')
    shutil.copyfile(corpus/'manifest.json', target/'corpus-manifest.json')
    shutil.copytree(ROOT/'src', target/'snapshot/src', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'scripts', target/'snapshot/scripts', ignore=shutil.ignore_patterns('__pycache__'))
    state = {'status': 'prepared_unverified', 'started_at': datetime.now(timezone.utc).isoformat(),
             'studies': studies, 'model_id': config['model_id'], 'source_sha256': code_hash(),
             'runner_sha256': digest(__file__), 'variants': VARIANTS,
             'failure_policy': 'No automatic retries; preserve attempted calls',
             'reuse': 'Each extraction setup runs once; paired merge variants reuse its raw values',
             'request_sha256': {}, 'fields': {}, 'planned_extraction_calls': 0}
    for sid in studies:
        article = load(corpus/f'{sid}-article.json')
        out = target/'inputs'/sid
        out.mkdir(parents=True)
        write_json(out/'article.json', article)
        for setup, (new, size) in SETUPS.items():
            pipeline = PilotPipeline(target/'schema.json', dict(config, pilot_new_prompt=new))
            chunks, _ = pipeline.prepare(article)
            if [asdict(c) for c in chunks] != load(corpus/f'{sid}-chunks.json'):
                # Normalize tuples to JSON arrays before comparing the frozen representation.
                if json.loads(json.dumps([asdict(c) for c in chunks])) != load(corpus/f'{sid}-chunks.json'):
                    raise ValueError('Pilot chunking differs from frozen corpus')
            batches = [chunks[start:start+size] for start in range(0, len(chunks), size)]
            directory = target/'prepared'/sid/setup
            directory.mkdir(parents=True)
            write_json(directory/'batches.json', [[c.chunk_id for c in b] for b in batches])
            for field in pipeline.review.fields:
                for bi, selected in enumerate(batches, 1):
                    path = directory/f'{field.name}.batch-{bi:03d}.json'
                    write_json(path, pipeline._request(field, selected, article['pages']))
                    state['request_sha256'][str(path.relative_to(target))] = digest(path)
                    state['planned_extraction_calls'] += 1
    state['identity'] = {str(p.relative_to(target)): digest(p) for p in [target/'config.json', target/'schema.json',
                        *sorted((target/'inputs').rglob('*.json')), *sorted((target/'prepared').rglob('batches.json'))]}
    write_json(target/'manifest.json', state)
    return state


def verify_identity(target, state):
    if state['source_sha256'] != code_hash() or state['runner_sha256'] != digest(__file__):
        raise ValueError('Pilot code changed; use a new run directory')
    for name, expected in {**state['identity'], **state['request_sha256']}.items():
        if digest(target/name) != expected:
            raise ValueError(f'Frozen pilot input changed: {name}')


def merge_field(target, config, field, results, complete, http, client):
    if (target/'status.json').exists():
        return load(target/'status.json')
    if target.exists():
        return {'status': 'interrupted', 'error': 'Existing merge attempt preserved without retry'}
    target.mkdir(parents=True)
    status = {'status': 'running', 'generation_calls': 0}
    write_json(target/'status.json', status)
    try:
        if not complete:
            raise ValueError('Extraction field is incomplete; merge not attempted')
        items = source_items(results)
        write_json(target/'input-values.json', items)
        if not items:
            result = FieldExtraction(field_name=field.name, status='not_found_in_context', values=[])
            mapping = []
        else:
            request = merge_request(config, field, items)
            write_json(target/'request.json', request)
            budget = token_budget(http, config, request)
            write_json(target/'token-check.json', budget)
            if not budget['fits']:
                raise ValueError('Whole-field merge exceeds context budget; no truncation or merge request')
            status['generation_calls'] = 1
            write_json(target/'status.json', status)
            raw = client.chat.completions.with_raw_response.create(**request)
            (target/'response.raw.json').write_text(raw.text)
            response = raw.parse()
            choice = response.choices[0]
            if choice.finish_reason != 'stop' or choice.message.refusal:
                raise ValueError(f'Incomplete/refused merge: {choice.finish_reason}')
            reasoning, final = separate_content(choice.message.model_dump(), config.get('enable_thinking', False))
            (target/'reasoning.txt').write_text(reasoning)
            (target/'final.txt').write_text(final)
            write_json(target/'usage.json', response.usage.model_dump() if response.usage else None)
            result, mapping = apply_merge(field.name, items, json.loads(final))
        write_json(target/'field-result.json', result.model_dump())
        write_json(target/'source-mapping.json', mapping)
        status['status'] = 'completed'
    except Exception as exc:
        status.update(status='failed', error=str(exc))
    write_json(target/'status.json', status)
    return status


def execute(target, state, config, http, client):
    for sid in state['studies']:
        article = load(target/'inputs'/sid/'article.json')
        for setup, (new, _) in SETUPS.items():
            pipeline = PilotPipeline(target/'schema.json', dict(config, pilot_new_prompt=new), client=client)
            chunks, _ = pipeline.prepare(article)
            by_id = {c.chunk_id: c for c in chunks}
            prepared = target/'prepared'/sid/setup
            batches = load(prepared/'batches.json')
            for field in pipeline.review.fields:
                directory = target/'extractions'/sid/setup/field.name
                directory.mkdir(parents=True, exist_ok=True)
                results, errors = [], []
                for bi, ids in enumerate(batches, 1):
                    dest = directory/f'batch-{bi:03d}'
                    status = dest/'field-01.status.json'
                    try:
                        if dest.exists():
                            if not status.exists() or load(status)['status'] != 'completed':
                                raise ValueError('Previously failed or interrupted; not retried')
                            result = FieldExtraction.model_validate(load(dest/'field-01.validated.json'))
                        else:
                            request = load(prepared/f'{field.name}.batch-{bi:03d}.json')
                            dest.mkdir()
                            write_json(dest/'request.json', request)
                            item = {'field': field, 'selected': [by_id[i] for i in ids], 'request': request}
                            result = pipeline.extract([item], article['pages'], Audit(dest))[0]
                        results.append((bi, result))
                    except Exception as exc:
                        errors.append({'batch': bi, 'error': str(exc)})
                    print(sid, setup, field.name, f'{bi}/{len(batches)}', 'failed' if errors and errors[-1]['batch']==bi else 'passed', flush=True)
                exact, provenance = consolidate(field.name, results)
                write_json(directory/'consolidated-review.json', {'complete': not errors, 'errors': errors,
                           'field': exact.model_dump(), 'value_batch_provenance': provenance})
                write_json(directory/'unmerged-values.json', source_items(results))
                if not errors:
                    write_json(directory/'field-result.json', exact.model_dump())
                key = f'{sid}/{setup}/{field.name}'
                record = {'complete': not errors, 'failed_batches': len(errors), 'values_before_exact_merge':
                          sum(len(r.values) for _, r in results), 'values_after_exact_merge': len(exact.values)}
                state['fields'][key] = record
                if setup in {'old-small', 'new-small', 'new-large'}:
                    record['semantic_merge'] = merge_field(target/'merges'/sid/setup/field.name,
                                                           config, field, results, not errors, http, client)
                write_json(target/'manifest.json', state)
    summary = {}
    fields = [f.name for f in PilotPipeline(target/'schema.json', config).review.fields]
    for name, (setup, merge) in VARIANTS.items():
        summary[name] = {}
        for sid in state['studies']:
            output, failures = [], []
            for field in fields:
                base = target/('merges' if merge else 'extractions')/sid/setup/field
                report = state['fields'][f'{sid}/{setup}/{field}']
                complete = report['semantic_merge']['status']=='completed' if merge else report['complete']
                if complete:
                    output.append(load(base/'field-result.json'))
                else:
                    failures.append(field)
            dest = target/'variants'/name/sid
            dest.mkdir(parents=True, exist_ok=True)
            record = {'status': 'failed' if failures else 'completed', 'failed_fields': failures,
                      'value_count': sum(len(f['values']) for f in output) if not failures else None,
                      'successful_fields': len(output), 'extraction_setup': setup, 'semantic_merge': merge}
            if not failures:
                write_json(dest/'result.json', PilotPipeline(target/'schema.json', config).result(article=load(target/'inputs'/sid/'article.json'), fields=[FieldExtraction.model_validate(f) for f in output]).model_dump())
            write_json(dest/'status.json', record)
            summary[name][sid] = record
    write_json(target/'comparison.json', summary)
    state['status'] = 'completed_with_errors' if any(r['status']!='completed' for v in summary.values() for r in v.values()) else 'completed'
    write_json(target/'manifest.json', state)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, default=Path('data/final-corpus-v3'))
    parser.add_argument('--config', type=Path, default=Path('config/models/qwen3-14b-awq-final.json'))
    parser.add_argument('--server-log-dir', type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--studies', nargs='+', default=['A1', 'A8'])
    parser.add_argument('--offline-plan', action='store_true', help='Freeze requests without contacting a server')
    parser.add_argument('--prepare-only', action='store_true', help='Check all extraction token budgets, no generation')
    parser.add_argument('--resume', action='store_true', help='Resume pending calls only, never retry failed calls')
    args = parser.parse_args()
    if not args.studies or len(set(args.studies))!=len(args.studies) or any(s not in {'A1','A8'} for s in args.studies):
        parser.error('Use A1 and/or A8 development cases')
    if not args.offline_plan and args.server_log_dir is None:
        parser.error('--server-log-dir is required for online execution')
    state = load(args.run_dir/'manifest.json') if args.resume else prepare(args.run_dir, args.corpus, args.config, args.studies)
    verify_identity(args.run_dir, state)
    print('Planned extraction calls:', state['planned_extraction_calls'], flush=True)
    if args.offline_plan:
        print('Frozen offline plan; token budgets unverified; no generation.', flush=True)
        return
    config = load(args.run_dir/'config.json')
    with (args.run_dir/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state['server'] = verify_server(config, args.server_log_dir)
        with httpx.Client(timeout=60, trust_env=False) as http:
            checks = {}
            for name in state['request_sha256']:
                checks[name] = token_budget(http, config, load(args.run_dir/name))
            write_json(args.run_dir/'token-checks.json', checks)
            if any(not c['fits'] for c in checks.values()):
                state['status'] = 'token_overflow'
                write_json(args.run_dir/'manifest.json', state)
                raise ValueError('Pilot requests exceed token budget; no generation started')
            if args.prepare_only:
                state['status'] = 'prepared_token_verified'
                write_json(args.run_dir/'manifest.json', state)
                return
            state['status'] = 'running'
            write_json(args.run_dir/'manifest.json', state)
            with OpenAI(base_url=config['base_url'], api_key='EMPTY', timeout=600, max_retries=0) as client:
                execute(args.run_dir, state, config, http, client)
    print('Pilot suite:', state['status'], args.run_dir, flush=True)


if __name__ == '__main__':
    main()
