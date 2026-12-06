"""Run fresh combined extraction with the frozen concise reviewer and group deduplication."""
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import time

import httpx
from openai import OpenAI

from slr_data_extraction.pipeline import ExtractionPipeline, SYSTEM_PROMPT
from slr_data_extraction.pilots import PilotPipeline, PILOT_PROMPT
from slr_data_extraction.cleanup import GROUP_PROMPT, original_node, group_request, apply_groups, consolidate_field
from slr_data_extraction.chunking.evidence_segments import build_catalog
from slr_data_extraction.definitions.result_definition import FieldExtraction
from slr_data_extraction.execution.audit import write_json
from slr_data_extraction.execution.json_response import PARSER_VERSION
from slr_data_extraction.execution.cli import code_hash
from slr_data_extraction.validation.evidence_validation import validate_field
from run_batch_field import consolidate
from run_cleanup_pilots import Calls, load, digest
from run_experiment import verify_corpus, verify_server
from candidate_reviewer import PROMPT_ID as REVIEW_PROMPT_ID, REVIEW_PROMPT, build_request, validate
from run_pilot_matrix import token_budget
from review_context import POLICY as CONTEXT_POLICY, select_review_context

ROOT = Path(__file__).resolve().parents[1]


class TimeLimit(Exception):
    pass


STUDIES = tuple(f'A{i}' for i in range(1, 11))


SUPPORTED_PROFILES = {
    'Qwen/Qwen3-14B-AWQ': (True, False),
    'hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4': (False, False),
    'Ichigo2899/mistralai-Mistral-Nemo-Instruct-2407-AWQ': (False, True),
}


def validate_model_profile(config):
    expected = SUPPORTED_PROFILES.get(config['model_id'])
    if (expected is None or config.get('enable_thinking', False) is not expected[0]
            or config.get('constrained_generation', False) is not expected[1]):
        raise ValueError('Use the configured Qwen thinking, Llama direct, or constrained Mistral profile')


def batch_chunks(items):
    batches = [items[start:start+2] for start in range(0, len(items), 2)]
    if [chunk.chunk_id for batch in batches for chunk in batch] != [chunk.chunk_id for chunk in items]:
        raise ValueError('Batch plan changed source coverage')
    return batches


def export_processed_articles(root, pipeline, articles):
    exported = {}
    for sid, article in articles.items():
        paths = [root/'fields'/sid/field.name/'field-result.json' for field in pipeline.review.fields]
        if not all(path.exists() and load(path.parent/'report.json').get('phase') == 'finished'
                   for path in paths):
            continue
        reports = {path.parent.name: load(path.parent/'report.json') for path in paths}
        result = pipeline.result(article, [FieldExtraction.model_validate(load(path)) for path in paths])
        fields = {}
        for field in result.fields:
            report = reports[field.field_name]
            fields[field.field_name] = {
                'extraction_complete': report['extraction_complete'],
                'extraction_batches': report['extraction_batches'],
                'extraction_failures': len(report['failures']),
                'review_failures': report['review_failures'],
                'deduplication_failures': report['consolidation_failures'],
                'values': len(field.values),
                'failed_batches': [{key: failure.get(key) for key in ('batch', 'call_id', 'status', 'error')}
                                   for failure in report['failures']]}
        complete = all(field['extraction_complete'] for field in fields.values())
        cleanup_complete = all(not field['review_failures'] and not field['deduplication_failures']
                               for field in fields.values())
        processing = {'study_id': sid, 'extraction_complete': complete, 'cleanup_complete': cleanup_complete,
                      'status': ('partial_extraction' if not complete else
                                 'completed' if cleanup_complete else 'completed_with_cleanup_failures'),
                      'fields': fields}
        write_json(root/f'{sid}-result.json', result.model_dump())
        write_json(root/f'{sid}-processing-status.json', processing)
        review = root/'review-inputs'
        review.mkdir(exist_ok=True)
        write_json(review/f'{sid}-pipeline-output.json', result.model_dump())
        write_json(review/f'{sid}-processing-status.json', processing)
        exported[sid] = processing
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--corpus', type=Path, default=Path('data/final-corpus-v3'))
    parser.add_argument('--config', type=Path, default=Path('config/models/qwen3-14b-awq-combined-12k.json'))
    parser.add_argument('--server-log-dir', type=Path, required=True)
    parser.add_argument('--minutes', type=float, default=20)
    parser.add_argument('--studies', nargs='+', choices=STUDIES, default=list(STUDIES))
    parser.add_argument('--stop-after-article', choices=STUDIES,
                        help='Stop after this article for inspection; resume without this option to continue')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.minutes <= 0 or len(set(args.studies)) != len(args.studies):
        parser.error('Use a positive time budget and distinct study IDs')
    root = args.run_dir
    if not args.resume:
        verify_corpus(args.corpus)
        root.mkdir(parents=True, exist_ok=False)
        (root/'inputs').mkdir()
        shutil.copyfile(args.config, root/'config.json')
        shutil.copyfile(args.corpus/'schema.json', root/'schema.json')
        for sid in args.studies:
            for kind in ('article', 'chunks'):
                shutil.copyfile(args.corpus/f'{sid}-{kind}.json', root/'inputs'/f'{sid}-{kind}.json')
        write_json(root/'prompts.json', {'extraction': PILOT_PROMPT, 'review': REVIEW_PROMPT, 'deduplication': GROUP_PROMPT})
        write_json(root/'context-policy.json', CONTEXT_POLICY)
        shutil.copytree(ROOT/'src', root/'snapshot/src', ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copytree(ROOT/'scripts', root/'snapshot/scripts', ignore=shutil.ignore_patterns('__pycache__'))
        state = {'status': 'prepared', 'created_at': datetime.now(timezone.utc).isoformat(),
                 'protocol': 'selected-review-corpus-v5', 'studies': args.studies, 'chunks_per_request': 2, 'fields': {},
                 'context_policy': CONTEXT_POLICY, 'review_prompt_id': REVIEW_PROMPT_ID,
                 'deduplication_prompt_id': 'deduplication-v1',
                 'extraction_parser': PARSER_VERSION, 'export_policy': 'processed-fields-with-explicit-failures-v1',
                 'source_sha256': code_hash(),
                 'scripts': {name: digest(ROOT/'scripts'/name) for name in (
                     'run_selected_review_corpus.py', 'run_cleanup_pilots.py', 'run_reviewer_prompt_pilots.py',
                     'candidate_reviewer.py', 'run_pilot_matrix.py', 'review_context.py')},
                 'identity': {str(path.relative_to(root)): digest(path) for path in (
                     root/'config.json', root/'schema.json', root/'prompts.json', root/'context-policy.json',
                     *sorted((root/'inputs').glob('*.json')))},
                 'policy': 'Extraction accepts one intact JSON object inside eligible wrappers without content repair; other stages keep strict JSON parsing. Export all processed article fields with explicit extraction/cleanup failure sidecars, including partial extraction. Full-corpus validation failures use retention fallbacks; pilot circuit breaker disabled. Distinct-concept extraction prompt; two original chunks per extraction request; frozen generic concise review (option 2; reviewer-v1) on up to five relevant/diverse source spans with exact token-budget packing; grouping up to 10 with two cross rounds. Full original evidence is retained. No retries or repairs; failed/uncertain reviews retain values. Process complete articles in frozen study order, with SE tasks first within each article.'}
        write_json(root/'manifest.json', state)
    state = load(root/'manifest.json')
    if args.stop_after_article and args.stop_after_article not in state['studies']:
        parser.error('The inspection article must be included in the frozen study list')
    assert state['protocol'] == 'selected-review-corpus-v5', 'Use the matching runner for a frozen run'
    assert state['source_sha256'] == code_hash(), 'Source changed'
    for name, expected in state['scripts'].items():
        assert digest(ROOT/'scripts'/name) == expected, 'Runner changed'
    for name, expected in state['identity'].items():
        assert digest(root/name) == expected, 'Input changed'
    assert state['context_policy'] == load(root/'context-policy.json'), 'Context policy changed'
    config = load(root/'config.json')
    validate_model_profile(config)
    pipeline = PilotPipeline(root/'schema.json', dict(config, pilot_new_prompt=True))
    articles = {sid: load(root/'inputs'/f'{sid}-article.json') for sid in state['studies']}
    chunks = {sid: pipeline.prepare(article)[0] for sid, article in articles.items()}
    for sid in chunks:
        assert json.loads(json.dumps([asdict(chunk) for chunk in chunks[sid]])) == load(root/'inputs'/f'{sid}-chunks.json')
    batches = {sid: batch_chunks(items) for sid, items in chunks.items()}
    for sid in batches:
        assert [chunk.chunk_id for batch in batches[sid] for chunk in batch] == [chunk.chunk_id for chunk in chunks[sid]]
    fields = sorted(pipeline.review.fields, key=lambda field: field.name != 'software_engineering_tasks')
    plan = [(sid, field) for sid in articles for field in fields]
    state['planned_extraction_calls'] = sum(len(batches[sid]) for sid, field in plan)
    if args.prepare_only:
        write_json(root/'manifest.json', state)
        print('Prepared', state['planned_extraction_calls'], 'fresh extraction calls plus review/consolidation; no generation.')
        return
    end = time.monotonic() + args.minutes*60
    def remaining():
        if time.monotonic() >= end:
            raise TimeLimit()
    with (root/'.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state.update(status='running', server=verify_server(config, args.server_log_dir))
        write_json(root/'manifest.json', state)
        with httpx.Client(timeout=60, trust_env=False) as http, OpenAI(base_url=config['base_url'], api_key='EMPTY', timeout=180, max_retries=0) as client:
            calls = Calls(root, config, http, client, consecutive_failure_limit=None, allow_extraction_wrappers=True)
            def invoke(request, validator, purpose):
                remaining()
                return calls.invoke(request, validator, purpose)
            try:
                # Each field finishes extraction, review, and grouping before moving on.
                for sid, field in plan:
                    directory = root/'fields'/sid/field.name
                    directory.mkdir(parents=True, exist_ok=True)
                    report_path = directory/'report.json'
                    if report_path.exists() and load(report_path).get('phase') == 'finished':
                        continue
                    results, failures = [], []
                    for index, selected_chunks in enumerate(batches[sid], 1):
                        request = pipeline._request(field, selected_chunks, articles[sid]['pages'])
                        def validate_extraction(data, selected=selected_chunks):
                            from slr_data_extraction.pipeline import resolve_selection
                            result = resolve_selection(json.dumps(data), build_catalog(selected))
                            validate_field(result, field, selected, articles[sid]['pages'])
                            return result.model_dump()
                        outcome = invoke(request, validate_extraction, f'extract:{sid}:{field.name}:{index}')
                        if outcome['status'] == 'completed':
                            results.append((index, FieldExtraction.model_validate(outcome['decision'])))
                        else:
                            failures.append({'batch': index, **outcome})
                        write_json(directory/'extraction-progress.json', {'attempted_batches': index, 'total_batches': len(batches[sid]), 'failures': failures, 'values': [result.model_dump() for _, result in results]})
                        print('Extract', sid, field.name, index, len(batches[sid]), outcome['status'], flush=True)
                    exact, provenance = consolidate(field.name, results)
                    write_json(directory/'extracted.json', exact.model_dump())
                    report = {'phase': 'extracted', 'extraction_complete': not failures, 'extraction_batches': len(batches[sid]), 'failures': failures, 'values_extracted': len(exact.values), 'batch_provenance': provenance}
                    write_json(report_path, report)
                    ready = [(sid, field)]
                    for review_sid, review_field in ready:
                        dest = root/'fields'/review_sid/review_field.name
                        report = load(dest/'report.json')
                        if report.get('phase') == 'finished':
                            continue
                        extracted = FieldExtraction.model_validate(load(dest/'extracted.json'))
                        nodes = [original_node(f'{review_sid}-{review_field.name}-{i:04d}', value.model_dump()) for i, value in enumerate(extracted.values, 1)]
                        by_chunk = {chunk.chunk_id: asdict(chunk) for chunk in chunks[review_sid]}
                        ledger, kept = {}, []
                        for node in nodes:
                            request, allowed = build_request(config, review_field.model_dump(), node, by_chunk)
                            def review_budget(prepared_request):
                                remaining()
                                return token_budget(http, config, prepared_request)
                            selection = select_review_context({'review': request}, review_field.model_dump(),
                                node, by_chunk, review_budget, policy=state['context_policy'])
                            context_directory = dest/'context-selection'
                            context_directory.mkdir(exist_ok=True)
                            write_json(context_directory/f'{node["id"]}.json', selection['audit'])
                            if selection['status'] == 'ready':
                                allowed = selection['allowed_passages']
                                outcome = invoke(selection['requests']['review'],
                                    lambda data: validate(data, allowed), f'review:{node["id"]}')
                            else:
                                outcome = {'status': 'overflow', 'generation_calls': 0,
                                           'error': selection['audit']['reason']}
                            ledger[node['id']] = outcome
                            if outcome['status'] != 'completed' or outcome['decision']['decision'] != 'remove':
                                kept.append(node)
                            write_json(dest/'reviews.json', ledger)
                            print('Review', node['id'], outcome['status'], outcome.get('decision', {}).get('decision'), flush=True)
                        def merge(packet):
                            request, aliases = group_request(config, review_field.model_dump(), packet)
                            def validated(data):
                                apply_groups(data, aliases)
                                return data
                            return invoke(request, validated, f'consolidate:{review_sid}:{review_field.name}')
                        merged, events = consolidate_field(kept, 10, merge, cross_rounds=2)
                        write_json(dest/'consolidation.json', {'nodes': merged, 'events': events})
                        output = FieldExtraction(field_name=review_field.name, status='extracted' if merged else 'not_found_in_context', values=[{'value': node['value'], 'evidence': node['evidence']} for node in merged])
                        write_json(dest/'field-result.json', output.model_dump())
                        report.update(phase='finished', review_failures=sum(row['status'] != 'completed' for row in ledger.values()), values_after_review=len(kept), values_after_consolidation=len(merged), consolidation_failures=sum(event['status'] != 'completed' for event in events))
                        write_json(dest/'report.json', report)
                        state['fields'][f'{review_sid}/{review_field.name}'] = report
                        state['articles'] = export_processed_articles(root, pipeline, articles)
                        write_json(root/'manifest.json', state)
                        print('Finished field', review_sid, review_field.name, report, flush=True)
                        if args.stop_after_article == review_sid and all(
                                state['fields'].get(f'{review_sid}/{f.name}', {}).get('phase') == 'finished'
                                for f in pipeline.review.fields):
                            state.update(status='awaiting_article_check', stopped_after_article=review_sid)
                            return
                state['status'] = 'completed_with_errors' if any(not row['extraction_complete'] or row['review_failures'] or row['consolidation_failures'] for row in state['fields'].values()) else 'completed'
            except TimeLimit:
                state['status'] = 'paused_at_time_limit'
            except BaseException as exc:
                state.update(status='interrupted_or_failed', error=str(exc))
                raise
            finally:
                state['articles'] = export_processed_articles(root, pipeline, articles)
                state['updated_at'] = datetime.now(timezone.utc).isoformat()
                write_json(root/'manifest.json', state)
                print('Run:', state['status'], flush=True)


if __name__ == '__main__':
    main()
