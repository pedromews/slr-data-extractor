import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_selected_review_corpus as runner
from slr_data_extraction.pilots import PilotPipeline


class SelectedReviewCorpusTests(unittest.TestCase):
    def run_example(self, base, fits=True, review_decision='retain', stop_after_article=None, resume_after_check=False, config_name='qwen3-14b-awq-combined-12k.json', review_failure=False, extraction_failure=False):
        corpus, target = base/'corpus', base/'run'
        corpus.mkdir()
        config_path = ROOT/'config/models'/config_name
        config = json.loads(config_path.read_text())
        schema = {'schema_id': 'test', 'schema_version': '1', 'title': 'Example', 'fields': [
            {'name': 'observations', 'definition': 'Observed effects.', 'keywords': ['outcome']}]}
        (corpus/'schema.json').write_text(json.dumps(schema))
        pipeline = PilotPipeline(corpus/'schema.json', dict(config, pilot_new_prompt=True))
        for sid in ('A1', 'A8'):
            article = {'study_id': sid, 'title': sid, 'pages': [
                {'page': 1, 'text': 'Evidence.', 'status': 'ok', 'sections': []}]}
            chunks = pipeline.prepare(article)[0]
            (corpus/f'{sid}-article.json').write_text(json.dumps(article))
            (corpus/f'{sid}-chunks.json').write_text(json.dumps([runner.asdict(c) for c in chunks]))
        purposes = []
        class FakeCalls:
            def __init__(self, *args, **kwargs): pass
            def invoke(self, request, validator, purpose):
                purposes.append(purpose)
                if request['model'] != config['model_id'] or request['max_tokens'] != config['max_tokens']:
                    raise AssertionError('Use the selected model and output budget in every stage')
                thinking = request.get('extra_body', {}).get('chat_template_kwargs', {}).get('enable_thinking', False)
                if thinking is not config.get('enable_thinking', False):
                    raise AssertionError('Use the selected model generation mode in every stage')
                if purpose.startswith('extract:'):
                    if extraction_failure and purpose.startswith('extract:A1:'):
                        return {'status': 'failed', 'call_id': purpose, 'error': 'Unknown evidence ID'}
                    value = {'field_name': 'observations', 'status': 'extracted', 'values': [
                        {'value': 'Observed effect', 'evidence_ids': ['chunk-0001-e001']}]}
                    result = validator(value)
                elif purpose.startswith('review:'):
                    if review_failure:
                        return {'status': 'failed', 'call_id': purpose, 'error': 'Invalid response shape'}
                    payload = json.loads(request['messages'][1]['content'])
                    if 'cited_evidence' in payload or len(payload['source_context']) != 1:
                        raise AssertionError('Review must use the selected source context')
                    if request['messages'][0]['content'] != runner.REVIEW_PROMPT:
                        raise AssertionError('Use the frozen generic concise reviewer')
                    if set(payload['output_schema']['properties']) != {'decision', 'reason', 'passage_ids'}:
                        raise AssertionError('Use the tested flat decision contract')
                    result = validator({'decision': review_decision, 'reason': 'Established by the supplied context.',
                                        'passage_ids': ['P01']})
                else:
                    raise AssertionError('A singleton requires no grouping call')
                return {'status': 'completed', 'call_id': purpose, 'decision': result}
        def checked(http, config, request):
            return {'input_tokens': 100 if fits else 100000, 'reserved_output_tokens': request['max_tokens'],
                    'context_limit': config['max_model_len'], 'fits': fits}
        argv = ['run_selected_review_corpus.py', '--corpus', str(corpus), '--run-dir', str(target),
                '--config', str(config_path), '--studies', 'A1', 'A8', '--server-log-dir', str(base/'server')]
        if stop_after_article:
            argv += ['--stop-after-article', stop_after_article]
        with patch.object(sys, 'argv', argv), patch.object(runner, 'verify_corpus'), \
             patch.object(runner, 'verify_server', return_value={}), patch.object(runner, 'Calls', FakeCalls), \
             patch.object(runner, 'token_budget', side_effect=checked), patch('builtins.print'):
            runner.main()
            if resume_after_check:
                self.assertEqual(json.loads((target/'manifest.json').read_text())['status'], 'awaiting_article_check')
                with patch.object(sys, 'argv', ['run_selected_review_corpus.py', '--run-dir', str(target),
                                               '--server-log-dir', str(base/'server'), '--resume']):
                    runner.main()
        return target, purposes

    def test_frozen_concise_review_is_used_in_a_fresh_end_to_end_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory))
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'completed')
            self.assertEqual(manifest['protocol'], 'selected-review-corpus-v5')
            self.assertEqual(manifest['review_prompt_id'], 'reviewer-v1')
            self.assertEqual(manifest['deduplication_prompt_id'], 'deduplication-v1')
            prompts = json.loads((root/'prompts.json').read_text())
            self.assertEqual(prompts['review'], runner.REVIEW_PROMPT)
            self.assertEqual(prompts['review'], (ROOT/'config/prompts/reviewer-v1.txt').read_text())
            self.assertEqual(prompts['deduplication'], runner.GROUP_PROMPT)
            self.assertIn('candidate_reviewer.py', manifest['scripts'])
            self.assertEqual(sum(p.startswith('review:') for p in purposes), 2)
            for sid in ('A1', 'A8'):
                result = json.loads((root/f'{sid}-result.json').read_text())
                self.assertEqual(result['fields'][0]['values'][0]['value'], 'Observed effect')
                audit = root/'fields'/sid/'observations/context-selection'/f'{sid}-observations-0001.json'
                self.assertEqual(json.loads(audit.read_text())['selected_source_spans'], 1)

    def test_llama_uses_frozen_prompts_and_direct_generation_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), config_name='llama-3.1-8b-awq.json')
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'completed')
            self.assertEqual(manifest['review_prompt_id'], 'reviewer-v1')
            self.assertEqual(manifest['deduplication_prompt_id'], 'deduplication-v1')
            for sid in ('A1', 'A8'):
                result = json.loads((root/f'{sid}-result.json').read_text())
                self.assertEqual(result['model_id'], 'hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4')
            prompts = json.loads((root/'prompts.json').read_text())
            self.assertEqual(prompts['review'], (ROOT/'config/prompts/reviewer-v1.txt').read_text())
            self.assertEqual(prompts['deduplication'], (ROOT/'config/prompts/deduplication-v1.txt').read_text())
            self.assertEqual(len(purposes), 4)

    def test_profile_guard_rejects_changed_modes_and_unsupported_models(self):
        qwen = {'model_id': 'Qwen/Qwen3-14B-AWQ', 'enable_thinking': True}
        llama = {'model_id': 'hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4'}
        runner.validate_model_profile(qwen)
        runner.validate_model_profile(llama)
        mistral = {'model_id': 'Ichigo2899/mistralai-Mistral-Nemo-Instruct-2407-AWQ', 'constrained_generation': True}
        runner.validate_model_profile(mistral)
        for config in (dict(qwen, enable_thinking=False), dict(llama, enable_thinking=True),
                       dict(qwen, constrained_generation=True), dict(llama, constrained_generation=True),
                       {'model_id': 'unsupported'}, dict(llama, enable_thinking=0),
                       dict(mistral, constrained_generation=False), dict(mistral, enable_thinking=True)):
            with self.subTest(config=config), self.assertRaisesRegex(ValueError, 'profile'):
                runner.validate_model_profile(config)

    def test_failed_reviews_preserve_values_and_allow_the_next_article(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), review_failure=True)
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'completed_with_errors')
            self.assertEqual(sum(p.startswith('review:') for p in purposes), 2)
            for sid in ('A1', 'A8'):
                result = json.loads((root/f'{sid}-result.json').read_text())
                self.assertEqual(len(result['fields'][0]['values']), 1)
                self.assertEqual(manifest['fields'][sid+'/observations']['review_failures'], 1)

    def test_failed_extraction_exports_partial_article_and_continues(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), extraction_failure=True)
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'completed_with_errors')
            partial = json.loads((root/'A1-result.json').read_text())
            self.assertEqual(partial['fields'][0]['values'], [])
            status = json.loads((root/'review-inputs/A1-processing-status.json').read_text())
            self.assertEqual(status['status'], 'partial_extraction')
            self.assertFalse(status['extraction_complete'])
            self.assertEqual(status['fields']['observations']['extraction_failures'], 1)
            self.assertEqual(status['fields']['observations']['failed_batches'][0]['error'], 'Unknown evidence ID')
            self.assertEqual(json.loads((root/'review-inputs/A1-pipeline-output.json').read_text()), partial)
            self.assertEqual(manifest['articles']['A1'], status)
            self.assertTrue((root/'A8-result.json').exists())
            self.assertTrue(json.loads((root/'A8-processing-status.json').read_text())['extraction_complete'])

    def test_partial_review_input_preserves_references_and_exposes_failure_status(self):
        from export_review import load_articles
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root, _ = self.run_example(base, extraction_failure=True)
            references = base/'references'; references.mkdir()
            reference = {'fields': [{'field_name': 'observations', 'values': [
                {'value': 'Expected effect', 'evidence': [{'quote': 'Evidence.', 'page_start': 1, 'page_end': 1}]}]}]}
            for sid in ('A1', 'A8'):
                (references/f'{sid}-human-reference.json').write_text(json.dumps(reference))
            articles = load_articles(root/'review-inputs', references, json.loads((root/'schema.json').read_text()))
            partial, complete = articles
            self.assertEqual(partial['records']['L'], [])
            self.assertEqual(partial['records']['H'][0]['record']['value'], 'Expected effect')
            self.assertEqual(partial['field_summary'][0][1], 'extração parcial')
            self.assertIn('Falhas na extração: 1/1', partial['field_summary'][0][-1])
            self.assertEqual(complete['records']['L'][0]['record']['value'], 'Observed effect')
            self.assertEqual(complete['field_summary'][0][1], 'extracted')

    def test_article_gate_prevents_starting_the_next_article(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), stop_after_article='A1')
            self.assertEqual(json.loads((root/'manifest.json').read_text())['status'], 'awaiting_article_check')
            self.assertTrue((root/'A1-result.json').exists())
            self.assertFalse((root/'A8-result.json').exists())
            self.assertFalse(any('A8' in purpose for purpose in purposes))

    def test_resume_after_article_check_does_not_repeat_the_first_article(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), stop_after_article='A1', resume_after_check=True)
            self.assertEqual(json.loads((root/'manifest.json').read_text())['status'], 'completed')
            self.assertEqual(sum(p.startswith('extract:A1:') for p in purposes), 1)
            self.assertEqual(sum(p.startswith('extract:A8:') for p in purposes), 1)
            self.assertTrue((root/'A8-result.json').exists())

    def test_removal_is_applied_and_uncertainty_preserves_the_candidate(self):
        for decision, expected in [('remove', []), ('uncertain', ['Observed effect'])]:
            with self.subTest(decision=decision), tempfile.TemporaryDirectory() as directory:
                root, _ = self.run_example(Path(directory), review_decision=decision)
                for sid in ('A1', 'A8'):
                    result = json.loads((root/f'{sid}-result.json').read_text())
                    self.assertEqual([v['value'] for v in result['fields'][0]['values']], expected)

    def test_irreducible_review_overflow_preserves_the_value_and_never_generates(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory), fits=False)
            self.assertEqual(json.loads((root/'manifest.json').read_text())['status'], 'completed_with_errors')
            self.assertFalse(any(p.startswith('review:') for p in purposes))
            for sid in ('A1', 'A8'):
                result = json.loads((root/f'{sid}-result.json').read_text())
                self.assertEqual(result['fields'][0]['values'][0]['value'], 'Observed effect')
                report = json.loads((root/'fields'/sid/'observations/report.json').read_text())
                self.assertEqual(report['review_failures'], 1)

    def test_legacy_run_cannot_be_resumed_under_the_new_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.run_example(Path(directory))
            path = root/'manifest.json'; manifest = json.loads(path.read_text())
            manifest['protocol'] = 'selected-review-corpus-v2'; path.write_text(json.dumps(manifest))
            argv = ['run_selected_review_corpus.py', '--run-dir', str(root), '--server-log-dir', 'unused', '--resume']
            with patch.object(sys, 'argv', argv), self.assertRaisesRegex(AssertionError, 'matching runner'):
                runner.main()


if __name__ == '__main__':
    unittest.main()
