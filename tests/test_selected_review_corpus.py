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
    def run_example(self, base, fits=True):
        corpus, target = base/'corpus', base/'run'
        corpus.mkdir()
        config_path = ROOT/'config/models/qwen3-14b-awq-combined-12k.json'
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
            def __init__(self, *args): pass
            def invoke(self, request, validator, purpose):
                purposes.append(purpose)
                if purpose.startswith('extract:'):
                    value = {'field_name': 'observations', 'status': 'extracted', 'values': [
                        {'value': 'Observed effect', 'evidence_ids': ['chunk-0001-e001']}]}
                    result = validator(value)
                elif purpose.startswith('review:'):
                    payload = json.loads(request['messages'][1]['content'])
                    if 'cited_evidence' in payload or len(payload['source_context']) != 1:
                        raise AssertionError('Review must use the selected source context')
                    result = validator({name: {'result': 'pass', 'reason': 'Explicitly established.',
                                        'passage_ids': ['P01']} for name in ('field_fit', 'scope', 'attribution', 'support')})
                else:
                    raise AssertionError('A singleton requires no grouping call')
                return {'status': 'completed', 'call_id': purpose, 'decision': result}
        def checked(http, config, request):
            return {'input_tokens': 100 if fits else 100000, 'reserved_output_tokens': request['max_tokens'],
                    'context_limit': config['max_model_len'], 'fits': fits}
        argv = ['run_selected_review_corpus.py', '--corpus', str(corpus), '--run-dir', str(target),
                '--config', str(config_path), '--studies', 'A1', 'A8', '--server-log-dir', str(base/'server')]
        with patch.object(sys, 'argv', argv), patch.object(runner, 'verify_corpus'), \
             patch.object(runner, 'verify_server', return_value={}), patch.object(runner, 'Calls', FakeCalls), \
             patch.object(runner, 'token_budget', side_effect=checked), patch('builtins.print'):
            runner.main()
        return target, purposes

    def test_selected_checklist_review_is_used_in_a_fresh_end_to_end_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root, purposes = self.run_example(Path(directory))
            manifest = json.loads((root/'manifest.json').read_text())
            self.assertEqual(manifest['status'], 'completed')
            self.assertEqual(manifest['protocol'], 'selected-review-corpus-v1')
            self.assertEqual(sum(p.startswith('review:') for p in purposes), 2)
            for sid in ('A1', 'A8'):
                result = json.loads((root/f'{sid}-result.json').read_text())
                self.assertEqual(result['fields'][0]['values'][0]['value'], 'Observed effect')
                audit = root/'fields'/sid/'observations/context-selection'/f'{sid}-observations-0001.json'
                self.assertEqual(json.loads(audit.read_text())['selected_source_spans'], 1)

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
            manifest['protocol'] = 'combined-corpus-v1'; path.write_text(json.dumps(manifest))
            argv = ['run_selected_review_corpus.py', '--run-dir', str(root), '--server-log-dir', 'unused', '--resume']
            with patch.object(sys, 'argv', argv), self.assertRaisesRegex(AssertionError, 'matching runner'):
                runner.main()


if __name__ == '__main__':
    unittest.main()
