import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]


def module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT/'scripts'/f'{name}.py')
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


prepare_corpus = module('prepare_corpus')
experiment = module('run_experiment')


class ExperimentTests(unittest.TestCase):
    def make_corpus(self, base):
        inputs = base/'inputs'
        inputs.mkdir()
        for n in range(1,11):
            (inputs/f'P{n}-paper.json').write_text(json.dumps({
                'study_id': f'P{n}', 'title': f'Article {n}', 'requires_review': False,
                'pages': [{'page': 1, 'text': 'Gender bias.', 'status': 'ok', 'sections': []}]}))
        corpus = base/'corpus'
        with patch('builtins.print'):
            prepare_corpus.prepare(inputs, corpus, ROOT/'config/gender_and_beyond_schema.json')
        return corpus

    def test_prepared_corpus_normalizes_identity_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as temporary:
            corpus = self.make_corpus(Path(temporary))
            manifest = experiment.verify_corpus(corpus)
            self.assertEqual(manifest['planned_calls_per_model'], 80)
            article = corpus/'A3-article.json'
            document = json.loads(article.read_text())
            self.assertEqual(document['study_id'], 'A3')
            document['pages'][0]['text'] = 'Changed text.'
            article.write_text(json.dumps(document))
            with self.assertRaisesRegex(ValueError, 'changed corpus article'):
                experiment.verify_corpus(corpus)

    def test_failed_and_interrupted_articles_are_not_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            corpus = self.make_corpus(base)
            manifest = experiment.verify_corpus(corpus)
            target = base/'experiment'
            target.mkdir()
            (target/'articles').mkdir()
            (target/'outputs').mkdir()
            (target/'schema.json').write_bytes((corpus/'schema.json').read_bytes())
            (target/'config.json').write_text('{}')
            names = [f['name'] for f in json.loads((corpus/'schema.json').read_text())['fields']]
            state = {'model_id': 'test-model', 'articles': {}}
            calls = []

            def fake_run(command, **kwargs):
                destination = Path(command[command.index('--run-dir')+1])
                sid = destination.name
                calls.append(sid)
                destination.mkdir()
                if sid == 'A3':
                    raise KeyboardInterrupt()
                (destination/'prepared').mkdir()
                row = next(r for r in manifest['articles'] if r['study_id']==sid)
                (destination/'prepared/chunks.json').write_bytes((corpus/row['chunks_file']).read_bytes())
                failed = sid=='A2'
                (destination/'manifest.json').write_text(json.dumps({
                    'status': 'completed_with_errors' if failed else 'completed',
                    'article_complete': not failed}))
                if not failed:
                    (destination/'result.json').write_text(json.dumps({
                        'study_id': sid, 'model_id': 'test-model',
                        'fields': [{'field_name': name, 'values': []} for name in names]}))
                return SimpleNamespace(returncode=0)

            with patch.object(experiment.subprocess, 'run', side_effect=fake_run), patch('builtins.print'):
                with self.assertRaises(KeyboardInterrupt):
                    experiment.execute_articles(corpus, target, manifest['articles'], state)
                experiment.execute_articles(corpus, target, manifest['articles'], state)
            self.assertEqual(calls, [f'A{n}' for n in range(1,11)])
            self.assertEqual(state['articles']['A2']['status'], 'failed')
            self.assertEqual(state['articles']['A3']['status'], 'interrupted')
            self.assertFalse((target/'outputs/A2-pipeline-output.json').exists())
            self.assertFalse((target/'outputs/A3-pipeline-output.json').exists())
            self.assertEqual(len(list((target/'outputs').glob('*.json'))), 8)

    def test_token_only_runs_never_export_article_results(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            corpus = self.make_corpus(base)
            manifest = experiment.verify_corpus(corpus)
            target = base/'experiment'
            target.mkdir()
            (target/'articles').mkdir()
            (target/'outputs').mkdir()
            state = {'model_id': 'test-model', 'articles': {}}
            def fake_run(command, **kwargs):
                self.assertIn('--prepare-only', command)
                destination = Path(command[command.index('--run-dir')+1])
                destination.mkdir()
                (destination/'prepared').mkdir()
                row = next(r for r in manifest['articles'] if r['study_id']==destination.name)
                (destination/'prepared/chunks.json').write_bytes((corpus/row['chunks_file']).read_bytes())
                (destination/'manifest.json').write_text(json.dumps({'status': 'prepared_token_verified'}))
                return SimpleNamespace(returncode=0)
            with patch.object(experiment.subprocess, 'run', side_effect=fake_run), patch('builtins.print'):
                experiment.execute_articles(corpus, target, manifest['articles'], state, prepare_only=True)
            self.assertTrue(all(r['status']=='prepared' for r in state['articles'].values()))
            self.assertEqual(list((target/'outputs').iterdir()), [])

    def test_server_launch_dtype_mismatch_prevents_network_and_execution(self):
        with tempfile.TemporaryDirectory() as temporary:
            logs = Path(temporary)
            (logs/'launch.json').write_text(json.dumps({'config': {
                'model_id': 'model', 'model_revision': 'revision', 'dtype': 'float16'}}))
            with patch.object(experiment.httpx, 'Client') as client:
                with self.assertRaisesRegex(ValueError, 'dtype'):
                    experiment.verify_server({'model_id': 'model', 'model_revision': 'revision',
                                              'dtype': 'bfloat16'}, logs)
                client.assert_not_called()
