import importlib.util
import json
from pathlib import Path
import runpy
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

from slr_data_extraction.pipeline import ExtractionPipeline

ROOT = Path(__file__).resolve().parents[1]


class ServerProfileTests(unittest.TestCase):
    def launch(self, config, base):
        path = base/'profile.json'
        path.write_text(json.dumps(config))
        logs = base/'logs'
        with patch('sys.argv', ['serve_pilot.py', '--config', str(path), '--log-dir', str(logs)]), \
                patch('importlib.metadata.version', return_value='0.11.0'), \
                patch('subprocess.run', return_value=SimpleNamespace(returncode=0)):
            with self.assertRaises(SystemExit) as outcome:
                runpy.run_path(str(ROOT/'scripts/serve_pilot.py'), run_name='__main__')
        self.assertEqual(outcome.exception.code, 0)
        return json.loads((logs/'launch.json').read_text())

    def test_compact_profile_passes_and_records_server_option(self):
        config = json.loads((ROOT/'config/models/mistral-nemo-12b-awq-compact-json.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            launch = self.launch(config, Path(tmp))
        command = launch['command']
        position = command.index('--structured-outputs-config')
        self.assertEqual(json.loads(command[position+1]), config['structured_outputs_config'])
        self.assertEqual(launch['config'], config)

    def test_existing_qwen_launch_does_not_add_grammar_options(self):
        config = json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            launch = self.launch(config, Path(tmp))
        self.assertNotIn('--structured-outputs-config', launch['command'])
        self.assertEqual(launch['command'][launch['command'].index('--dtype')+1], 'bfloat16')

    def test_server_formatting_option_does_not_change_extraction_request(self):
        requests = []
        for name in ['mistral-nemo-12b-awq-constrained', 'mistral-nemo-12b-awq-compact-json']:
            config = json.loads((ROOT/f'config/models/{name}.json').read_text())
            pipeline = ExtractionPipeline(ROOT/'config/gender_and_beyond_schema.json', config)
            _, prepared = pipeline.prepare({'pages': [{'page': 1, 'text': 'Gender bias.', 'sections': []}]})
            requests.append(prepared[0]['request'])
        self.assertEqual(requests[0], requests[1])

    def test_experiment_rejects_server_without_requested_formatting_option(self):
        spec = importlib.util.spec_from_file_location('experiment', ROOT/'scripts/run_experiment.py')
        experiment = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(experiment)
        config = json.loads((ROOT/'config/models/mistral-nemo-12b-awq-compact-json.json').read_text())
        old = {k:v for k,v in config.items() if k!='structured_outputs_config'}
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp)
            (logs/'launch.json').write_text(json.dumps({'config': old}))
            with patch.object(experiment.httpx, 'Client') as client:
                with self.assertRaisesRegex(ValueError, 'structured_outputs_config'):
                    experiment.verify_server(config, logs)
                client.assert_not_called()
