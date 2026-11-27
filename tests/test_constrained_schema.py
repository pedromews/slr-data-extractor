import copy
import json
import unittest
from pathlib import Path

from pydantic import ValidationError

from slr_data_extraction.chunking.evidence_segments import SelectedField, SelectedValue
from slr_data_extraction.pipeline import ExtractionPipeline

try:
    import xgrammar as xgr
    from xgrammar.testing import _is_grammar_accept_string
except ImportError:
    xgr = None

ROOT = Path(__file__).resolve().parents[1]
ARTICLE = {'pages': [{'page': 1, 'text': 'Gender bias.', 'sections': []}]}


def requests(config):
    pipeline = ExtractionPipeline(ROOT / 'config/gender_and_beyond_schema.json', config)
    _, prepared = pipeline.prepare(ARTICLE)
    return [item['request'] for item in prepared]


class ConstrainedSchemaTests(unittest.TestCase):
    def test_only_decoding_value_constraints_are_removed(self):
        config = json.loads((ROOT / 'config/models/mistral-nemo-12b-awq-constrained.json').read_text())
        constrained = requests(config)
        plain = requests(dict(config, constrained_generation=False))
        original = SelectedField.model_json_schema()
        expected = copy.deepcopy(original)
        value = expected['$defs']['SelectedValue']['properties']['value']
        value.pop('pattern')
        value.pop('minLength')
        for actual, unconstrained in zip(constrained, plain):
            self.assertEqual(actual['response_format']['json_schema']['schema'], expected)
            self.assertEqual({k:v for k,v in actual.items() if k!='response_format'}, unconstrained)
            prompt_schema = actual['messages'][1]['content'].split('Output JSON schema: ', 1)[1].split('\nPassages:',1)[0]
            self.assertEqual(json.loads(prompt_schema), original)
        self.assertEqual(SelectedField.model_json_schema(), original)

    def test_python_validation_still_rejects_empty_and_blank_values(self):
        for value in ('', ' ', '\t\n'):
            with self.subTest(value=value), self.assertRaises(ValidationError):
                SelectedValue(value=value, evidence_ids=['chunk-0001-e001'])
        for value in ('B', 'Gender bias', 'Bias in "developer" roles',
                      'Training\ndata', 'C:\\code', 'Viés de gênero'):
            with self.subTest(value=value):
                self.assertEqual(SelectedValue(value=value, evidence_ids=['chunk-0001-e001']).value, value)

    def test_unconstrained_profiles_keep_original_prompt_schema_and_controls(self):
        original = SelectedField.model_json_schema()
        for name in ['qwen3-14b-awq-final', 'llama-3.1-8b-awq']:
            config = json.loads((ROOT/f'config/models/{name}.json').read_text())
            for request in requests(config):
                self.assertNotIn('response_format', request)
                self.assertEqual(request['max_tokens'], config['max_tokens'])
                self.assertEqual(request['temperature'], config['temperature'])
                self.assertEqual(request['seed'], config['seed'])
                prompt_schema = request['messages'][1]['content'].split('Output JSON schema: ',1)[1].split('\nPassages:',1)[0]
                self.assertEqual(json.loads(prompt_schema), original)
                if config.get('enable_thinking'):
                    self.assertTrue(request['extra_body']['chat_template_kwargs']['enable_thinking'])

    @unittest.skipIf(xgr is None, 'XGrammar offline tests require the PCAD server environment')
    def test_xgrammar_handles_escaped_strings_and_rejects_trailing_prose(self):
        config = json.loads((ROOT/'config/models/mistral-nemo-12b-awq-constrained.json').read_text())
        schema = requests(config)[0]['response_format']['json_schema']['schema']
        base = {'field_name':'bias_types','status':'extracted',
                'values':[{'value':'Gender bias','evidence_ids':['chunk-0001-e001']}]}
        for whitespace in (False, True):
            grammar = xgr.Grammar.from_json_schema(json.dumps(schema), any_whitespace=whitespace)
            for value in ('Gender bias', 'Bias in "developer" roles', 'Training\ndata',
                          'C:\\code', 'Viés de gênero'):
                obj = copy.deepcopy(base)
                obj['values'][0]['value'] = value
                with self.subTest(whitespace=whitespace, value=value):
                    self.assertTrue(_is_grammar_accept_string(grammar, json.dumps(obj,ensure_ascii=False)))
            valid = json.dumps(base)
            self.assertFalse(_is_grammar_accept_string(grammar, valid+'\nExplanation: text', require_termination=False))
            obj = copy.deepcopy(base)
            obj['values'][0]['evidence_ids'] = []
            self.assertFalse(_is_grammar_accept_string(grammar,json.dumps(obj)))
            obj = copy.deepcopy(base)
            obj['values'][0]['unexpected'] = 'extra'
            self.assertFalse(_is_grammar_accept_string(grammar,json.dumps(obj)))
