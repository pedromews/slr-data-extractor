import json
import re
import unittest
from pathlib import Path

from pydantic import ValidationError

from slr_data_extraction.chunking.evidence_segments import SelectedField, SelectedValue
from slr_data_extraction.pipeline import ExtractionPipeline

ROOT = Path(__file__).resolve().parents[1]


class ConstrainedSchemaTests(unittest.TestCase):
    def test_decoding_pattern_allows_phrases_without_changing_prompts(self):
        config = json.loads((ROOT / 'config/models/llama-3.1-8b-awq.json').read_text())
        article = {'pages': [{'page': 1, 'text': 'Gender bias.', 'sections': []}]}
        requests = []
        for constrained in (False, True):
            pipeline = ExtractionPipeline(
                ROOT / 'config/gender_and_beyond_schema.json',
                dict(config, constrained_generation=constrained),
            )
            _, prepared = pipeline.prepare(article)
            requests.append(prepared[0]['request'])
        plain, constrained = requests
        schema = constrained['response_format']['json_schema']['schema']
        original = SelectedField.model_json_schema()
        self.assertEqual(
            original['$defs']['SelectedValue']['properties']['value']['pattern'], r"\S"
        )
        pattern = schema['$defs']['SelectedValue']['properties']['value']['pattern']
        for value in ('B', 'Gender bias', '  Gender bias  ', 'bias\npattern'):
            with self.subTest(value=value):
                self.assertIsNotNone(re.fullmatch(pattern, value))
                SelectedValue(value=value, evidence_ids=['chunk-0001-e001'])
        for value in ('', ' ', '\t\n'):
            with self.subTest(value=value):
                self.assertIsNone(re.fullmatch(pattern, value))
                with self.assertRaises(ValidationError):
                    SelectedValue(value=value, evidence_ids=['chunk-0001-e001'])
        original['$defs']['SelectedValue']['properties']['value']['pattern'] = pattern
        self.assertEqual(schema, original)
        self.assertEqual(
            {k: v for k, v in constrained.items() if k != 'response_format'}, plain
        )
