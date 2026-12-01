import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_reviewer_prompt_pilots as pilot
from slr_data_extraction.cleanup import original_node


class ReviewerPromptTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        self.field = {'name': pilot.SE_FIELD, 'definition': 'Technical tasks, excluding infrastructure.'}
        self.node = original_node('A1-L0001', {'value': 'Software configuration', 'evidence': [
            {'quote': 'We configured the system.', 'chunk_id': 'c1', 'page_start': 1, 'page_end': 1}]})
        self.chunks = {'c1': {'text': 'We configured the system. Full context.', 'section': 'Methods'}}

    def test_only_system_prompt_changes_between_variants(self):
        first, allowed = pilot.build_request(self.config, self.field, self.node, self.chunks, pilot.SUPPLIED_PROMPT)
        second, second_allowed = pilot.build_request(self.config, self.field, self.node, self.chunks, pilot.STRICT_PROMPT)
        self.assertEqual(allowed, {'P01'})
        self.assertEqual(allowed, second_allowed)
        self.assertNotEqual(first['messages'][0], second['messages'][0])
        second['messages'][0] = first['messages'][0]
        self.assertEqual(first, second)

    def test_context_preserved_and_labels_excluded(self):
        self.node['correctness'] = 'SECRET_REVIEW_LABEL'
        self.node['notes'] = 'SECRET_REVIEW_REASON'
        request, _ = pilot.build_request(self.config, self.field, self.node, self.chunks, pilot.SUPPLIED_PROMPT)
        text = json.dumps(request)
        self.assertNotIn('SECRET', text)
        payload = json.loads(request['messages'][1]['content'])
        self.assertEqual(payload['field_definition'], self.field['definition'])
        self.assertEqual(payload['source_context'][0]['text'], self.chunks['c1']['text'])
        self.assertEqual(payload['output_schema']['properties']['passage_ids']['items']['enum'], ['P01'])

    def test_invalid_removals_and_unrequested_changes_rejected(self):
        valid = {'decision': 'remove', 'reason': 'Excluded infrastructure.', 'passage_ids': ['P01']}
        self.assertEqual(pilot.validate(valid, {'P01'}), valid)
        for change in [{'passage_ids': []}, {'passage_ids': ['P99']}, {'passage_ids': ['P01', 'P01']},
                       {'reason': '  '}, {'replacement_value': 'New finding'}, {'decision': 'rewrite'}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                pilot.validate({**valid, **change}, {'P01'})

    def test_uncertain_and_failed_items_preserved_in_derived_copies(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'inputs').mkdir()
            results = {'fields': [{'field_name': pilot.SE_FIELD, 'status': 'extracted', 'values': [
                {'value': value, 'evidence': self.node['evidence']} for value in ['removed', 'uncertain', 'failed']]}]}
            for sid in ('A1', 'A8'):
                (root/'inputs'/f'{sid}-result.json').write_text(json.dumps(results))
                (root/'inputs'/f'{sid}-chunks.json').write_text(json.dumps([{'chunk_id': 'c1', **self.chunks['c1']}]))
            (root/'inputs/schema.json').write_text(json.dumps({'fields': [self.field]}))
            class FakeCalls:
                config = self.config
                def invoke(inner, request, validator, purpose):
                    variant, identifier = purpose.split(':')
                    position = int(identifier[-4:])
                    decision = 'remove' if position == 1 else 'uncertain'
                    status = 'failed' if position == 3 else 'completed'
                    return {'status': status, 'call_id': purpose, 'decision': {'decision': decision, 'reason': 'Test', 'passage_ids': ['P01']}}
            ledger = {}
            with patch.object(pilot, 'make_summary'), patch('builtins.print'):
                pilot.execute(root, FakeCalls(), ledger)
            for variant in pilot.PROMPTS:
                for sid in ('A1', 'A8'):
                    output = json.loads((root/'filtered'/variant/f'{sid}-result.json').read_text())
                    self.assertEqual([value['value'] for value in output['fields'][0]['values']], ['uncertain', 'failed'])
                    self.assertEqual(json.loads((root/'inputs'/f'{sid}-result.json').read_text()), results)


if __name__ == '__main__':
    unittest.main()
