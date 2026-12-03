import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_checklist_reviewer_pilot as pilot
from slr_data_extraction.cleanup import original_node
from run_reviewer_prompt_pilots import build_request as strict_request, STRICT_PROMPT


def checks(**changes):
    output = {name: {'result': 'pass', 'reason': 'Established by P01.', 'passage_ids': ['P01']}
              for name in pilot.CHECKS}
    for name, result in changes.items():
        output[name]['result'] = result
        if result == 'not_applicable':
            output[name]['passage_ids'] = []
    return output


class ChecklistReviewerTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT/'config/models/qwen3-14b-awq-combined-12k.json').read_text())
        self.field = {'name': 'arbitrary_field', 'definition': 'Outcomes established by the current study.'}
        self.node = original_node('A1-L0001', {'value': 'A measured outcome', 'evidence': [
            {'quote': 'We measured the outcome.', 'chunk_id': 'c1', 'page_start': 1, 'page_end': 1}]})
        self.chunks = {'c1': {'text': 'Earlier work. We measured the outcome. Further context.', 'section': 'Results'}}

    def test_decision_table_with_unknowns_and_inapplicable_conditions(self):
        for data, expected in [(checks(), 'retain'),
                (checks(scope='not_applicable', attribution='not_applicable'), 'retain'),
                (checks(support='uncertain'), 'uncertain'),
                (checks(field_fit='fail'), 'remove'),
                (checks(field_fit='fail', support='uncertain'), 'remove')]:
            with self.subTest(data=data):
                validated = pilot.validate_checklist(data, {'P01'})
                self.assertEqual(validated['decision'], expected)

    def test_invalid_source_references_and_shortcuts_are_rejected(self):
        invalid = [checks(field_fit='not_applicable'), checks(support='not_applicable')]
        for name, change in [('scope', {'result': 'fail', 'passage_ids': []}),
                             ('support', {'passage_ids': []}),
                             ('field_fit', {'passage_ids': ['P99']}),
                             ('support', {'passage_ids': ['P01', 'P01']}),
                             ('scope', {'reason': '  '})]:
            value = checks(); value[name].update(change); invalid.append(value)
        value = checks(); value['decision'] = 'retain'; invalid.append(value)
        for data in invalid:
            with self.subTest(data=data), self.assertRaises(ValueError):
                pilot.validate_checklist(data, {'P01'})

    def test_only_prompt_and_output_contract_differ_from_baseline(self):
        baseline, allowed = strict_request(self.config, self.field, self.node, self.chunks, STRICT_PROMPT)
        proposed, proposed_allowed = pilot.build_request(self.config, self.field, self.node, self.chunks)
        self.assertEqual(allowed, proposed_allowed)
        old_payload = json.loads(baseline['messages'][1]['content'])
        new_payload = json.loads(proposed['messages'][1]['content'])
        old_payload.pop('output_schema'); new_payload.pop('output_schema')
        self.assertEqual(old_payload, new_payload)
        self.assertEqual({k: v for k, v in baseline.items() if k != 'messages'},
                         {k: v for k, v in proposed.items() if k != 'messages'})
        self.assertEqual(new_payload['source_context'][0]['text'], self.chunks['c1']['text'])

    def test_labels_never_enter_model_inputs_and_original_evidence_is_preserved(self):
        self.node['correctness'] = 'SECRET_LABEL'
        self.node['reference_ids'] = ['SECRET_REFERENCE']
        before = copy.deepcopy(self.node)
        request, _ = pilot.build_request(self.config, self.field, self.node, self.chunks)
        self.assertNotIn('SECRET', json.dumps(request))
        self.assertEqual(self.node, before)
        schema = json.loads(request['messages'][1]['content'])['output_schema']
        self.assertEqual(schema['$defs']['Check']['properties']['passage_ids']['items']['enum'], ['P01'])
        for domain_term in ('bias', 'software engineering', 'gender'):
            self.assertNotIn(domain_term, pilot.CHECKLIST_PROMPT.lower())

    def test_sampling_is_balanced_and_deterministic(self):
        fields, labels = {}, {}
        for sid in ('A1', 'A8'):
            fields[sid] = {}
            for field in ('f1', 'f2', 'f3'):
                fields[sid][field] = []
                for i, label in enumerate(('correto', 'incorreto', 'parcialmente correto')):
                    key = f'{sid}-{field}-{i}'
                    node = copy.deepcopy(self.node); node['id'] = key
                    fields[sid][field].append(node); labels[key] = {'correctness': label}
        first = pilot.choose_items(fields, labels, 12)
        self.assertEqual(first, pilot.choose_items(fields, labels, 12))
        self.assertEqual(len(first), len(set(first)))
        from collections import Counter
        self.assertEqual(set(Counter(labels[k]['correctness'] for k in first).values()), {4})
        self.assertEqual(set(Counter(k.split('-')[0] for k in first).values()), {6})

    def test_failed_reviews_are_uncertain_and_cached_items_are_not_reissued(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'inputs').mkdir()
            selected = ['A1-L0001', 'A8-L0001']
            (root/'manifest.json').write_text(json.dumps({'studies': ['A1', 'A8'], 'selected_items': selected}))
            labels = {}
            for sid in ('A1', 'A8'):
                item = {'value': self.node['value'], 'evidence': self.node['evidence']}
                (root/'inputs'/f'{sid}-result.json').write_text(json.dumps({'fields': [
                    {'field_name': self.field['name'], 'values': [item]}]}))
                (root/'inputs'/f'{sid}-chunks.json').write_text(json.dumps([{'chunk_id': 'c1', **self.chunks['c1']}]))
                labels[f'{sid}-L0001'] = {'correctness': 'correto', 'evidence': 'completa', 'value': item['value']}
            (root/'inputs/schema.json').write_text(json.dumps({'fields': [self.field]}))
            (root/'inputs/review-labels.json').write_text(json.dumps({'items': labels}))
            class FakeCalls:
                config = self.config
                count = 0
                def invoke(inner, request, validator, purpose):
                    inner.count += 1
                    if purpose == 'checklist:A8-L0001':
                        return {'status': 'failed', 'call_id': purpose, 'error': 'Test failure'}
                    data = checks(field_fit='fail') if purpose.startswith('checklist:') else {
                        'decision': 'retain', 'reason': 'Supported.', 'passage_ids': ['P01']}
                    return {'status': 'completed', 'call_id': purpose, 'decision': validator(data)}
            ledger = {}; calls = FakeCalls()
            from unittest.mock import patch
            with patch('builtins.print'):
                pilot.execute(root, calls, ledger)
                pilot.execute(root, calls, ledger)
            self.assertEqual(calls.count, 4)
            self.assertEqual(ledger['checklist']['A1-L0001']['decision'], 'remove')
            self.assertEqual(ledger['checklist']['A8-L0001']['decision'], 'uncertain')
            self.assertFalse((root/'A1-result.json').exists())
            summary = json.loads((root/'comparison.json').read_text())
            self.assertEqual(summary['variants']['checklist']['failed_or_blocked'], 1)
            self.assertEqual(len(summary['disagreements']), 2)

    def test_budget_blocked_selected_context_preserves_candidates_without_generation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'inputs').mkdir()
            (root/'manifest.json').write_text(json.dumps({'studies': ['A1', 'A8'],
                'selected_items': ['A1-L0001'], 'context_mode': 'selected',
                'context_policy': pilot.CONTEXT_POLICY}))
            for sid in ('A1', 'A8'):
                (root/'inputs'/f'{sid}-result.json').write_text(json.dumps({'fields': [
                    {'field_name': self.field['name'], 'values': [
                        {'value': self.node['value'], 'evidence': self.node['evidence']}]}]}))
                (root/'inputs'/f'{sid}-chunks.json').write_text(json.dumps([{'chunk_id': 'c1', **self.chunks['c1']}]))
            (root/'inputs/schema.json').write_text(json.dumps({'fields': [self.field]}))
            (root/'inputs/review-labels.json').write_text(json.dumps({'items': {
                'A1-L0001': {'correctness': 'correto', 'evidence': 'completa', 'value': self.node['value']}}}))
            class NoGeneration:
                config = self.config
                http = object()
                def invoke(inner, *args):
                    raise AssertionError('Blocked selection must never call generation')
            ledger = {}
            from unittest.mock import patch
            with patch('builtins.print'), patch.object(pilot, 'token_budget', side_effect=lambda http, config, request: {
                    'input_tokens': 100000, 'reserved_output_tokens': request['max_tokens'],
                    'context_limit': 12288, 'fits': False}):
                pilot.execute(root, NoGeneration(), ledger)
            for variant in pilot.VARIANTS:
                self.assertEqual(ledger[variant]['A1-L0001']['decision'], 'uncertain')
                self.assertEqual(ledger[variant]['A1-L0001']['generation_calls'], 0)
            audit = json.loads((root/'context-selection/A1-L0001.json').read_text())
            self.assertEqual(audit['status'], 'overflow')


if __name__ == '__main__':
    unittest.main()
