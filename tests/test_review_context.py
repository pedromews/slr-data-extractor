import copy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from review_context import (POLICY, locate, packed_request, select_review_context,
                            source_context)


def template(extra=''):
    return {'model': 'test-model', 'max_tokens': 20, 'seed': 42,
            'messages': [{'role': 'system', 'content': 'Review supplied sources.'+extra},
                         {'role': 'user', 'content': json.dumps({
                             'field_name': 'effects', 'field_definition': 'Observed battery overheating.',
                             'candidate_value': 'battery overheating',
                             'cited_evidence': [{'quote': 'Legacy duplicated quotation.'}],
                             'source_context': [{'passage_id': 'OLD', 'text': 'Legacy full context.'}],
                             'output_schema': {'properties': {'passage_ids': {
                                 'type': 'array', 'items': {'type': 'string', 'enum': ['OLD']}}}}})}]}


def source(quotes):
    chunks, evidence = {}, []
    for index, quote in enumerate(quotes, 1):
        key = f'c{index:02d}'
        chunks[key] = {'text': quote, 'section': 'Measurements'}
        evidence.append({'quote': quote, 'chunk_id': key, 'page_start': index, 'page_end': index})
    return {'id': 'ITEM', 'value': 'battery overheating', 'evidence': evidence}, chunks


def budget(limit=100000):
    # An exact synthetic tokenizer: one character per token. Production injects
    # the server's /tokenize check, including its chat template and output cap.
    def check(request):
        count = len(json.dumps(request['messages'], ensure_ascii=False))
        return {'input_tokens': count, 'reserved_output_tokens': request['max_tokens'],
                'context_limit': limit, 'fits': count+request['max_tokens'] <= limit}
    return check


class ReviewContextTests(unittest.TestCase):
    definition = {'name': 'effects', 'definition': 'Observed battery overheating.', 'keywords': ['temperature']}

    def select(self, node, chunks, checker=None, templates=None, **changes):
        policy = {**copy.deepcopy(POLICY), **changes}
        return select_review_context(templates or {'review': template()}, self.definition, node, chunks,
                                     checker or budget(), policy=policy)

    def test_relevance_prefers_direct_information_to_unrelated_text(self):
        node, chunks = source(['Software licensing is discussed.', 'Battery overheating increased temperature.'])
        result = self.select(node, chunks, max_segments=1)
        self.assertEqual(result['audit']['represented_evidence_indices'], [2])

    def test_diversity_retains_complementary_information_and_contradictions(self):
        node, chunks = source(['Battery overheating was observed.', 'Battery overheating was observed.',
                               'Battery overheating was not observed.'])
        result = self.select(node, chunks, max_segments=2)
        self.assertEqual(result['audit']['represented_evidence_indices'], [1, 3])

    def test_at_most_five_spans_and_all_original_data_preserved(self):
        node, chunks = source([f'Battery overheating was measured in condition {i}.' for i in range(8)])
        node['human_label'] = 'SECRET_LABEL'
        before = copy.deepcopy((node, chunks))
        result = self.select(node, chunks)
        self.assertEqual(result['audit']['selected_source_spans'], 5)
        self.assertEqual(len(result['audit']['omitted_evidence_indices']), 3)
        self.assertEqual((node, chunks), before)
        self.assertNotIn('SECRET_LABEL', json.dumps(result['requests']))

    def test_quotes_and_overlapping_context_are_sent_once(self):
        text = 'Battery overheating was measured. Battery overheating was lower after cooling.'
        node = {'value': 'battery overheating', 'evidence': [
            {'quote': sentence, 'chunk_id': 'c'} for sentence in (
                'Battery overheating was measured.', 'Battery overheating was lower after cooling.')]}
        result = self.select(node, {'c': {'text': text}})
        payload = json.loads(result['requests']['review']['messages'][1]['content'])
        self.assertNotIn('cited_evidence', payload)
        self.assertEqual(len(payload['source_context']), 1)
        self.assertEqual(payload['source_context'][0]['text'], text)
        self.assertEqual(payload['output_schema']['properties']['passage_ids']['items']['enum'], ['P01'])

    def test_whitespace_and_repeated_quote_page_locations_are_respected(self):
        text = 'A\n B. A B.'
        chunk = {'text': text, 'page_spans': [[0, 6, 1], [6, len(text), 2]]}
        evidence = {'quote': 'A B', 'page_start': 2, 'page_end': 2}
        self.assertEqual(locate(evidence, chunk), (6, 9))
        self.assertEqual(locate({'quote': 'A B'}, chunk), (0, 9))

    def test_missing_source_text_is_never_silently_substituted(self):
        node, chunks = source(['Battery overheating was measured.'])
        chunks['c01']['text'] = 'Different source text.'
        with self.assertRaises(ValueError):
            self.select(node, chunks)

    def test_duplicate_records_for_the_same_source_span_keep_provenance(self):
        node, chunks = source(['Battery overheating was measured.'])
        node['evidence'].append(copy.deepcopy(node['evidence'][0]))
        result = self.select(node, chunks)
        self.assertEqual(result['audit']['selected_source_spans'], 1)
        self.assertEqual(result['audit']['represented_evidence_indices'], [1, 2])

    def test_budget_shrinks_context_but_preserves_the_complete_quotation(self):
        quote = 'Battery overheating was measured.'
        node, chunks = source([quote])
        chunks['c01']['text'] = 'x '*2000+quote+' y'*2000
        result = self.select(node, chunks, budget(1400))
        self.assertEqual(result['status'], 'ready')
        self.assertIsNotNone(result['audit']['context_radius'])
        self.assertTrue(any(not attempt['checks']['review']['fits'] for attempt in result['audit']['attempts']))
        request = result['requests']['review']
        self.assertTrue(budget(1400)(request)['fits'])
        payload = json.loads(request['messages'][1]['content'])
        self.assertIn(quote, payload['source_context'][0]['text'])

    def test_budget_can_return_fewer_than_five_passages(self):
        node, chunks = source(['Battery overheating.', 'Battery overheating '+'condition '*35])
        full = self.select(node, chunks, max_segments=1, context_radii=[0])
        first = budget()(full['requests']['review'])
        result = self.select(node, chunks, budget(first['input_tokens']+first['reserved_output_tokens']+5),
                             context_radii=[0])
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['audit']['selected_source_spans'], 1)

    def test_irreducible_overflow_returns_no_request_for_generation(self):
        node, chunks = source(['Battery overheating.'])
        result = self.select(node, chunks, budget(20))
        self.assertEqual(result['status'], 'overflow')
        self.assertEqual(result['requests'], {})
        self.assertEqual(result['allowed_passages'], set())
        self.assertEqual(result['audit']['represented_evidence_indices'], [])

    def test_paired_variants_have_identical_context_and_both_fit(self):
        node, chunks = source(['Battery overheating was measured.'])
        chunks['c01']['text'] = 'x '*2000+node['evidence'][0]['quote']+' y'*2000
        originals = {'small': template(), 'large': template('Extra instructions. '*20)}
        before = copy.deepcopy(originals)
        result = self.select(node, chunks, budget(1600), templates=originals)
        self.assertEqual(result['status'], 'ready')
        payloads = [json.loads(request['messages'][1]['content']) for request in result['requests'].values()]
        self.assertEqual(payloads[0]['source_context'], payloads[1]['source_context'])
        for request in result['requests'].values():
            self.assertTrue(budget(1600)(request)['fits'])
        self.assertEqual(originals, before)

    def test_inconsistent_tokenizer_results_fail_closed(self):
        node, chunks = source(['Battery overheating.'])
        with self.assertRaises(ValueError):
            self.select(node, chunks, lambda request: {
                'input_tokens': 100, 'reserved_output_tokens': 20, 'context_limit': 20, 'fits': True})


if __name__ == '__main__':
    unittest.main()
