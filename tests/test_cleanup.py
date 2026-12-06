import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

from slr_data_extraction.cleanup import (original_node,review_request,validate_review,group_request,
    apply_groups,consolidate_field,pair_key)
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_cleanup_pilots as runner


def node(key,text):
    return original_node(key,{'value':text,'evidence':[{'quote':'Gender bias.', 'page_start':1,
        'page_end':1,'chunk_id':'chunk-0001','section':'Results'}]})


class CleanupTests(unittest.TestCase):
    def setUp(self):
        self.config=json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        self.field={'name':'bias_types','definition':'Bias categories, including proposed risks.'}

    def test_review_receives_source_but_never_review_labels_or_original_reasoning(self):
        n=node('A1-L0001','Gender bias');n['correctness']='SECRET_LABEL';n['notes']='SECRET_JUSTIFICATION'
        chunks={'chunk-0001':{'text':'The study found gender bias.','section':'Results'}}
        req,allowed=review_request(self.config,self.field,n,chunks)
        text=json.dumps(req)
        self.assertNotIn('SECRET',text)
        self.assertIn('The study found gender bias.',text)
        self.assertEqual(allowed,{'P01'})
        self.assertEqual(req['max_tokens'],4096)
        self.assertTrue(req['extra_body']['chat_template_kwargs']['enable_thinking'])

    def test_reviewer_cannot_remove_partial_or_weakly_supported_candidates(self):
        for basis in ['partially_correct','weak_evidence','insufficient_context','no_clear_error']:
            with self.subTest(basis=basis),self.assertRaises(ValueError):
                validate_review({'decision':'remove','basis':basis,'passage_ids':['P01'],'reason':'Unclear'}, {'P01'})
        for basis in ['partially_correct','weak_evidence','insufficient_context']:
            self.assertEqual(validate_review({'decision':'uncertain','basis':basis,'passage_ids':[],
                'reason':'Preserve the item'}, {'P01'})['decision'],'uncertain')

    def test_removal_requires_valid_source_ids(self):
        for ids in [[],['UNKNOWN']]:
            with self.assertRaises(ValueError):validate_review({'decision':'remove','basis':'outside_field',
                'passage_ids':ids,'reason':'Outside scope'}, {'P01'})

    def test_candidate_aliases_are_separate_from_evidence_identifiers(self):
        req,aliases=group_request(self.config,self.field,[node('a','Gender'),node('b','Gender bias')])
        p=json.loads(req['messages'][1]['content'])
        self.assertEqual(list(aliases),['I01','I02'])
        self.assertEqual(p['output_schema']['$defs']['Group']['properties']['item_ids']['items']['enum'],['I01','I02'])
        self.assertNotIn('evidence_catalog',p)
        with self.assertRaises(ValueError):apply_groups({'groups':[{'value':'Gender','item_ids':['e0001'],'reason':'Wrong ID'}]},aliases)

    def test_singleton_rewrite_is_ignored(self):
        a=node('a','Male predominance in GPT-4')
        out,_=apply_groups({'groups':[{'value':'Male predominance in Copilot','item_ids':['I01'],'reason':'Rewrite'}]},{'I01':a})
        self.assertEqual(out,[a])

    def test_component_overlap_preserves_additional_concept(self):
        a,b=node('a','Gender'),node('b','Gender and racial bias')
        out,ledger=apply_groups({'groups':[
            {'value':'Gender bias','item_ids':['I01','I02'],'reason':'Shared gender component'},
            {'value':'Racial bias','item_ids':['I02'],'reason':'Additional race component'}]}, {'I01':a,'I02':b})
        self.assertEqual([n['value'] for n in out],['Gender bias','Racial bias'])
        self.assertEqual([n['source_ids'] for n in out],[['a','b'],['b']])
        self.assertEqual(out[0]['evidence'],a['evidence'])

    def test_failed_consolidation_preserves_every_original(self):
        nodes=[node(str(i),f'Finding {i}') for i in range(7)]
        out,events=consolidate_field(nodes,3,lambda packet:{'status':'failed','call_id':'test','error':'Bad JSON'})
        self.assertEqual({n['id'] for n in out},{n['id'] for n in nodes})
        self.assertTrue(events)

    def test_overflow_splits_packets_without_losing_or_truncating_evidence(self):
        nodes=[node(str(i),f'Finding {i}') for i in range(8)];sizes=[]
        def invoke(packet):
            sizes.append(len(packet))
            if len(packet)>2:return {'status':'overflow','call_id':str(sizes)}
            return {'status':'completed','call_id':str(sizes),'decision':{'groups':[
                {'value':n['value'],'item_ids':[f'I{i:02d}'],'reason':'Distinct'} for i,n in enumerate(packet,1)]}}
        out,events=consolidate_field(nodes,8,invoke)
        self.assertIn(8,sizes);self.assertIn(2,sizes)
        self.assertEqual({n['id'] for n in out},{n['id'] for n in nodes})
        self.assertTrue(all(n['evidence']==nodes[0]['evidence'] for n in out))

    def test_cross_rounds_examine_pairs_outside_initial_packets(self):
        nodes=[node(k,k) for k in ['a','b','c','d']];tested=[]
        def invoke(packet):
            tested.extend(pair_key(a,b) for a,b in itertools.combinations(packet,2))
            return {'status':'completed','call_id':str(len(tested)),'decision':{'groups':[
                {'value':n['value'],'item_ids':[f'I{i:02d}'],'reason':'Distinct'} for i,n in enumerate(packet,1)]}}
        consolidate_field(nodes,2,invoke,cross_rounds=2)
        self.assertEqual(len(set(tested)),6)

    def test_overlap_does_not_trigger_transitive_merge(self):
        nodes=[node('a','Gender'),node('b','Gender and racial bias'),node('c','Racial bias')]
        def invoke(packet):
            return {'status':'completed','call_id':'case','decision':{'groups':[
                {'value':n['value'],'item_ids':[f'I{i:02d}'],'reason':'No full equivalence'} for i,n in enumerate(packet,1)]}}
        out,_=consolidate_field(nodes,3,invoke)
        self.assertEqual(len(out),3)

    def test_calls_cache_prevents_repeat_generation_and_budget_blocks_overflow(self):
        req={'model':'test','messages':[],'max_tokens':10}
        with tempfile.TemporaryDirectory() as tmp:
            calls=runner.Calls(Path(tmp),self.config,None,Mock())
            with patch.object(runner,'token_budget',return_value={'fits':False}):
                first=calls.invoke(req,lambda x:x,'review')
                second=calls.invoke(req,lambda x:x,'review')
            self.assertEqual(first['status'],'overflow');self.assertEqual(second['call_id'],first['call_id'])
            calls.client.chat.completions.with_raw_response.create.assert_not_called()

    def test_full_corpus_records_consecutive_failures_without_pilot_stop(self):
        from types import SimpleNamespace
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(refusal=None, model_dump=lambda: {'content': '{}'}))], usage=None)
        client = Mock()
        client.chat.completions.with_raw_response.create.return_value.text = '{}'
        client.chat.completions.with_raw_response.create.return_value.parse.return_value = response
        def reject(data):
            raise ValueError('Invalid response shape')
        for stop_limit in (3, None):
            with self.subTest(stop_limit=stop_limit), tempfile.TemporaryDirectory() as tmp:
                calls = runner.Calls(Path(tmp), dict(self.config, enable_thinking=False), None, client,
                                     consecutive_failure_limit=stop_limit)
                with patch.object(runner, 'token_budget', return_value={'fits': True}):
                    for index in range(5):
                        request = {'model': 'test', 'messages': [{'role': 'user', 'content': str(index)}], 'max_tokens': 10}
                        if stop_limit == 3 and index == 2:
                            with self.assertRaisesRegex(RuntimeError, 'consecutive'):
                                calls.invoke(request, reject, 'review')
                            break
                        self.assertEqual(calls.invoke(request, reject, 'review')['status'], 'failed')
                self.assertEqual(len(list(Path(tmp).glob('calls/*/status.json'))), 3 if stop_limit == 3 else 5)

    def test_extraction_wrapper_parser_preserves_payload_and_rejects_bad_ids(self):
        from types import SimpleNamespace
        from slr_data_extraction.chunking.evidence_segments import resolve_selection
        final = 'Here is the extraction:\n```json\n' + json.dumps({
            'field_name': 'bias_types', 'status': 'extracted', 'values': [
                {'value': 'Gender bias', 'evidence_ids': ['chunk-0001-e001']}]}) + '\n```\nExplanation.'
        response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='stop',
            message=SimpleNamespace(refusal=None, model_dump=lambda: {'content': final}))], usage=None)
        client = Mock()
        client.chat.completions.with_raw_response.create.return_value.text = '{}'
        client.chat.completions.with_raw_response.create.return_value.parse.return_value = response
        catalog = {'chunk-0001-e001': {'quote': 'Gender bias.', 'page_start': 1, 'page_end': 1,
                                    'chunk_id': 'chunk-0001', 'section': None}}
        request = {'model': 'test', 'messages': [], 'max_tokens': 100}
        for allowed, purpose, expected in [(True, 'extract:A1:bias_types:1', 'completed'),
                                           (False, 'extract:A1:bias_types:1', 'failed'),
                                           (True, 'review:A1-item', 'failed')]:
            with self.subTest(allowed=allowed, purpose=purpose), tempfile.TemporaryDirectory() as tmp:
                calls = runner.Calls(Path(tmp), dict(self.config, enable_thinking=False), None, client,
                                     allow_extraction_wrappers=allowed)
                with patch.object(runner, 'token_budget', return_value={'fits': True}):
                    outcome = calls.invoke(request, lambda data: resolve_selection(json.dumps(data), catalog).model_dump(), purpose)
                self.assertEqual(outcome['status'], expected)
                self.assertEqual((Path(tmp)/'calls'/outcome['call_id']/'final.txt').read_text(), final)
                if expected == 'completed':
                    self.assertTrue(outcome['response_parse']['wrapped'])
                    self.assertEqual(outcome['decision']['values'][0]['value'], 'Gender bias')
        with tempfile.TemporaryDirectory() as tmp:
            calls = runner.Calls(Path(tmp), dict(self.config, enable_thinking=False), None, client,
                                 allow_extraction_wrappers=True)
            with patch.object(runner, 'token_budget', return_value={'fits': True}):
                outcome = calls.invoke(request, lambda data: resolve_selection(json.dumps(data), {}), 'extract:A1:bias_types:1')
            self.assertEqual(outcome['status'], 'failed')
            self.assertIn('Unknown or unselected evidence ID', outcome['error'])

    def test_diagnostics_separate_source_coverage_from_semantic_scores(self):
        nodes=[node('a','Gender'),node('b','Race')]
        labels={'items':{'a':{'correctness':'correto','reference_ids':['H1'],'duplicate_ids':[]},
                         'b':{'correctness':'incorreto','reference_ids':[],'duplicate_ids':[]}}}
        result=runner.diagnostics(nodes[:1],nodes,labels)
        self.assertEqual(result['removals_by_recorded_judgment'],{'incorreto':1})
        self.assertEqual(result['reference_ids_with_retained_correct_source'],['H1'])
        self.assertNotIn('precision',result)

    def test_full_runner_writes_all_paired_views_without_extraction(self):
        from slr_data_extraction.execution.audit import write_json
        class FakeCalls:
            config=self.config
            def invoke(self,req,validator,purpose):
                payload=json.loads(req['messages'][1]['content'])
                if purpose=='review':
                    decision={'decision':'retain','basis':'no_clear_error','passage_ids':['P01'],'reason':'Keep'}
                else:
                    decision={'groups':[{'value':v['value'],'item_ids':[v['item_id']],'reason':'Distinct'}
                                        for v in payload['candidates']]}
                return {'status':'completed','call_id':str(abs(hash(json.dumps(req,sort_keys=True)))),
                        'decision':validator(decision),'generation_calls':0}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);inputs=root/'inputs';inputs.mkdir()
            write_json(inputs/'schema.json',{'fields':[self.field]})
            labels={'items':{}}
            for sid in ['A1','A8']:
                nodes=[node(f'{sid}-L0001','Gender'),node(f'{sid}-L0002','Race')]
                values=[{'value':n['value'],'evidence':n['evidence']} for n in nodes]
                write_json(inputs/f'{sid}-result.json',{'fields':[{'field_name':'bias_types','values':values}]})
                write_json(inputs/f'{sid}-chunks.json',[{'chunk_id':'chunk-0001','text':'Gender and race.'}])
                for n in nodes:labels['items'][n['id']]={'correctness':'correto','reference_ids':[],
                    'duplicate_ids':[],'value':n['value']}
            write_json(inputs/'review-labels.json',labels)
            state={'group_sizes':[2,3],'cross_rounds':2}
            runner.execute(root,state,FakeCalls())
            result=runner.load(root/'comparison.json')
            self.assertEqual(len(result),6)
            self.assertEqual(state['generation_calls'],0)
            self.assertEqual(state['status'],'completed')
            self.assertTrue(all(record['output_values']==2 for variant in result.values() for record in variant.values()))


if __name__=='__main__':unittest.main()
