import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from slr_data_extraction.pilots import PilotPipeline, PILOT_PROMPT, SYSTEM_PROMPT, apply_merge, source_items, merge_request
from slr_data_extraction.definitions.result_definition import FieldExtraction

ROOT = Path(__file__).resolve().parents[1]
# Import the standalone runner using the same sibling-script path as its CLI.
import sys
sys.path.insert(0, str(ROOT/'scripts'))
import run_pilot_matrix as runner


def item(identifier, value, quote='Gender bias.', page=1):
    return {'id': identifier, 'value': value, 'evidence': [{'quote': quote, 'page_start': page,
            'page_end': page, 'section': 'Results', 'chunk_id': 'chunk-0001'}]}


class PilotTests(unittest.TestCase):
    def test_only_system_paragraph_changes(self):
        config = json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        old = PilotPipeline(ROOT/'config/gender_and_beyond_schema.json', config)
        new = PilotPipeline(ROOT/'config/gender_and_beyond_schema.json', dict(config, pilot_new_prompt=True))
        article = {'pages': [{'page': 1, 'text': 'Gender bias.', 'sections': []}]}
        _, a = old.prepare(article); _, b = new.prepare(article)
        self.assertEqual(a[0]['request']['messages'][0]['content'], SYSTEM_PROMPT)
        self.assertEqual(b[0]['request']['messages'][0]['content'], PILOT_PROMPT)
        for x,y in zip(a,b):
            ra=json.loads(json.dumps(x['request'])); rb=json.loads(json.dumps(y['request']))
            ra['messages'][0]['content']=rb['messages'][0]['content']
            self.assertEqual(ra, rb)

    def test_raw_occurrences_with_same_wording_stay_separate(self):
        values=[item('unused', 'Male predominance', quote='GPT-4 produced mostly men.'),
                item('unused', 'Male predominance', quote='Copilot produced mostly men.')]
        results=[(n,FieldExtraction(field_name='manifestations',status='extracted',
                  values=[{k:v for k,v in value.items() if k!='id'}])) for n,value in enumerate(values,1)]
        records=source_items(results)
        self.assertEqual([r['id'] for r in records],['b0001-v0001','b0002-v0001'])
        self.assertNotEqual(records[0]['evidence'],records[1]['evidence'])

    def test_equivalent_groups_keep_original_evidence_and_mapping(self):
        items=[item('a','Gender bias'),item('b','Gender-based bias',quote='A gender disparity.',page=2)]
        field,mapping=apply_merge('bias_types',items,{'groups':[{'value':'Gender bias','source_ids':['a','b'],'reason':'Equivalent category'}]})
        self.assertEqual(len(field.values),1)
        self.assertEqual([e.quote for e in field.values[0].evidence],['Gender bias.','A gender disparity.'])
        self.assertEqual(mapping[0]['source_ids'],['a','b'])

    def test_grouped_input_can_contribute_to_two_concepts_without_losing_a_source(self):
        items=[item('a','Gender'),item('b','Gender and racial bias')]
        field,mapping=apply_merge('bias_types',items,{'groups':[
            {'value':'Gender bias','source_ids':['a','b'],'reason':'Repeated gender component'},
            {'value':'Racial bias','source_ids':['b'],'reason':'Additional component'}]})
        self.assertEqual([v.value for v in field.values],['Gender bias','Racial bias'])
        self.assertEqual(len(mapping),2)

    def test_merge_request_deduplicates_passages_without_dropping_metadata(self):
        from types import SimpleNamespace
        config=json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        a,b=item('a','Gender'),item('b','Gender-based bias')
        req=merge_request(config,SimpleNamespace(name='bias_types',definition='Bias categories'),[a,b])
        payload=json.loads(req['messages'][1]['content'])
        self.assertEqual(len(payload['evidence_catalog']),1)
        self.assertEqual(payload['evidence_catalog']['e0001'],a['evidence'][0])
        self.assertEqual(payload['items'][0]['evidence_ids'],payload['items'][1]['evidence_ids'])

    def test_invalid_merge_never_silently_drops_or_invents_items(self):
        items=[item('a','Gender'),item('b','Race')]
        for groups in ([{'value':'Gender','source_ids':['a'],'reason':'Only gender'}],
                       [{'value':'Other','source_ids':['a','b','c'],'reason':'Unknown'}],
                       [{'value':'Other','source_ids':['a','a','b'],'reason':'Repeated'}]):
            with self.subTest(groups=groups),self.assertRaises(ValueError):
                apply_merge('bias_types',items,{'groups':groups})

    def test_incomplete_field_skips_model_and_preserves_failure(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'merge'
            status=runner.merge_field(target,{},SimpleNamespace(name='bias_types'),[],False,None,None)
            self.assertEqual(status['status'],'failed')
            self.assertEqual(status['generation_calls'],0)
            again=runner.merge_field(target,{},None,None,True,None,None)
            self.assertEqual(again,status)

    def test_overflow_never_sends_merge_request(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        config=json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        value=item('unused','Gender')
        results=[(1,FieldExtraction(field_name='bias_types',status='extracted',values=[{k:v for k,v in value.items() if k!='id'}]))]
        field=SimpleNamespace(name='bias_types',definition='Bias categories')
        client=Mock()
        with tempfile.TemporaryDirectory() as tmp,patch.object(runner,'token_budget',return_value={'fits':False}):
            status=runner.merge_field(Path(tmp)/'merge',config,field,results,True,None,client)
            self.assertEqual(status['generation_calls'],0)
            client.chat.completions.with_raw_response.create.assert_not_called()

    def test_matrix_uses_four_extractions_for_six_paired_pilots(self):
        self.assertEqual(len(runner.SETUPS),4)
        self.assertEqual(runner.VARIANTS['2-merge'][0],runner.VARIANTS['baseline'][0])
        self.assertEqual(runner.VARIANTS['4-new-prompt-merge'][0],runner.VARIANTS['1-new-prompt'][0])
        self.assertEqual(runner.VARIANTS['6-all'][0],runner.VARIANTS['5-new-prompt-larger'][0])

    def test_paired_outputs_and_resume_do_not_regenerate_completed_calls(self):
        from slr_data_extraction.execution.audit import write_json
        config=json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
        schema=json.loads((ROOT/'config/gender_and_beyond_schema.json').read_text())
        schema['fields']=schema['fields'][:1]
        article={'study_id':'A1','title':'Test article','pages':[{'page':1,'text':'Gender bias.','sections':[]}]}
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            write_json(root/'schema.json',schema)
            inputs=root/'inputs'/'A1';inputs.mkdir(parents=True)
            write_json(inputs/'article.json',article)
            state={'studies':['A1'],'fields':{}}
            for setup,(new,size) in runner.SETUPS.items():
                p=PilotPipeline(root/'schema.json',dict(config,pilot_new_prompt=new))
                chunks,_=p.prepare(article)
                dest=root/'prepared'/'A1'/setup;dest.mkdir(parents=True)
                write_json(dest/'batches.json',[[chunks[0].chunk_id]])
                write_json(dest/'bias_types.batch-001.json',p._request(p.review.fields[0],chunks,article['pages']))
            value=item('unused','Gender bias')
            result=FieldExtraction(field_name='bias_types',status='extracted',values=[{k:v for k,v in value.items() if k!='id'}])
            def extract(pipeline,items,pages,audit):
                with audit.field(0,'bias_types') as record:record.validated(result.model_dump())
                return [result]
            def merge(dest,config,field,results,complete,http,client):
                if dest.exists():return runner.load(dest/'status.json')
                dest.mkdir(parents=True)
                write_json(dest/'field-result.json',result.model_dump())
                status={'status':'completed','generation_calls':1}
                write_json(dest/'status.json',status)
                return status
            with patch.object(PilotPipeline,'extract',autospec=True,side_effect=extract) as calls,patch.object(runner,'merge_field',side_effect=merge):
                runner.execute(root,state,config,None,None)
                self.assertEqual(calls.call_count,4)
                runner.execute(root,state,config,None,None)
                self.assertEqual(calls.call_count,4)
            comparison=runner.load(root/'comparison.json')
            self.assertEqual(len(comparison),7)
            self.assertTrue(all(v['A1']['status']=='completed' for v in comparison.values()))
            self.assertTrue(all(v['A1']['value_count']==1 for v in comparison.values()))


if __name__=='__main__':unittest.main()
