import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
import run_combined_corpus as runner
from check_combined_pilot import check_pilot
from slr_data_extraction.pilots import PilotPipeline


class CombinedCorpusTests(unittest.TestCase):
    def test_two_chunk_batches_preserve_order_including_odd_last_chunk(self):
        chunks = [SimpleNamespace(chunk_id=f'c{i}') for i in range(5)]
        self.assertEqual([[c.chunk_id for c in batch] for batch in runner.batch_chunks(chunks)],
                         [['c0','c1'], ['c2','c3'], ['c4']])

    def test_all_ten_articles_complete_every_stage_and_export(self):
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            corpus, target = base/'corpus', base/'run'
            corpus.mkdir()
            config = json.loads((ROOT/'config/models/qwen3-14b-awq-final.json').read_text())
            config_path = base/'config.json'
            config_path.write_text(json.dumps(config))
            schema = {'schema_id':'test', 'schema_version':'1', 'title':'Test review', 'fields':[
                {'name':name,'definition':'Extract relevant concepts.','keywords':['bias']}
                for name in ('bias_types','software_engineering_tasks')]}
            (corpus/'schema.json').write_text(json.dumps(schema))
            pipeline = PilotPipeline(corpus/'schema.json', dict(config,pilot_new_prompt=True))
            for sid in runner.STUDIES:
                article = {'study_id':sid,'title':sid,'pages':[{'page':1,'text':'Evidence.','status':'ok','sections':[]}]}
                chunks = pipeline.prepare(article)[0]
                (corpus/f'{sid}-article.json').write_text(json.dumps(article))
                (corpus/f'{sid}-chunks.json').write_text(json.dumps([runner.asdict(c) for c in chunks]))
            purposes = []
            class FakeCalls:
                def __init__(self, *args): pass
                def invoke(self, request, validator, purpose):
                    purposes.append(purpose)
                    if purpose.startswith('extract:'):
                        name = purpose.split(':')[2]
                        result = {'field_name':name,'status':'extracted','values':[
                            {'value':value,'evidence':[{'quote':'Evidence.','page_start':1,'page_end':1,
                              'section':None,'chunk_id':'chunk-0001'}]} for value in ('Gender bias','Gender-based bias')]}
                    elif purpose.startswith('review:'):
                        result = validator({'decision':'retain','passage_ids':['P01'],'reason':'Supported'})
                    else:
                        result = validator({'groups':[{'value':'Gender bias','item_ids':['I01','I02'],'reason':'Equivalent'}]})
                    return {'status':'completed','call_id':purpose,'decision':result}
            argv = ['run_combined_corpus.py','--corpus',str(corpus),'--run-dir',str(target),
                    '--config',str(config_path),'--server-log-dir',str(base/'server'),'--minutes','1']
            with patch.object(sys,'argv',argv), patch.object(runner,'verify_corpus'), \
                 patch.object(runner,'verify_server',return_value={}), patch.object(runner,'Calls',FakeCalls), patch('builtins.print'):
                runner.main()
            self.assertEqual(json.loads((target/'manifest.json').read_text())['status'],'completed')
            for sid in runner.STUDIES:
                article = json.loads((target/f'{sid}-result.json').read_text())
                self.assertEqual([f['field_name'] for f in article['fields']], ['bias_types','software_engineering_tasks'])
                self.assertEqual([len(f['values']) for f in article['fields']], [1,1])
                for name in ('bias_types','software_engineering_tasks'):
                    self.assertIn(f'extract:{sid}:{name}:1',purposes)
                    self.assertIn(f'consolidate:{sid}:{name}',purposes)
            # A valid export alone must not bypass a failed later-stage request.
            self.assertEqual(check_pilot(target, target)['status'], 'passed')
            report_path = target/'fields/A8/software_engineering_tasks/report.json'
            report = json.loads(report_path.read_text())
            report['review_failures'] = 1
            report_path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, 'failed or unfinished stage'):
                check_pilot(target, target)
            report['review_failures'] = 0
            report_path.write_text(json.dumps(report))
            manifest_path = target/'manifest.json'
            manifest = json.loads(manifest_path.read_text())
            manifest['status'] = 'paused_at_time_limit'
            manifest_path.write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, 'did not complete cleanly'):
                check_pilot(target, target)


if __name__ == '__main__':
    unittest.main()
