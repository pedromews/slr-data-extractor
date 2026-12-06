"""Review and consolidate saved A1/A8 values without repeating extraction."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
from pathlib import Path
import shutil
import time

import httpx
from openai import OpenAI

from slr_data_extraction.cleanup import (original_node, review_request, validate_review,
    group_request, apply_groups, consolidate_field)
from slr_data_extraction.execution.audit import write_json
from slr_data_extraction.execution.cli import code_hash
from slr_data_extraction.execution.response import separate_content
from slr_data_extraction.execution.json_response import single_json_object, PARSER_VERSION
from slr_data_extraction.definitions.schema_definition import fingerprint, load_schema
from run_experiment import verify_server
from run_pilot_matrix import token_budget

ROOT=Path(__file__).resolve().parents[1]


def load(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CallLimit(Exception):pass


class Calls:
    def __init__(self,root,config,http,client,limit=None,*,consecutive_failure_limit=3,allow_extraction_wrappers=False):
        self.root,self.config,self.http,self.client=root,config,http,client
        self.allow_extraction_wrappers=allow_extraction_wrappers
        self.limit,self.new_calls=limit,0
        self.consecutive_failures=0
        self.consecutive_failure_limit=consecutive_failure_limit

    def invoke(self,request,validator,purpose):
        key=hashlib.sha256(json.dumps(request,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
        directory=self.root/'calls'/key
        if directory.exists():
            if load(directory/'request.json')!=request:raise ValueError('Cached request changed')
            if (directory/'status.json').exists():return load(directory/'status.json')
            return {'status':'interrupted','call_id':key,'generation_calls':0,
                    'error':'Previous attempt preserved without retry; delivery unknown'}
        if self.limit is not None and self.new_calls>=self.limit:raise CallLimit()
        directory.mkdir(parents=True)
        write_json(directory/'request.json',request)
        record={'status':'preparing','call_id':key,'purpose':purpose,'generation_calls':0,
                'started_at':datetime.now(timezone.utc).isoformat()}
        write_json(directory/'status.json',record)
        start=time.perf_counter()
        try:
            budget=token_budget(self.http,self.config,request)
            write_json(directory/'token-check.json',budget)
            record['token_check']=budget
            if not budget['fits']:
                record['status']='overflow'
                return record
            record.update(status='running',generation_calls=1)
            write_json(directory/'status.json',record)
            self.new_calls+=1
            raw=self.client.chat.completions.with_raw_response.create(**request)
            (directory/'response.raw.json').write_text(raw.text)
            response=raw.parse()
            choice=response.choices[0]
            record['finish_reason']=choice.finish_reason
            record['usage']=response.usage.model_dump() if response.usage else None
            reasoning,final=separate_content(choice.message.model_dump(),self.config.get('enable_thinking',False))
            (directory/'reasoning.txt').write_text(reasoning)
            (directory/'final.txt').write_text(final)
            if choice.finish_reason!='stop' or choice.message.refusal:
                raise ValueError(f'Incomplete/refused cleanup response: {choice.finish_reason}')
            if self.allow_extraction_wrappers and purpose.startswith('extract:'):
                parsed=single_json_object(final,choice.finish_reason)
                (directory/'json-object.txt').write_text(parsed['json_text'])
                record['response_parse']={'version':PARSER_VERSION,
                    'wrapped':bool((parsed['prefix']+parsed['suffix']).strip()),
                    'start':parsed['start'],'end':parsed['end'],
                    'json_sha256':hashlib.sha256(parsed['json_text'].encode()).hexdigest()}
                data=parsed['value']
            else:
                data=json.loads(final)
            record['decision']=validator(data)
            record['status']='completed'
        except Exception as exc:
            response=getattr(exc,'response',None)
            if response is not None:(directory/'http-error.txt').write_text(response.text)
            record.update(status='failed',error=str(exc))
        finally:
            record['elapsed_seconds']=time.perf_counter()-start
            write_json(directory/'status.json',record)
        self.consecutive_failures=self.consecutive_failures+1 if record['status']=='failed' else 0
        if self.consecutive_failure_limit is not None and self.consecutive_failures>=self.consecutive_failure_limit:
            raise RuntimeError('Three consecutive failed cleanup calls; stopped before spending more generation')
        return record


def prepare(inputs,config_path,target,sizes):
    schema=load_schema(inputs/'schema.json')
    labels=load(inputs/'review-labels.json')
    config=load(config_path)
    if config['model_id']!='Qwen/Qwen3-14B-AWQ' or not config.get('enable_thinking'):
        raise ValueError('Use the retained Qwen thinking profile for these pilots')
    for sid in ('A1','A8'):
        result=load(inputs/f'{sid}-result.json')
        if result['schema_sha256']!=fingerprint(schema.model_dump()):
            raise ValueError('Saved extraction/schema mismatch')
        if [f['field_name'] for f in result['fields']]!=[f.name for f in schema.fields]:
            raise ValueError('Missing or reordered saved fields')
        index=0
        chunks={c['chunk_id']:c for c in load(inputs/f'{sid}-chunks.json')}
        for field in result['fields']:
            for value in field['values']:
                index+=1;identifier=f'{sid}-L{index:04d}';label=labels['items'][identifier]
                if (label['field'],label['value'])!=(field['field_name'],value['value']):
                    raise ValueError('Saved output no longer aligns with recorded judgments')
                if any(e['chunk_id'] not in chunks for e in value['evidence']):
                    raise ValueError('Saved evidence references unknown chunk')
    target.mkdir(parents=True,exist_ok=False)
    shutil.copytree(inputs,target/'inputs')
    shutil.copyfile(config_path,target/'config.json')
    shutil.copytree(ROOT/'src',target/'snapshot/src',ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT/'scripts',target/'snapshot/scripts',ignore=shutil.ignore_patterns('__pycache__'))
    state={'status':'prepared','created_at':datetime.now(timezone.utc).isoformat(),
           'source_sha256':code_hash(),'runner_sha256':digest(__file__),
           'group_sizes':sizes,'cross_rounds':2,'candidate_neighbors':3,
           'studies':['A1','A8'],'input_values':len(labels['items']),
           'policy':'No extraction, no retries or JSON repair; uncertain/failed reviews retain the original item',
           'identity':{str(p.relative_to(target)):digest(p) for p in [target/'config.json',*sorted((target/'inputs').glob('*.json'))]}}
    write_json(target/'manifest.json',state)
    return state


def source_fields(root):
    output={}
    for sid in ('A1','A8'):
        index=0;output[sid]={}
        for field in load(root/'inputs'/f'{sid}-result.json')['fields']:
            nodes=[]
            for value in field['values']:
                index+=1;nodes.append(original_node(f'{sid}-L{index:04d}',value))
            output[sid][field['field_name']]=nodes
    return output


def diagnostics(nodes,baseline,labels):
    originals={k for n in baseline for k in n['source_ids']}
    retained={k for n in nodes for k in n['source_ids']}
    removed=originals-retained
    by_class=Counter(labels['items'][k]['correctness'] for k in removed)
    links={tuple(sorted((k,v))) for k in originals for v in labels['items'][k]['duplicate_ids'] if v in originals and v!=k}
    available={pair for pair in links if set(pair)<=retained}
    grouped={pair for pair in available if any(set(pair)<=set(n['source_ids']) for n in nodes)}
    refs_strict={r for k in retained if labels['items'][k]['correctness']=='correto' for r in labels['items'][k]['reference_ids']}
    refs_partial={r for k in retained if labels['items'][k]['correctness'] in ('correto','parcialmente correto') for r in labels['items'][k]['reference_ids']}
    alerts=[]
    for node in nodes:
        for a,b in itertools.combinations(node['source_ids'],2):
            la,lb=labels['items'][a],labels['items'][b]
            if (la['correctness']=='correto' and lb['correctness']=='correto' and
                la['reference_ids'] and lb['reference_ids'] and
                not set(la['reference_ids'])&set(lb['reference_ids']) and tuple(sorted((a,b))) not in links):
                alerts.append({'output_id':node['id'],'value':node['value'],'source_ids':[a,b]})
    return {'input_values':len(baseline),'output_values':len(nodes),'retained_original_ids':sorted(retained),
            'removed_original_ids':sorted(removed),'removals_by_recorded_judgment':dict(by_class),
            'reviewed_overlap_links_total':len(links),'overlap_links_with_both_sources_retained':len(available),
            'overlap_links_co_grouped':len(grouped),'overlap_links_not_co_grouped':[list(p) for p in sorted(available-grouped)],
            'reference_ids_with_retained_correct_source':sorted(refs_strict),
            'reference_ids_with_retained_correct_or_partial_source':sorted(refs_partial),
            'possible_distinct_value_merges':alerts,
            'limitation':'Source-ID retention and co-grouping are audit proxies, not semantic correctness or final precision/recall. Canonical values and suspected merges require inspection.'}


def execute(root,state,calls):
    fields=source_fields(root)
    definitions={f['name']:f for f in load(root/'inputs/schema.json')['fields']}
    labels=load(root/'inputs/review-labels.json')
    reviews={};used=set()
    for sid,article in fields.items():
        chunks={c['chunk_id']:c for c in load(root/'inputs'/f'{sid}-chunks.json')}
        for name,nodes in article.items():
            for node in nodes:
                req,allowed=review_request(calls.config,definitions[name],node,chunks)
                outcome=calls.invoke(req,lambda d:validate_review(d,allowed),'review')
                used.add(outcome['call_id'])
                decision=outcome['decision'] if outcome['status']=='completed' else {
                    'decision':'uncertain','basis':'insufficient_context','passage_ids':[],
                    'reason':f"Review unavailable: {outcome['status']}"}
                reviews[node['id']]={'call_id':outcome['call_id'],'status':outcome['status'],**decision}
                write_json(root/'review-ledger.json',reviews)
                print('Review',node['id'],outcome['status'],decision['decision'],flush=True)
    variants={'baseline':fields,'reviewer-only':{sid:{name:[n for n in nodes if reviews[n['id']]['decision']!='remove']
               for name,nodes in article.items()} for sid,article in fields.items()}}
    events={}
    for size in state['group_sizes']:
        for reviewed in (False,True):
            variant=f'{"reviewer-and-" if reviewed else ""}consolidation-{size}'
            variants[variant]={};events[variant]={}
            source=variants['reviewer-only'] if reviewed else fields
            for sid,article in source.items():
                variants[variant][sid]={};events[variant][sid]={}
                for name,nodes in article.items():
                    def invoke(packet):
                        req,aliases=group_request(calls.config,definitions[name],packet)
                        def validate(d):
                            apply_groups(d,aliases)
                            return d
                        outcome=calls.invoke(req,validate,'consolidation')
                        used.add(outcome['call_id'])
                        return outcome
                    result,ledger=consolidate_field(nodes,size,invoke,cross_rounds=state['cross_rounds'])
                    variants[variant][sid][name]=result;events[variant][sid][name]=ledger
                    directory=root/'variants'/variant/sid;directory.mkdir(parents=True,exist_ok=True)
                    write_json(directory/f'{name}.json',{'nodes':result,'events':ledger})
                    print('Consolidation',variant,sid,name,len(nodes),'->',len(result),flush=True)
    comparison={}
    for variant,articles in variants.items():
        comparison[variant]={}
        for sid,article in articles.items():
            directory=root/'variants'/variant/sid;directory.mkdir(parents=True,exist_ok=True)
            write_json(directory/'values.json',article)
            flat=[n for nodes in article.values() for n in nodes]
            baseline=[n for nodes in fields[sid].values() for n in nodes]
            comparison[variant][sid]=diagnostics(flat,baseline,labels)
            variant_calls=set()
            if variant.startswith('reviewer'):
                variant_calls.update(reviews[n['id']]['call_id'] for n in baseline)
            for evs in events.get(variant,{}).get(sid,{}).values():variant_calls.update(e['call_id'] for e in evs)
            comparison[variant][sid]['call_ids']=sorted(variant_calls)
    write_json(root/'comparison.json',comparison)
    audit=[]
    for variant,articles in variants.items():
        if variant in {'baseline','reviewer-only'}:continue
        for sid,article in articles.items():
            for field,nodes in article.items():
                for node in nodes:
                    original_values=[labels['items'][k]['value'] for k in node['source_ids']]
                    if len(node['source_ids'])>1 or node['value'] not in original_values:
                        audit.append({'variant':variant,'article':sid,'field':field,'output':node,
                                      'originals':[labels['items'][k] for k in node['source_ids']]})
    write_json(root/'groups-for-inspection.json',audit)
    records=[load(p) for p in (root/'calls').glob('*/status.json')]
    state['calls_by_status']=dict(Counter(r['status'] for r in records))
    state['generation_calls']=sum(r['generation_calls'] for r in records)
    state['usage_totals']={k:sum((r.get('usage') or {}).get(k,0) for r in records) for k in ('prompt_tokens','completion_tokens','total_tokens')}
    state['status']='completed_with_errors' if any(r['status']!='completed' for r in records) else 'completed'
    state['finished_at']=datetime.now(timezone.utc).isoformat()
    write_json(root/'manifest.json',state)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path)
    p.add_argument('--config',type=Path,default=Path('config/models/qwen3-14b-awq-final.json'))
    p.add_argument('--run-dir',type=Path,required=True)
    p.add_argument('--server-log-dir',type=Path)
    p.add_argument('--group-sizes',type=int,nargs='+',default=[10,25])
    p.add_argument('--prepare-only',action='store_true',help='Freeze input files without any network or generation')
    p.add_argument('--resume',action='store_true')
    p.add_argument('--max-new-calls',type=int,help='Stop after this many new model calls; cached calls are reused')
    args=p.parse_args()
    if not args.resume and args.inputs is None:p.error('--inputs required for preparation')
    if any(n<2 for n in args.group_sizes) or len(set(args.group_sizes))!=len(args.group_sizes):p.error('Distinct group sizes >=2 required')
    if args.max_new_calls is not None and args.max_new_calls<1:p.error('--max-new-calls must be positive')
    if not args.prepare_only and args.server_log_dir is None:p.error('--server-log-dir required for generation')
    state=load(args.run_dir/'manifest.json') if args.resume else prepare(args.inputs,args.config,args.run_dir,args.group_sizes)
    if state['source_sha256']!=code_hash() or state['runner_sha256']!=digest(__file__):raise ValueError('Code changed; prepare a new cleanup run')
    for name,expected in state['identity'].items():
        if digest(args.run_dir/name)!=expected:raise ValueError(f'Frozen input changed: {name}')
    if args.prepare_only:
        print('Prepared',state['input_values'],'saved values; no model or server requests.')
        return
    with (args.run_dir/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=load(args.run_dir/'config.json')
        state['server']=verify_server(config,args.server_log_dir)
        state['status']='running';write_json(args.run_dir/'manifest.json',state)
        try:
            with httpx.Client(timeout=60,trust_env=False) as http,OpenAI(base_url=config['base_url'],api_key='EMPTY',timeout=600,max_retries=0) as client:
                execute(args.run_dir,state,Calls(args.run_dir,config,http,client,args.max_new_calls))
        except CallLimit:
            state['status']='stopped_at_call_limit';write_json(args.run_dir/'manifest.json',state)
            print('Call limit reached; saved calls will be reused on resume.',flush=True)
        except BaseException as exc:
            state.update(status='interrupted_or_failed',error=str(exc));write_json(args.run_dir/'manifest.json',state)
            raise
    print('Cleanup pilots:',state['status'],args.run_dir,flush=True)


if __name__=='__main__':main()
