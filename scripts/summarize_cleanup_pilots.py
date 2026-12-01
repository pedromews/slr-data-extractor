"""Export complete cleanup branches and diagnose partial runs; never generate."""
import argparse,json
from pathlib import Path
from run_cleanup_pilots import source_fields,diagnostics
from slr_data_extraction.definitions.result_definition import ArticleExtraction
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--run-dir',type=Path,required=True)
r=parser.parse_args().run_dir
labels=json.loads((r/'inputs/review-labels.json').read_text());ledger=json.loads((r/'review-ledger.json').read_text());base=source_fields(r);schema=json.loads((r/'inputs/schema.json').read_text());names=[f['name'] for f in schema['fields']]
records=[json.loads(p.read_text()) for p in (r/'calls').glob('*/status.json')]
if not records and (r/'execution-summary.json').exists():records=json.loads((r/'execution-summary.json').read_text())['calls']
calls={d['call_id']:d for d in records}
sizes=json.loads((r/'manifest.json').read_text()).get('group_sizes',[10,25])
variants=['baseline','reviewer-only']+[name for size in sizes for name in [f'consolidation-{size}',f'reviewer-and-consolidation-{size}']]
comparison={}
for variant in variants:
 comparison[variant]={}
 for sid in ['A1','A8']:
  callids=set();fields={}
  if variant=='baseline':fields=base[sid]
  elif variant=='reviewer-only':fields={name:[n for n in ns if ledger[n['id']]['decision']!='remove'] for name,ns in base[sid].items()}
  else:
   for name in names:
    path=r/'variants'/variant/sid/(name+'.json')
    if path.exists():
     d=json.loads(path.read_text());fields[name]=d['nodes'];callids.update(e['call_id'] for e in d['events'])
  if variant.startswith('reviewer'):callids.update(ledger[n['id']]['call_id'] for ns in base[sid].values() for n in ns)
  missing=[n for n in names if n not in fields];record={'status':'incomplete' if missing else 'completed','missing_fields':missing,'completed_fields':len(fields),'call_ids':sorted(callids),'failed_model_calls':sum(calls[k]['status']=='failed' for k in callids)}
  if not missing:
   nodes=[n for name in names for n in fields[name]];originals=[n for ns in base[sid].values() for n in ns]
   record.update(diagnostics(nodes,originals,labels));dest=r/'variants'/variant/sid;dest.mkdir(parents=True,exist_ok=True)
   (dest/'values.json').write_text(json.dumps(fields,ensure_ascii=False,indent=2)+'\n')
   result=json.loads((r/'inputs'/f'{sid}-result.json').read_text())
   if variant!='baseline':
    for f in result['fields']:
     f['values']=[{'value':n['value'],'evidence':n['evidence']} for n in fields[f['field_name']]];f['status']='extracted' if f['values'] else 'not_found_in_context';f['notes']=None
   ArticleExtraction.model_validate(result)
   (dest/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
  comparison[variant][sid]=record
(r/'comparison.json').write_text(json.dumps(comparison,ensure_ascii=False,indent=2)+'\n')
for v,a in comparison.items():print(v,[(sid,d.get('output_values'),d['status'],d['completed_fields'],d['failed_model_calls'],d.get('overlap_links_co_grouped'),d.get('overlap_links_with_both_sources_retained')) for sid,d in a.items()])
