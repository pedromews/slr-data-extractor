"""Select source passages for review without editing the saved evidence pool.

Ranking is lexical relevance/diversity, not a judgment of semantic support.
An injected tokenizer check must accept every complete paired request.
"""
from collections import Counter
from copy import deepcopy
import json
import math
import re


POLICY = {'version': 'review-context-v1', 'max_segments': 5,
          'relevance_weight': 0.75, 'context_radii': [None, 256, 64, 0]}
STOPWORDS = frozenset('a an and are as at be been being by for from has have in is it its of on or that the their these this to was were which with'.split())
NEGATIONS = frozenset(('no', 'not', 'never', 'none', 'neither', 'without'))


def words(text):
    return [word for word in re.findall(r'[^\W_]+', text.casefold()) if word not in STOPWORDS]


def cosine(left, right):
    denominator = math.sqrt(sum(x*x for x in left.values()) * sum(x*x for x in right.values()))
    return sum(value*right.get(key, 0) for key, value in left.items())/denominator if denominator else 0.0


def locate(evidence, chunk):
    """Locate the cited quote verbatim, allowing only whitespace normalization."""
    quote = ' '.join(evidence['quote'].split())
    if not quote:
        raise ValueError('Cannot select blank evidence')
    pattern = r'\s+'.join(re.escape(part) for part in quote.split())
    matches = []
    for match in re.finditer(pattern, chunk['text']):
        spans = chunk.get('page_spans')
        if spans and 'page_start' in evidence and 'page_end' in evidence:
            pages = [page for start, end, page in spans if start < match.end() and end > match.start()]
            if not pages or (pages[0], pages[-1]) != (evidence['page_start'], evidence['page_end']):
                continue
        matches.append((match.start(), match.end()))
    if matches:
        # Older evidence records have no occurrence offset. Keep all compatible
        # occurrences rather than silently choosing one model/condition.
        return matches[0][0], matches[-1][1]
    raise ValueError('Evidence quote/page range not found in its source chunk')


def candidates_for(node, chunks, definition):
    candidates, by_span = [], {}
    for index, evidence in enumerate(node['evidence'], 1):
        chunk_id = evidence['chunk_id']
        if chunk_id not in chunks:
            raise ValueError('Evidence references an unknown source chunk')
        start, end = locate(evidence, chunks[chunk_id])
        key = (chunk_id, start, end)
        if key in by_span:
            by_span[key]['evidence_indices'].append(index)
            continue
        text = chunks[chunk_id]['text']
        # Small neighboring excerpts help rank pronouns and table fragments.
        context = text[max(0, start-128):min(len(text), end+128)]
        counts = Counter(words(evidence['quote']))
        counts.update({key: value*0.25 for key, value in Counter(words(context)).items()})
        item = {'chunk_id': chunk_id, 'start': start, 'end': end,
                'evidence_indices': [index], 'counts': counts,
                'protected': frozenset(word for word in words(evidence['quote'])
                                      if word in NEGATIONS or any(c.isdigit() for c in word))}
        by_span[key] = item
        candidates.append(item)
    frequencies = Counter(term for item in candidates for term in item['counts'])
    idf = {term: 1+math.log((1+len(candidates))/(1+count)) for term, count in frequencies.items()}
    query = Counter({term: count*3 for term, count in Counter(words(node['value'])).items()})
    query.update(words(definition['definition']))
    query.update({term: count*0.5 for term, count in Counter(words(' '.join(definition.get('keywords', [])))).items()})
    query = {term: count*idf[term] for term, count in query.items() if term in idf}
    for item in candidates:
        item['vector'] = {term: count*idf[term] for term, count in item['counts'].items()}
        item['relevance'] = cosine(query, item['vector'])
    # Zero-relevance fragments must not outrank relevant but similar evidence.
    if any(item['relevance'] > 0 for item in candidates):
        candidates = [item for item in candidates if item['relevance'] > 0]
    return candidates


def next_candidate(available, selected, weight):
    def score(item):
        redundancy = max((cosine(item['vector'], other['vector']) *
                          # Negation and numeric qualifiers can change a claim;
                          # do not penalize that difference as repeated evidence.
                          (1.0 if item['protected'] == other['protected'] else 0.0)
                          for other in selected), default=0.0)
        return weight*item['relevance']-(1-weight)*redundancy
    item = max(available, key=lambda item: (score(item), item['relevance'], -item['evidence_indices'][0]))
    return item, score(item)


def source_context(selected, chunks, radius):
    intervals = {}
    for item in selected:
        text = chunks[item['chunk_id']]['text']
        start, end = (0, len(text)) if radius is None else (
            max(0, item['start']-radius), min(len(text), item['end']+radius))
        intervals.setdefault(item['chunk_id'], []).append((start, end))
    passages, locations = [], []
    for chunk_id in sorted(intervals):
        merged = []
        for start, end in sorted(intervals[chunk_id]):
            if merged and start <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((start, end))
        chunk = chunks[chunk_id]
        for start, end in merged:
            passage_id = f'P{len(passages)+1:02d}'
            passages.append({'passage_id': passage_id, 'chunk_id': chunk_id,
                             'section': chunk.get('section'), 'text': chunk['text'][start:end]})
            locations.append({'passage_id': passage_id, 'chunk_id': chunk_id, 'start': start, 'end': end})
    return passages, locations


def restrict_passage_ids(schema, allowed):
    """Update either the flat reviewer schema or nested checklist schemas."""
    if isinstance(schema, dict):
        properties = schema.get('properties', {})
        if 'passage_ids' in properties:
            properties['passage_ids']['items']['enum'] = sorted(allowed)
        for value in schema.values():
            restrict_passage_ids(value, allowed)
    elif isinstance(schema, list):
        for value in schema:
            restrict_passage_ids(value, allowed)


def packed_request(template, passages, total, represented, radius):
    request = deepcopy(template)
    payload = json.loads(request['messages'][1]['content'])
    payload.pop('cited_evidence', None)  # Quotes occur only inside their source excerpts.
    payload['source_context'] = passages
    payload['evidence_selection'] = {
        'total_evidence_entries': total, 'represented_evidence_entries': represented,
        'context_is_limited': represented < total or radius is not None,
        'coverage_note': 'Selected excerpts may omit evidence or context. Missing or partial support in this subset does not establish a contradiction.'}
    allowed = {passage['passage_id'] for passage in passages}
    restrict_passage_ids(payload['output_schema'], allowed)
    request['messages'][1]['content'] = json.dumps(payload, ensure_ascii=False, separators=(',', ':'))
    return request


def select_review_context(templates, definition, node, chunks, check_budget, *, policy=None):
    """Pack up to five source spans, using exact full-request token checks.

    All variants share the same selected context. check_budget receives a complete
    request and must include its reserved output and the server's context limit.
    A blocked result must never be submitted for generation.
    """
    policy = deepcopy(POLICY if policy is None else policy)
    if not templates or not 1 <= policy['max_segments'] <= 5:
        raise ValueError('Use at least one request and at most five evidence segments')
    if not 0 <= policy['relevance_weight'] <= 1 or not policy['context_radii'] or any(
            radius is not None and (not isinstance(radius, int) or radius < 0)
            for radius in policy['context_radii']):
        raise ValueError('Invalid selection policy')
    available = candidates_for(node, chunks, definition)
    selected, attempts, final = [], [], None
    while available and len(selected) < policy['max_segments']:
        item, score = next_candidate(available, selected, policy['relevance_weight'])
        available.remove(item)
        trial = selected+[item]
        represented = len({index for candidate in trial for index in candidate['evidence_indices']})
        accepted = None
        for radius in policy['context_radii']:
            passages, locations = source_context(trial, chunks, radius)
            requests = {name: packed_request(template, passages, len(node['evidence']), represented, radius)
                        for name, template in templates.items()}
            checks = {name: check_budget(request) for name, request in requests.items()}
            for name, check in checks.items():
                if (check['reserved_output_tokens'] != requests[name]['max_tokens'] or
                        check['fits'] != (check['input_tokens']+requests[name]['max_tokens'] <= check['context_limit'])):
                    raise ValueError('Tokenizer returned an inconsistent budget check')
            attempts.append({'evidence_indices': [c['evidence_indices'] for c in trial],
                             'context_radius': radius, 'checks': checks})
            if all(check['fits'] for check in checks.values()):
                accepted = {'requests': requests, 'allowed_passages': {p['passage_id'] for p in passages},
                            'locations': locations, 'context_radius': radius, 'checks': checks}
                break
        if accepted is None:
            break  # Preserve the higher-ranked, already fitting selection.
        item['selection_score'] = score
        selected.append(item)
        final = accepted
    represented = {index for item in selected for index in item['evidence_indices']}
    audit = {'policy': policy, 'total_evidence_entries': len(node['evidence']),
             'selected_source_spans': len(selected), 'represented_evidence_indices': sorted(represented),
             'omitted_evidence_indices': sorted(set(range(1, len(node['evidence'])+1))-represented),
             'selected': [{key: item[key] for key in ('chunk_id', 'start', 'end', 'evidence_indices', 'relevance', 'selection_score')}
                          for item in selected], 'attempts': attempts}
    if final is None:
        audit.update(status='overflow', reason='No source passage fits the complete review request budget.')
        return {'status': 'overflow', 'requests': {}, 'allowed_passages': set(), 'audit': audit}
    audit.update(status='ready', source_context=final['locations'], context_radius=final['context_radius'],
                 token_checks=final['checks'])
    return {'status': 'ready', 'requests': final['requests'], 'allowed_passages': final['allowed_passages'],
            'audit': audit}
