"""Read-only execution gate before starting a fresh combined corpus run."""
import argparse
from pathlib import Path

from slr_data_extraction.definitions.result_definition import ArticleExtraction
from run_cleanup_pilots import load


def check_pilot(root, prepared):
    state = load(root/'manifest.json')
    if state['status'] != 'completed':
        raise ValueError(f'Pilot did not complete cleanly: {state["status"]}')
    if load(root/'config.json') != load(prepared/'config.json'):
        raise ValueError('Pilot and corpus model configurations differ')
    if load(root/'schema.json') != load(prepared/'schema.json'):
        raise ValueError('Pilot and corpus schemas differ')
    if load(root/'prompts.json') != load(prepared/'prompts.json'):
        raise ValueError('Pilot and corpus prompts differ')
    fields = [field['name'] for field in load(root/'schema.json')['fields']]
    rows = []
    for sid in ('A1', 'A8'):
        if load(root/'inputs'/f'{sid}-article.json') != load(prepared/'inputs'/f'{sid}-article.json'):
            raise ValueError(f'{sid}: pilot and final source articles differ')
        article = ArticleExtraction.model_validate(load(root/f'{sid}-result.json'))
        if article.study_id != sid or [field.field_name for field in article.fields] != fields:
            raise ValueError('Incomplete or mismatched pilot article export')
        for name in fields:
            report = load(root/'fields'/sid/name/'report.json')
            if (report.get('phase') != 'finished' or not report.get('extraction_complete')
                    or report.get('review_failures', 1) or report.get('consolidation_failures', 1)):
                raise ValueError(f'{sid}/{name}: failed or unfinished stage')
            rows.append({'study': sid, 'field': name, 'extracted': report['values_extracted'],
                         'after_review': report['values_after_review'],
                         'after_consolidation': report['values_after_consolidation']})
    return {'status': 'passed', 'note': 'Execution gate only; no claim of semantic correctness or improved precision/recall.', 'fields': rows}


if __name__ == '__main__':
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--prepared-run', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check_pilot(args.pilot, args.prepared_run), ensure_ascii=False, indent=2))
