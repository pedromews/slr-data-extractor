import json
import unittest
from slr_data_extraction.execution.json_response import WrapperError, single_json_object


class WrapperTests(unittest.TestCase):
    def test_preserve_payload_and_exact_substring(self):
        obj = {'field_name': 'x', 'status': 'extracted', 'values': [
            {'value': 'Text with ```code```, {braces}, [brackets], "quotes" and á', 'evidence_ids': ['chunk-0001-e001']}], 'notes': None}
        raw = json.dumps(obj, ensure_ascii=False, indent=2)
        for template in ('{}', 'Here is the extraction:\n{}\nExplanation follows.',
                         '```json\n{}\n```', 'Before\n```JSON\n{}\n```\nAfter', '```\n{}\n```'):
            with self.subTest(template=template):
                response = template.format(raw)
                result = single_json_object(response, 'stop')
                self.assertEqual(result['json_text'], raw)
                self.assertEqual(result['value'], obj)
                self.assertEqual(response[result['start']:result['end']], raw)

    def test_reject_ambiguous_malformed_or_partial(self):
        bad = ['', 'Only prose', '{} {}', '{}\n```json\n{}\n```', '[{}]',
               '{"outer": {"field_name":"x","values":[]}',
               '{"x":1,}', '{"x":1', '{"x":]}', '{"x":1} }',
               '{"x":1}\n{"unfinished":', '{"x":1,"x":2}', '{"x":NaN}',
               '```json\n{}', '```python\n{}\n```',
               '```json\nprose {}\n```', '```json\n{}\n```\n```text\nmore\n```',
               '{} [1]', 'Example {not JSON}\n{"field_name":"x"}']
        for text in bad:
            with self.subTest(text=text):
                with self.assertRaises(WrapperError):
                    single_json_object(text, 'stop')

    def test_reject_nonstop_even_when_json_looks_complete(self):
        for finish in ('length', 'content_filter', 'tool_calls', None):
            with self.subTest(finish=finish):
                with self.assertRaises(WrapperError):
                    single_json_object('{}', finish)


if __name__ == '__main__':
    unittest.main()
