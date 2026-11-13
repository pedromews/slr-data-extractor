import unittest

from slr_data_extraction.chunking import PageText, build_chunks
from slr_data_extraction.definitions.result_definition import Evidence, ExtractedValue, FieldExtraction


class CoreTests(unittest.TestCase):
    def test_chunking_preserves_text_without_overlap(self):
        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        chunks = build_chunks([PageText(1, text)], max_chars=10, overlap_chars=0)
        self.assertEqual("".join(c.text for c in chunks), text)
        self.assertTrue(all((c.page_start, c.page_end) == (1, 1) for c in chunks))

    def test_chunking_respects_limit_across_pages(self):
        chunks = build_chunks([PageText(1, "abc"), PageText(2, "defghijk")],
                              max_chars=10, overlap_chars=0)
        self.assertTrue(all(len(c.text) <= 10 for c in chunks))
        self.assertEqual("".join(c.text for c in chunks), "abc defghijk")
        self.assertEqual([(c.page_start, c.page_end) for c in chunks], [(1, 2), (2, 2)])

    def test_chunking_overlap_preserves_text(self):
        text = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        chunks = build_chunks([PageText(1, text)], max_chars=10, overlap_chars=3)
        reconstructed = chunks[0].text
        for previous, current in zip(chunks, chunks[1:]):
            self.assertEqual(previous.text[-3:], current.text[:3])
            reconstructed += current.text[3:]
        self.assertEqual(reconstructed, text)
        self.assertTrue(all(len(c.text) <= 10 for c in chunks))

    def test_overlap_preserves_all_contributing_pages(self):
        chunks = build_chunks([PageText(1, "abcdef"), PageText(2, "gh"),
                               PageText(3, "ijklmn")], max_chars=10, overlap_chars=6)
        self.assertEqual((chunks[1].page_start, chunks[1].page_end), (1, 3))
        self.assertIn("ef", chunks[1].text)
        self.assertIn("gh", chunks[1].text)
        self.assertIn("ij", chunks[1].text)

    def test_exact_boundary_does_not_emit_overlap_only_chunk(self):
        chunks = build_chunks([PageText(1, "abcdefghij")], max_chars=10, overlap_chars=3)
        self.assertEqual([c.text for c in chunks], ["abcdefghij"])

    def test_section_boundaries_preserve_text_and_limit_overlap(self):
        pages = [PageText(1, 'abcdefghijKLMNOP', (
            {'start': 0, 'end': 10, 'section': 'I'},
            {'start': 10, 'end': 16, 'section': 'II'})),
            PageText(2, 'QRSTUV', ({'start': 0, 'end': 6, 'section': 'II'},))]
        chunks = build_chunks(pages, max_chars=8, overlap_chars=2)
        reconstructed = {}
        previous = None
        for chunk in chunks:
            if previous and previous.section == chunk.section:
                self.assertEqual(previous.text[-2:], chunk.text[:2])
                reconstructed[chunk.section] += chunk.text[2:]
            else:
                reconstructed[chunk.section] = chunk.text
            for start, end, page in chunk.page_spans:
                self.assertTrue(0 <= start < end <= len(chunk.text))
                self.assertIn(page, [1, 2])
            previous = chunk
        self.assertEqual(reconstructed, {'I': 'abcdefghij', 'II': 'KLMNOP QRSTUV'})
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))
        self.assertTrue(any(c.page_start == 1 and c.page_end == 2 for c in chunks))

    def test_invalid_section_coverage_is_not_silently_dropped(self):
        for spans in [({'start': 1, 'end': 3, 'section': None},),
                      ({'start': 0, 'end': 2, 'section': None},)]:
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                build_chunks([PageText(1, 'abc', spans)], max_chars=10, overlap_chars=0)

    def test_empty_input(self):
        self.assertEqual(build_chunks([], max_chars=100, overlap_chars=10), [])

    def test_bibliography_exclusion_preserves_article_and_appendix_text(self):
        pages = [
            PageText(1, 'Conclusion. References', (
                {'start': 0, 'end': 12, 'section': 'Conclusion'},
                {'start': 12, 'end': 22, 'section': 'VI. References'},
            )),
            PageText(2, 'Citation. Appendix.', (
                {'start': 0, 'end': 10, 'section': 'VI. References'},
                {'start': 10, 'end': 19, 'section': 'Appendix'},
            )),
        ]
        chunks = build_chunks(pages, max_chars=100, overlap_chars=0)
        self.assertEqual([(c.section, c.text) for c in chunks],
                         [('Conclusion', 'Conclusion.'), ('Appendix', 'Appendix.')])

    def test_invalid_chunking_parameters(self):
        for maximum, overlap in [(0, 0), (10, -1), (10, 10)]:
            with self.subTest(maximum=maximum, overlap=overlap):
                with self.assertRaises(ValueError):
                    build_chunks([PageText(1, "abc")], max_chars=maximum, overlap_chars=overlap)

    def test_chunking_is_deterministic_with_unique_ids(self):
        pages = [PageText(1, "abcdefghijklmnopqrstuvwxyz")]
        chunks = build_chunks(pages, max_chars=10, overlap_chars=3)
        self.assertEqual(chunks, build_chunks(pages, max_chars=10, overlap_chars=3))
        self.assertEqual(len({c.chunk_id for c in chunks}), len(chunks))

    def test_absence_and_values_are_mutually_exclusive(self):
        value = ExtractedValue(
            value="gender bias",
            evidence=[Evidence(quote="gender bias", page_start=1, page_end=1, chunk_id="c1")],
        )
        with self.assertRaises(ValueError):
            FieldExtraction(field_name="bias_types", values=[value], status="not_found_in_context")


if __name__ == "__main__":
    unittest.main()
