"""Run with python -m unittest scripts.test_quoted_brand."""
import unittest

from App.ocr.text_selective import _quoted_brand, join


class QuotedBrandTests(unittest.TestCase):
    def combine(self, source, english, score=.9):
        return _quoted_brand(dict(text=source, confidence=.85),
                             dict(text=english, confidence=score))

    def test_preserve_description_and_units(self):
        line = self.combine('го. "КпаuР" т.12,5мм', 'ro."Knauf" T.12,5MM')
        self.assertEqual(join(['ГКЛ стена вла-', line['text']]),
                         'ГКЛ стена влаго. "Knauf" т.12,5мм')
        self.assertEqual(line['confidence'], .85)

    def test_missing_closing_quote(self):
        line = self.combine('ГКЛ стена "Кnаиr', ' cteha "Knauf"')
        self.assertEqual(line['text'], 'ГКЛ стена "Knauf"')

    def test_ambiguous_readings(self):
        source = 'ГКЛ "Кnаиr" 12'
        for other in ('"Knauf" 14', '"Knauf" "Extra" 12', '"Knaufx" 12', 'Knauf 12'):
            self.assertIsNone(self.combine(source, other))
        self.assertIsNone(self.combine(source, '"Knauf" 12', .5))
        self.assertIsNone(self.combine('ГКЛ "Кнауф"', '"Knauf"'))
