"""Run with python -m unittest scripts.test_boxed_total."""
from decimal import Decimal
import unittest
from unittest.mock import patch

import numpy as np

from App import pipeline


class BoxedTotalTests(unittest.TestCase):
    def test_footer_model_parity(self):
        from App.ocr.thermal_digits import footer_probs, footer_weights
        weights = footer_weights()
        patches = np.random.default_rng(38).random((6,26,20), dtype=np.float32)
        hidden = np.maximum(0, patches.reshape(6,520) @ weights['1.weight'].T + weights['1.bias'])
        logits = hidden @ weights['3.weight'].T + weights['3.bias']
        exp = np.exp(logits - logits.max(axis=1,keepdims=True))
        np.testing.assert_allclose(footer_probs(patches, weights), exp/exp.sum(axis=1,keepdims=True), atol=1e-5)

    def test_thermal_total_uses_only_digits_and_requires_currency(self):
        from App.ocr import thermal_digits
        image = np.full((26, 90, 3), 255, np.uint8)
        for x in (4, 16, 36, 48):
            image[4:20, x:x+7] = 0
        image[17:22, 27:30] = 0
        with patch.object(thermal_digits, 'footer_weights'), patch.object(thermal_digits, 'footer_probs') as predict:
            self.assertIsNone(thermal_digits.read_total(image))
            image[4:10, 65:77] = 0
            image[10:20, 70:72] = 0
            predict.return_value = np.eye(10)[[1,2,3,4]]
            self.assertEqual(thermal_digits.read_total(image)['text'], '12,34')
            self.assertEqual(predict.call_args.args[0].shape, (4,26,20))
            predict.return_value *= .98
            self.assertIsNone(thermal_digits.read_total(image))
            image[17:22, 27:30] = 255
            self.assertIsNone(thermal_digits.read_total(image))
            self.assertEqual(predict.call_count, 2)

    def test_thermal_total_needs_complete_arithmetic(self):
        cells = {(1,'quantity'):dict(text='2'), (1,'price'):dict(text='6,17')}
        self.assertTrue(pipeline._box_matches_cells(cells, 1, '12,34'))
        self.assertFalse(pipeline._box_matches_cells(cells, 1, '12,35'))
        cells[1,'price']['text'] = ''
        self.assertFalse(pipeline._box_matches_cells(cells, 1, '12,34'))

    def test_missing_price_requires_two_confident_optical_readings(self):
        for total, first, text, second, expected, calls in [
            (None, .91, '100,00', .95, True, 1),
            (None, .91, '101', .95, False, 1),
            (None, .91, '100', .89, False, 1),
            (None, .89, '100', .95, False, 0),
            ('101', .91, '100', .95, False, 0),
            ('100', .91, '100', .95, True, 0),
        ]:
            footer = dict(total='100', lines=[dict(text='100', confidence=first)],
                          attempts=[{}], _verification_crop=np.zeros((22, 80), np.uint8))
            with self.subTest(total=total, first=first, text=text, second=second), patch.object(
                    pipeline, 'read_line', return_value=dict(text=text, confidence=second)) as read:
                ok = pipeline._confirm_boxed_total(footer, [dict(line_total=total)], [])
                self.assertEqual((ok, read.call_count), (expected, calls))
                self.assertNotIn('_verification_crop', footer)

    def run_reads(self, row_total, readings):
        deferred = []
        crop = np.zeros((24, 90, 3), dtype=np.uint8)
        with patch.object(pipeline, 'read_line', side_effect=readings) as read:
            best, attempts = pipeline._reread_boxed_total(
                crop, dict(text='100', confidence=.82), Decimal('100'), deferred=deferred)
            before = read.call_count
            footer = dict(total='100', lines=[best], attempts=[dict(reread_attempts=attempts)])
            confirmed = pipeline._confirm_boxed_total(footer, [dict(line_total=row_total)], deferred)
            return confirmed, before, read.call_count, attempts

    def test_first_repeat_and_matching_sum_skip_remaining_variants(self):
        ok, before, calls, _ = self.run_reads('100.00', [dict(text='100', confidence=.86)] * 2)
        self.assertEqual((ok, before, calls), (True, 1, 1))

    def test_missing_or_disagreeing_sum_resumes_once(self):
        for total in (None, '101'):
            ok, before, calls, attempts = self.run_reads(total, [dict(text='100', confidence=.86)] * 9)
            self.assertEqual((ok, before, calls), (False, 1, 9))
            self.assertEqual(len({a['variant'] for a in attempts}), 9)

    def test_reading_must_be_consecutive(self):
        same = dict(text='100', confidence=.88)
        for gap in (None, dict(text='101', confidence=.91)):
            weak = dict(text='100', confidence=.83)
            _, before, calls, _ = self.run_reads('100', [weak, gap, same, same, same])
            self.assertEqual((before, calls), (5, 5))

    def test_first_repeat_disagrees_or_fails(self):
        same = dict(text='100', confidence=.88)
        for gap in (None, dict(text='101', confidence=.98)):
            ok, before, calls, _ = self.run_reads('100', [gap, same, same, same])
            self.assertEqual((ok, before, calls), (True, 4, 4))

    def test_threshold_is_strict(self):
        _, before, calls, _ = self.run_reads('100', [dict(text='100', confidence=.85)] * 9)
        self.assertEqual((before, calls), (9, 9))
