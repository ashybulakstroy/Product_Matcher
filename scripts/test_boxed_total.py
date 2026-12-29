"""Run with python -m unittest scripts.test_boxed_total."""
from decimal import Decimal
import unittest
from unittest.mock import patch

import numpy as np

from App import pipeline


class BoxedTotalTests(unittest.TestCase):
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

    def test_three_matches_including_original(self):
        ok, before, calls, _ = self.run_reads('100.00', [dict(text='100', confidence=.86)] * 2)
        self.assertEqual((ok, before, calls), (True, 2, 2))

    def test_missing_or_disagreeing_sum_resumes_once(self):
        for total in (None, '101'):
            ok, before, calls, attempts = self.run_reads(total, [dict(text='100', confidence=.86)] * 9)
            self.assertEqual((ok, before, calls), (False, 2, 9))
            self.assertEqual(len({a['variant'] for a in attempts}), 9)

    def test_reading_must_be_consecutive(self):
        same = dict(text='100', confidence=.88)
        for gap in (None, dict(text='101', confidence=.91)):
            _, before, calls, _ = self.run_reads('100', [same, gap, same, same, same])
            self.assertEqual((before, calls), (5, 5))

    def test_threshold_is_strict(self):
        _, before, calls, _ = self.run_reads('100', [dict(text='100', confidence=.85)] * 9)
        self.assertEqual((before, calls), (9, 9))
