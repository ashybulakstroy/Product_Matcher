"""Regression checks for horizontal fold selection on CPU."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App/grid"))
import printed_fold_repair as folds
from printed_rule_grid import Rule


class SelectiveFoldTests(unittest.TestCase):
    def setUp(self):
        self.gray = np.full((150, 400), 255, np.uint8)
        self.rails = [Rule(1, np.array([0,149]), np.array([x,x]), 0,149)
                      for x in (10,60,250,320,390)]
        self.rows = [self.line([20,20,20]), self.line([65,85,65]), self.line([120]*3)]

    def line(self, ys):
        return Rule(0, np.array([10,200,390]), np.array(ys), 10,390,.5)

    def run_fold(self):
        return folds.selective_fold(self.gray, self.gray.shape, self.rows, self.rails)

    def test_straight_sloping_line(self):
        self.rows[1] = self.line([50,70,90])
        with patch.object(folds, "_trace_ridge") as trace:
            self.assertIs(self.run_fold()[0], self.rows)
            trace.assert_not_called()

    def test_no_printed_evidence(self):
        self.assertIs(self.run_fold()[0], self.rows)

    def test_jitter_and_crossing_rejected(self):
        for y in (86,130):
            with patch.object(folds, "_trace_ridge", return_value=(self.line([65,y,65]), .4)):
                self.assertIs(self.run_fold()[0], self.rows)

    def test_only_bent_row_changes(self):
        better = self.line([65,92,65])
        with patch.object(folds, "_trace_ridge", return_value=(better,.4)):
            rows, audit = self.run_fold()
        self.assertEqual(audit["attempted"], [1])
        self.assertIs(rows[1], better)
        self.assertIs(rows[0], self.rows[0])
        self.assertIs(rows[2], self.rows[2])


if __name__ == "__main__":
    unittest.main()
