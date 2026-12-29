import cv2
import numpy as np
import pytest

from App.grid.printed_rule_grid import Rule, recover_curved_tail


@pytest.mark.parametrize("width,expected", [(300, 5), (170, 4), (0, 4)])
def test_curved_tail_requires_ink_across_all_columns(width, expected):
    gray = np.full((260, 320), 240, np.uint8)
    xs = np.arange(10, 311)
    bend = ((xs - 160) / 40)**2
    for y in (155, 220):
        points = np.column_stack((xs, np.rint(y + bend))).astype(np.int32)
        if width:
            cv2.polylines(gray, [points[:width]], False, 20, 1)
    rails = [Rule(1, np.array([10, 240]), np.array([x, x]), 10,
                  round(220 + bend[x-10])) for x in (10, 50, 190, 250, 310)]
    rows = [Rule(0, xs, np.full_like(xs, y), 10, 310, .2 if y == 210 else .9)
            for y in (10, 50, 90, 210)]
    result = recover_curved_tail(gray, gray.shape, rows, rails)
    assert len(result) == expected
    if expected == 5:
        for rule, y in zip(result[-2:], (155, 220)):
            assert np.max(np.abs(rule.at(xs) - y - bend)) < 2
    else:
        assert result is rows
