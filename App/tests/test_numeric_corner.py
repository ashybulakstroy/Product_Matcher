import numpy as np
import pytest

from App.ocr.numeric_roi import crop_numeric_ink


def price_cell():
    image = np.full((139, 102), 245, dtype=np.uint8)
    for x in (48, 60, 72, 88):
        image[61:76, x:x+10] = 20
    image[74:77, 58:60] = 20
    return image


@pytest.mark.parametrize('side', [0, -1])
@pytest.mark.parametrize('start', [0, 129])
def test_isolated_corner_rail_preserves_price_and_decimal(side, start):
    image = price_cell()
    expected, bounds = crop_numeric_ink(image)
    image[start:start+10, side] = 20
    source = image.copy()
    actual, roi = crop_numeric_ink(image)
    assert roi == bounds
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(image, source)


def test_narrow_digit_at_edge_in_price_band_is_kept():
    image = price_cell()
    image[61:76, -1] = 20
    image[:10, -1] = 20
    actual, roi = crop_numeric_ink(image)
    assert roi['offset'][0] + actual.shape[1] == image.shape[1]
    assert np.count_nonzero(actual[:, -1] == 20) == 15
