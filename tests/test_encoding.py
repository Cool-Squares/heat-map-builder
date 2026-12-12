"""The 8-bit temperature encoding used by the web tiles: 0 = no data, 1..255 = MIN_C + (value - 1) * STEP_C."""

import numpy as np

from heat_map_builder.grid import MIN_C, STEP_C, decode, encode

TOP_C = MIN_C + 254 * STEP_C  # warmest temperature that still fits (value 255)


def test_round_trip_within_half_a_step():
    celsius = np.linspace(MIN_C, TOP_C, 5001, dtype=np.float32)
    assert np.abs(decode(encode(celsius)) - celsius).max() <= STEP_C / 2


def test_nan_is_zero_and_zero_is_nan():
    assert encode(np.array([np.nan], dtype=np.float32))[0] == 0
    assert np.isnan(decode(np.array([0], dtype=np.uint8))[0])


def test_below_range_clips_to_one_not_no_data():
    np.testing.assert_array_equal(
        encode(np.array([MIN_C - 0.2, MIN_C - 40], dtype=np.float32)), [1, 1]
    )


def test_above_range_clips_to_255():
    np.testing.assert_array_equal(
        encode(np.array([TOP_C + 0.2, TOP_C + 40], dtype=np.float32)), [255, 255]
    )


def test_dtypes():
    assert encode(np.array([20.0], dtype=np.float32)).dtype == np.uint8
    assert decode(np.array([81], dtype=np.uint8)).dtype == np.float32
