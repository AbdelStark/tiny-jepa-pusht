import numpy as np
import pytest

from jepa_pusht.fixedpoint import isqrt, requantize, round_div, round_shift
from jepa_pusht.prng import XorShift64Star
from jepa_pusht.quant import fixed_multipliers
from jepa_pusht.spec import MULT_BITS


def test_rounding_is_symmetric_with_ties_away_from_zero():
    assert round_shift(np.array([3, -3, 1, -1]), 1).tolist() == [2, -2, 1, -1]
    assert round_div(np.array([5, -5, 4]), 2).tolist() == [3, -3, 2]


def test_requantize_saturates_at_the_worst_case_accumulator():
    acc = 2**16 * 32768 * 127 + 2**31
    assert requantize(np.array([acc, -acc]), 2**MULT_BITS - 1, 0).tolist() == [32767, -32768]


def test_isqrt_is_floor():
    values = np.array([0, 1, 3, 4, 15, 16, 2**40 - 1, 2**40])
    assert isqrt(values).tolist() == [0, 1, 1, 2, 3, 4, 2**20 - 1, 2**20]


@pytest.mark.parametrize("scale", [1e-9, 3e-4, 0.5, 1.0, 77.7])
def test_fixed_multipliers_are_accurate_and_bounded(scale):
    real = scale * np.array([1.0, 0.37, 0.011])
    mult, shift = fixed_multipliers(real)
    assert mult.max() < 2**MULT_BITS
    np.testing.assert_allclose(mult / 2.0**shift, real, rtol=1e-4)


def test_prng_noise_is_standard_normal_like():
    noise = XorShift64Star(1).gaussian(np.full(20_000, 8192)) / 8192
    assert abs(noise.mean()) < 0.03 and abs(noise.std() - 1) < 0.03


def test_scalar_oracles_and_seed_vectors():
    from jepa_pusht.fixedpoint import sat_action, sat_i16

    values = np.arange(-512, 513, dtype=np.int64)

    def rounded(a, b):
        return (-1 if a < 0 else 1) * ((abs(int(a)) + b // 2) // b)

    for den in range(1, 65):
        np.testing.assert_array_equal(round_div(values, den), [rounded(x, den) for x in values])
    wide = np.array(
        [-(2**63), -(2**38) * (2**24 - 1), -(2**61), 0, 2**61, (2**38) * (2**24 - 1), 2**63 - 1],
        dtype=np.int64,
    )
    for shift in range(63):
        np.testing.assert_array_equal(
            round_shift(wide, shift), [rounded(x, 2**shift) for x in wide]
        )
    assert sat_action(wide).tolist() == [-32767] * 3 + [0] + [32767] * 3
    assert sat_i16(wide).tolist() == [-32768] * 3 + [0] + [32767] * 3
    rng = XorShift64Star(1)
    assert [rng.next_u64() for _ in range(3)] == [
        0x47E4CE4B896CDD1D,
        0xABCFA6A8E079651D,
        0xB9D10D8FEB731F57,
    ]
    rng = XorShift64Star(1)
    assert rng.gaussian(np.full(3, 8192)).tolist() == [7391, -10227, 9587]
    check = XorShift64Star(1)
    for _ in range(9):
        check.next_u64()
    assert rng.state == check.state


def test_extreme_multipliers_round_once():
    m, s = fixed_multipliers(np.array([1.0 - 2**-26]))
    assert s == 23 and m.tolist() == [2**23]
    m, s = fixed_multipliers(np.array([2**-60]))
    assert s == 62 and m.tolist() == [4]
