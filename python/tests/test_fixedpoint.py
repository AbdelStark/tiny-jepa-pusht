from jepa_pusht.fixedpoint import isqrt, requantize, round_div, round_shift, sat_i16
from jepa_pusht.prng import XorShift64Star


def test_round_shift_ties_away_from_zero() -> None:
    assert round_shift(3, 1) == 2
    assert round_shift(-3, 1) == -2
    assert round_shift(1, 1) == 1
    assert round_shift(-1, 1) == -1


def test_requantize_saturates() -> None:
    assert requantize(1_000_000, 1_000_000, 0) == 32767
    assert requantize(-1_000_000, 1_000_000, 0) == -32768
    assert sat_i16(40000) == 32767


def test_round_div_and_isqrt() -> None:
    assert round_div(5, 2) == 3
    assert round_div(-5, 2) == -3
    assert isqrt(0) == 0
    assert isqrt(15) == 3
    assert isqrt(16) == 4


def test_prng_deterministic() -> None:
    a = XorShift64Star(42)
    b = XorShift64Star(42)
    seq_a = [a.next_u64() for _ in range(8)]
    seq_b = [b.next_u64() for _ in range(8)]
    assert seq_a == seq_b
    assert XorShift64Star(0).next_u64() == XorShift64Star(0).next_u64()
