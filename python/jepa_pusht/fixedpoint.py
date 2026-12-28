"""Vectorized integer primitives. `rust/src/fixedpoint.rs` is the deployed twin."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.errors import fail
from jepa_pusht.spec import ACT_MAX, ACTION_LIMIT, MAX_SHIFT, MULT_BITS

Wide = NDArray[np.int64]


def sat_i16(value: Wide) -> Wide:
    return np.clip(value, -ACT_MAX - 1, ACT_MAX)


def sat_action(value: Wide) -> Wide:
    return np.clip(value, -ACTION_LIMIT, ACTION_LIMIT)


def round_shift(value: Wide, shift: int) -> Wide:
    """Right shift rounding to nearest, ties away from zero."""
    value = np.asarray(value, dtype=np.int64)
    if type(shift) is not int or not 0 <= shift <= MAX_SHIFT:
        fail("E_INPUT", "shift")
    if shift == 0:
        return value
    magnitude = ((np.abs(value).astype(np.uint64) + (1 << (shift - 1))) >> shift).astype(np.int64)
    return np.where(value >= 0, magnitude, -magnitude)


def requantize(acc: Wide, mult: Wide | int, shift: int) -> Wide:
    return sat_i16(round_shift(np.asarray(acc, dtype=np.int64) * mult, shift))


def round_div(num: Wide, den: int) -> Wide:
    """Division rounding to nearest, ties away from zero."""
    num = np.asarray(num, dtype=np.int64)
    if type(den) is not int or not 1 <= den < 2**63:
        fail("E_INPUT", "denominator")
    if den == 1:
        return num
    magnitude = ((np.abs(num).astype(np.uint64) + den // 2) // den).astype(np.int64)
    return np.where(num >= 0, magnitude, -magnitude)


def isqrt(value: Wide) -> Wide:
    flat = np.asarray(value, dtype=np.int64)
    return np.array([math.isqrt(max(int(v), 0)) for v in flat.ravel()]).reshape(flat.shape)


def fixed_multipliers(real: NDArray[np.float64]) -> tuple[NDArray[np.int32], int]:
    """Approximate each ``real[i]`` by ``mult[i] / 2**shift`` with mult < 2**MULT_BITS."""
    if (
        not isinstance(real, np.ndarray)
        or real.dtype != np.float64
        or real.ndim != 1
        or real.size == 0
    ):
        fail("E_INPUT", "ratio")
    if not np.all(np.isfinite(real)) or np.any(real <= 0) or real.max() >= 1 << MULT_BITS:
        fail("E_NUMERIC", "ratio")
    shift = MULT_BITS - 1 - math.floor(math.log2(real.max()))
    shift = min(max(shift, 0), MAX_SHIFT)
    mult = np.rint(real * 2.0**shift)
    if mult.max() == 1 << MULT_BITS:
        shift -= 1
        mult = np.rint(real * 2.0**shift)
    if (
        shift < 0
        or np.any(mult < 1)
        or mult.max() >= 1 << MULT_BITS
        or np.any(np.abs(mult / 2.0**shift - real) > 2.0 ** (-shift - 1) + np.spacing(real))
    ):
        fail("E_NUMERIC", "multiplier")
    return mult.astype(np.int32), shift
