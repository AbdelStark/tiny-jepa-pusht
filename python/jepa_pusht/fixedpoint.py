"""Vectorized integer primitives. `rust/src/fixedpoint.rs` is the deployed twin."""

from __future__ import annotations

import math

import numpy as np

from jepa_pusht.spec import ACT_MAX, ACTION_LIMIT


def sat_i16(value: np.ndarray) -> np.ndarray:
    return np.clip(value, -ACT_MAX - 1, ACT_MAX)


def sat_action(value: np.ndarray) -> np.ndarray:
    return np.clip(value, -ACTION_LIMIT, ACTION_LIMIT)


def round_shift(value: np.ndarray, shift: int) -> np.ndarray:
    """Right shift rounding to nearest, ties away from zero."""
    value = np.asarray(value, dtype=np.int64)
    if shift == 0:
        return value
    magnitude = (np.abs(value) + (1 << (shift - 1))) >> shift
    return np.where(value >= 0, magnitude, -magnitude)


def requantize(acc: np.ndarray, mult: np.ndarray | int, shift: int) -> np.ndarray:
    return sat_i16(round_shift(np.asarray(acc, dtype=np.int64) * mult, shift))


def round_div(num: np.ndarray, den: int) -> np.ndarray:
    """Division rounding to nearest, ties away from zero."""
    num = np.asarray(num, dtype=np.int64)
    magnitude = (np.abs(num) + den // 2) // den
    return np.where(num >= 0, magnitude, -magnitude)


def isqrt(value: np.ndarray) -> np.ndarray:
    flat = np.asarray(value, dtype=np.int64)
    return np.array([math.isqrt(max(int(v), 0)) for v in flat.ravel()]).reshape(flat.shape)
