"""xorshift64* and the fixed-point Gaussian approximation used by CEM."""

from __future__ import annotations

import numpy as np

from jepa_pusht.fixedpoint import round_div

_MASK = (1 << 64) - 1
_FALLBACK_SEED = 0x9E3779B97F4A7C15
_MUL = 0x2545F4914F6CDD1D


class XorShift64Star:
    def __init__(self, seed: int) -> None:
        self.state = (seed & _MASK) or _FALLBACK_SEED

    def next_u64(self) -> int:
        x = self.state
        x ^= x >> 12
        x ^= (x << 25) & _MASK
        x ^= x >> 27
        self.state = x
        return (x * _MUL) & _MASK

    def irwin_hall(self, count: int) -> np.ndarray:
        """``count`` centred sums of twelve u16 lanes, three u64 draws each."""
        out = np.empty(count, dtype=np.int64)
        for i in range(count):
            total = 0
            for _ in range(3):
                v = self.next_u64()
                total += (v & 0xFFFF) + ((v >> 16) & 0xFFFF) + ((v >> 32) & 0xFFFF) + (v >> 48)
            out[i] = total - 6 * 65535
        return out

    def gaussian(self, std: np.ndarray) -> np.ndarray:
        return round_div(std * self.irwin_hall(len(std)), 65536)
