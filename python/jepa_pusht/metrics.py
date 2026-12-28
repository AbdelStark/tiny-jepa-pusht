from __future__ import annotations

import math

import numpy as np


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
    phat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    margin = (z / denom) * math.sqrt((phat * (1.0 - phat) / n) + z2 / (4.0 * n * n))
    low = max(0.0, center - margin)
    high = min(1.0, center + margin)
    return low, high


def bootstrap_interval(
    outcomes: np.ndarray,
    n_boot: int = 10000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    values = np.asarray(outcomes, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("outcomes must be non-empty")
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        sample = rng.choice(values, size=values.size, replace=True)
        means[i] = float(sample.mean())
    low = float(np.quantile(means, alpha / 2.0))
    high = float(np.quantile(means, 1.0 - alpha / 2.0))
    return low, high


def summarize_success(outcomes: np.ndarray, seed: int = 0) -> dict[str, float]:
    flags = np.asarray(outcomes, dtype=np.int32).reshape(-1)
    n = int(flags.size)
    successes = int(flags.sum())
    rate = successes / n
    wilson_low, wilson_high = wilson_interval(successes, n)
    boot_low, boot_high = bootstrap_interval(flags, seed=seed)
    return {
        "n": float(n),
        "successes": float(successes),
        "success_rate": rate,
        "wilson_low": wilson_low,
        "wilson_high": wilson_high,
        "bootstrap_low": boot_low,
        "bootstrap_high": boot_high,
    }
