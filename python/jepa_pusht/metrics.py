"""Task-level counts and descriptive comparisons. Tasks can share demonstrations."""

from __future__ import annotations

import math
from statistics import median
from typing import Any, TypedDict

import numpy as np
from numpy.typing import NDArray

from jepa_pusht.errors import fail
from jepa_pusht.provenance import HASH, digest


class ResultRecord(dict[str, Any]):
    """Carry the ordered companion rows in memory without duplicating them in JSON."""

    def __init__(self, record: dict[str, Any], pairs: list[list[int]]):
        super().__init__(record)
        self.pairs = pairs


class Comparison(TypedDict):
    only_a: int
    only_b: int
    p_exact: float


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if (
        type(n) is not int
        or type(successes) is not int
        or n <= 0
        or not 0 <= successes <= n
        or not math.isfinite(z)
        or z <= 0
    ):
        fail("E_INPUT", "counts")
    p, z2 = successes / n, z * z
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    margin = z / (1 + z2 / n) * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _binary(outcomes: np.ndarray) -> NDArray[np.bool_]:
    values = np.asarray(outcomes)
    if (
        values.ndim != 1
        or not values.size
        or values.dtype.kind not in "biu"
        or not np.all((values == 0) | (values == 1))
    ):
        fail("E_EVAL", "outcomes")
    return values.astype(bool, copy=False)


def summarize(outcomes: np.ndarray) -> dict[str, Any]:
    values = _binary(outcomes)
    n, k = len(values), int(values.sum())
    low, high = wilson_interval(k, n)
    return {"n": n, "successes": k, "success_rate": k / n, "wilson_95": [low, high]}


def bits(value: object, n: int) -> NDArray[np.bool_]:
    if (
        type(n) is not int
        or n < 1
        or not isinstance(value, str)
        or len(value) != n
        or set(value) - {"0", "1"}
    ):
        fail("E_EVAL", "outcomes")
    return np.asarray(np.frombuffer(value.encode("ascii"), dtype=np.uint8) == 49, dtype=bool)


def by_demo(ids: list[int], outcomes: NDArray[np.bool_]) -> list[dict[str, int]]:
    if len(ids) != len(outcomes) or not all(type(i) is int and 0 <= i < 2**63 for i in ids):
        fail("E_EVAL", "demos")
    groups: dict[int, dict[str, int]] = {}
    for demo, outcome in zip(ids, outcomes, strict=True):
        group = groups.setdefault(demo, {"demo": demo, "n": 0, "successes": 0})
        group["n"] += 1
        group["successes"] += int(outcome)
    return [groups[i] for i in sorted(groups)]


def timings(unit: str, sizes: list[int], durations: list[float]) -> dict[str, Any]:
    if (
        unit not in ("plan", "batch")
        or not durations
        or len(sizes) != len(durations)
        or not all(type(v) is float and math.isfinite(v) and v >= 0 for v in durations)
        or not all(type(x) is int and x > 0 for x in sizes)
    ):
        fail("E_EVAL", "timing")
    count = len(durations)
    return {
        "unit": unit,
        "count": count,
        "p50_ms": median(durations),
        "p95_ms": sorted(durations)[math.ceil(0.95 * count) - 1],
        "sizes": sizes,
        "durations_ms": durations,
    }


def _comparison(a: np.ndarray, b: np.ndarray) -> Comparison:
    a, b = _binary(a), _binary(b)
    if a.shape != b.shape:
        fail("E_EVAL", "pairing")
    only_a, only_b = int((a & ~b).sum()), int((b & ~a).sum())
    n = only_a + only_b
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return Comparison(only_a=only_a, only_b=only_b, p_exact=min(1.0, 2 * tail))


def mcnemar_exact(a: np.ndarray, b: np.ndarray) -> float:
    return _comparison(a, b)["p_exact"]


def paired(a: ResultRecord, b: ResultRecord) -> Comparison:
    keys = ("protocol", "tasks", "n", "pairs_sha256", "split_sha256")
    if (
        not isinstance(a, ResultRecord)
        or not isinstance(b, ResultRecord)
        or any(k not in a or a[k] != b.get(k) for k in keys)
        or not isinstance(a["split_sha256"], str)
        or not HASH.fullmatch(a["split_sha256"])
        or not a["protocol"]
        or not a["tasks"]
        or a.pairs != b.pairs
        or len(a.pairs) != a["n"]
        or not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(type(x) is int and x >= 0 for x in pair)
            for pair in a.pairs
        )
        or len({tuple(pair) for pair in a.pairs}) != a["n"]
        or any(digest(row.pairs) != row["pairs_sha256"] for row in (a, b))
    ):
        fail("E_EVAL", "pairing")
    return _comparison(bits(a.get("outcomes"), a["n"]), bits(b.get("outcomes"), b["n"]))
