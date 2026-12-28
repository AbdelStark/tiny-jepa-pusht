# 11. Baseline and vectors

## Starting point

Observations on 2026-12-28 at source
`897e9d4f41281563e2ec67db4b9305e8845fdb8c`, before specification changes.
These checks support decisions. They confer no release status.

- Python and native packages are 0.2.0. The current [Makefile](../../Makefile)
  and [CLI](../../python/jepa_pusht/cli.py) replace the earlier scripts.
  The shipped graph uses a flattened 4×4 map, 96-D latent and v2 file.
  A README describing smoke v1, a GPU runbook or earlier sweeps is historical.
- The [merged pipeline change](https://github.com/AbdelStark/tiny-jepa-pusht/pull/2)
  identifies the web model as a placeholder. Its smoke flag is clear.
  There is no committed registry, gate policy, measured results directory
  or `report.py` at this revision. CI invokes both gate and report.
- Python presently normalises actions over all demonstrations and trusts
  shard filenames. The proposed student uses train-only statistics and
  checked receipts. Old checkpoints cannot silently change scalers.
- The current web parity test checks six hashes after rendering poses.
  Native tests already compare latent arrays. The [expanded suite](07-testing-strategy.md#golden-cases)
  separates raw frames from rendering.

## Environment

In a disposable checkout, `make lint`, `make test-rust native` (six native
tests) and `make parity` (six plans) passed. Under Python 3.12.16, frozen
installation succeeded. The suite passed 39 tests and failed seven setups
on a missing `imageio.v3` import. Supplying it exposed missing
`shapely.geometry`. With both, 46 tests passed. The [default-branch
job](https://github.com/AbdelStark/tiny-jepa-pusht/actions/runs/52255942034)
instead failed earlier while building `pygame` on 3.14 without `sdl-config`.

```sh
make native
cd python
uv sync --frozen --python 3.12
uv run --frozen --with imageio==2.37.2 --with shapely==2.1.2 pytest -q
uv run --frozen jepa-pusht data
uv run --frozen --with imageio==2.37.2 --with shapely==2.1.2 jepa-pusht eval no-op --tasks dev
```

Only the last two commands require the large research inputs. The pinned
weights were 72,290,721 bytes and loaded strictly. Encoding the first two
rendered frames returned finite `f32[2,192]`. A single-task teacher smoke
checked the adapter only. No student training or student accuracy result
is implied.

## Input fingerprints

With the [pinned files](../rfcs/RFC-0001-inputs-and-tasks.md#pins) and
`numpy==2.5.5`, 18,685 episodes occupy 2,336,736 rows from 185 source
demonstrations. Train/dev/test have 15,857/909/1,919 episodes. 44 of 50
official tasks use train demonstrations. The test selection spans 19
demos. The existing 50 demo IDs equal the seed-0 permutation prefix of
the test selection. Verify using [the sampling algorithm](../rfcs/RFC-0001-inputs-and-tasks.md#task-order)
and compact integer JSON, without whitespace or trailing LF.

| Logical object | SHA-256 |
| --- | --- |
| Sorted-key object of sorted `train`, `dev`, `test` demo ID lists | `d8ba86923ee32b8b89592b7170b4014084c0088594f2aa5e970d73a3d9abfeba` |
| Official ordered pairs | `66e0916cf0e1bdba0dac7433d71ce8bde371c4794413ff86dd0078cc76b73ed7` |
| Dev ordered pairs | `331bd440cbcb1c76be7029eb972bdee8bab9165a4eed32d4a0a9713a52abd503` |
| Test ordered pairs | `9ed437309b949332c13a53d73d8b953bcb03e690f56afc5ca78ee22f367ba7f9` |

```python
from hashlib import sha256
import json
import numpy as np
from jepa_pusht.data import ExpertData

data = ExpertData("../work/expert")
def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

split = {s: getattr(data, s + "_demos").tolist() for s in ("train", "dev", "test")}
print(digest(split))
for t in (data.official_episodes(), data.split_episodes("dev", 200),
          data.split_episodes("test", 500)):
    print(t.name, digest(np.column_stack((t.episode, t.start)).tolist()))
    print("train overlap", np.isin(data.demo[t.episode], data.train_demos).sum())
```

## Protocol compatibility

A [parallel experiment](https://github.com/AbdelStark/tiny-jepa-pusht/commit/05a43d2ebf055803c62d81d9aeaf22801de73266)
uses a permutation prefix instead of sorted sample indices. At seed 42 this gives
`b99c1248bb719437b455a581f2e8401abe3e90a5dc4e20793667c82b8f991e9f`
for 200 dev pairs and
`04a7a2f97c5ead558afa2e9b5123e17605156bba40b1112e9ee623d08a1c5c58`
for 500 test pairs. These are negative fixtures for `pusht-rendered-v1`.
Matching names, counts or source revisions do not establish pairing.
Do not mix that run's augmented shards, label settings, results or demo
selection into this baseline. If adopted later, preserve the experiment
with separate settings and a distinct task protocol. Reuse its report
code where compatible, enforcing full pair identity before comparison.

## Control floor

Two independent invocations of the no-op dev command produced the same
successes, at zero-based task indices 155 and 175 only. Both used the above
dev fingerprint, 50-step budget, CPU, `stable-worldmodel==0.1.1`,
`pymunk==7.4.0`, `pygame==2.6.1`, `torch==2.16.0` and the environment
above. `wilson_interval(2,200)` gives [0.00274666, 0.03572176].
Rounding the upper endpoint up to a whole percentage point yields 0.04.
Freeze this policy before candidate evaluation. At 500 tasks 28 successes
give a lower endpoint of 0.039026 and 29 give 0.040684. The paired
zero-action condition is additional. These counts describe the chosen
engineering floor, with no independence assumption for a scientific claim.

## Integer vector

Use 12,288 zero bytes as observation and 12,288 bytes of value 255 as goal,
seed 0, and the stored budget. All three engines agreed on the following
action hashes, action arrays and costs. The second row identifies historical
bytes even if the demo is later updated.

| File and full SHA-256 | Bytes | Cost | Action SHA-256 |
| --- | ---: | ---: | --- |
| `fixtures/random.jepa` `5a829366ebffebed6eab01b47fc7a4cc0c8511173eb29f63dae1cb474beac08b` | 24,248 | 117440352 | `6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717` |
| `web/model.jepa` `4984bbdf4b42c5907dd1e89ccfc99d3ebdbf761e24b6cab594e180da06aedf31` | 182,384 | 46053085946 | `cfd3c6fcda440b6786d98b1b35fea0f44acbdbac492dd8aa3ddeca55ed00f830` |

The smoke vector packs the following coordinates into 100 little-endian bytes.

```text
699 4433 131 -4877 169 3211 -2203 1908 4623 9262
-2708 6979 1442 1083 -7129 100 -2487 1861 -2349 868
3655 -179 -1266 749 -6922 3001 -11276 -3285 4395 2371
5365 6863 1754 -5228 1084 74 5613 -5545 1823 3789
1607 10871 -2233 -4513 -1342 11935 1026 -13431 5827 1821
```

## Timing probe

For the second row, 3 warmups and 20 calls per host using
[the timing boundaries](08-performance-budget.md#measurement) on arm64,
16 logical CPUs, 48 GiB RAM, kernel 25.6.0. The native release build
(compiler 1.99.1) through Python 3.12.16 measured 134.70 ms median and
137.10 ms p95. The committed 107,005-byte module
`b58db706a65b53220328329783d33d5c2536e31bb0d7dec02c01ab7f134c5bd1`
in Node 24.22.1 measured 394.28 ms median and 406.23 ms p95 with
2,359,296 bytes of linear memory after the run. The two processes overlapped.
This is a sizing probe on a placeholder. Formal release measurements require
isolated runs, complete samples and the qualified control.
