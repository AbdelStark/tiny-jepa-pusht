# jepa-pusht

The Python package supplies the pinned data pipeline, teacher supervision,
projection, student training, integer export, reference planner, native
bindings and closed-loop evaluation for Tiny JEPA for Push-T.

Use Python 3.11 through 3.13. The reference checkout selects 3.12.16.
Run `make setup-core native` at the repository root and `uv run --frozen jepa-pusht --help`
in `python/`. The [raw-frame example](../docs/spec/02-public-api.md#minimal-replay)
checks the 24,248-byte synthetic fixture. It needs no research inputs.

For an installed wheel set `JEPA_NATIVE_LIB` to the absolute path of the
verified shared library supplied separately for your platform. Use
`jepa_pusht.format.load` to read a complete v2 file and close
`jepa_pusht.native.NativeModel` with a context manager. Plan inputs are
64 × 64 RGB byte arrays and an unsigned 64-bit seed. Each of the 50
integer coordinates is in 1/8192 training standard deviations.

Pipeline commands require a source checkout. `--work` before a command
selects private storage. Use the [runbook](../docs/REPRODUCE.md) for
training and measurement order and the [specification](../SPEC.md) for
compatibility, failure codes and versioned records. Fixture agreement alone
establishes no controller success rate.

For the v1.1 controller load [z96_motion.jepa](../models/z96_motion.jepa).
The [motion study](../docs/REPRODUCE.md#motion-student) adds checkout
commands to compare the exported bytes, forecasts and ordered outcomes.
The base recipe below still creates the original checkpoints. The planner
ABI, image shape and integer action units are unchanged.

## Public calls and failures

Use `make types` to check [the public call signatures](../docs/spec/02-public-api.md#python),
the native return tuple and the record readers. For `d` latent coordinates,
both planners return `i16[d]` encodings. The reference rollout takes
`i16[n,50]` with `1 ≤ n ≤ 1024` and returns `i16[n,6,d]`. The native
rollout takes one `i16[50]` plan and returns `i16[6,d]`. The initial state
is at index zero. Check the original dtype before passing non-contiguous
inputs. The wrappers copy matching arrays as needed and own their outputs.

```python
from jepa_pusht.format import load
from jepa_pusht.native import NativeModel
import numpy as np

image = np.zeros((64, 64, 3), dtype=np.uint8)
with NativeModel(load("../fixtures/random.jepa")) as planner:
    plan, pairs = planner.plan(image, np.full_like(image, 255), 0)
    assert pairs.shape == (25, 2)
    assert np.array_equal(planner.rollout(plan.imagined[0], plan.actions), plan.imagined)
```

An installed caller must select a trusted absolute regular library file.
Validation raises `Invalid`, a `ValueError`. Acquisition or file failure
raises `FileFailure`, an `OSError`. Execution errors derive from `RuntimeError`.
Use `StageError.code` and `.field` for programmatic handling. CLI
statuses are 0 for success or help, 2 for usage, 1 for an operation failure
and 130 for handled interruption. See [the catalogue](../docs/spec/04-error-model.md#failure-catalogue).

## Stage inputs

The [command list](../docs/spec/02-public-api.md#commands) gives exact argument
forms. Run `uv run --frozen jepa-pusht data` from `python/` after provisioning.
The default storage is `../work/` there. Names match `[a-z][a-z0-9_]{0,47}`,
excluding `teacher` and `gate`. The no-op and teacher controls are explicit
evaluation systems. A short evaluation such as
`uv run --frozen jepa-pusht eval no-op --tasks dev --n 3 --label trial`
writes `work/diagnostics/dev/no-op-trial.json` under the checkout. The default
student evaluation uses the header solver, five action blocks, seed 42 and
four workers on all 50 official tasks. Reruns require fresh diagnostic labels.

State columns store agent x and y, block origin x and y in pixels, angle
in radians and agent x and y velocities. Each action holds two environment
coordinates. Use nonterminal rows only, even when the last action is finite.
For a window at episode step 10, read frames at 10, 15, 20, 25, 30 and 35.
The first block flattens x and y pairs for steps 10 through 14. The last
uses steps 30 through 34. Standardize in f64, then store `f32[N,5,10]`.
A later frame can participate in the projection without starting a window.

The teacher loads from pinned bytes on CPU with restricted deserialization
and fixed constructors. Do not select executable code from model metadata.
After acquisition run `uv run --frozen python checks/research_inputs.py` to
verify the input fingerprints, frozen buffers and a finite two-frame result.

## Training contract

The [recipe](configs/z96_int8.toml) selects seed 0, i8, four channel widths
16/32/48/32, latent 96, predictor 192 and proposal 64. Each batch draws
64 windows and 256 extra training frames. Run 16,000 float updates at base
rate 0.002, fold in evaluation mode, then run 1,500 quantization-aware
updates at 0.0002. Initialize a fresh AdamW each phase, clip the global
norm at 1 and apply 0.0001 decay only above rank one. The
[warmup and cosine schedule](../docs/rfcs/RFC-0003-student-training.md#network-and-objective)
uses zero-based phase steps. Reproducibility requires the saved projection,
recorded thread counts, CPU kernels and locked stack. Only the integer
planner promises exact replay across hosts.

Partial shard sets, alternative widths, i4, warm starts, zero QAT and solver
overrides are diagnostic. Self-supervised targets cannot enter the teacher
export registry. The Make targets pass 36 shards explicitly. The direct
label command defaults to all planned shards and direct training consumes
the complete verified prefix.
