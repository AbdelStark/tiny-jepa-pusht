# Reading a .jepa v2 controller

A file contains a 128-byte header, one 64-byte entry per tensor and a dense
little-endian payload. The [wire layout](rfcs/RFC-0005-jepa-v2.md#wire-layout)
and [tensor inventory](rfcs/RFC-0005-jepa-v2.md#tensor-inventory) define
every field. No floating-point field or external graph description is needed
for inference.

## Three different digests

| Object | SHA-256 input | Use |
| --- | --- | --- |
| Internal integrity field at byte 16 | bytes 0 through 15 followed by byte 48 through the end | Detect changes without hashing the checksum into itself |
| Registry or bundle file reference | every byte, including the 32-byte integrity field | Compare frozen, evaluated, timed and staged models |
| Plan | 50 signed 16-bit coordinates in little-endian order | Compare actions from identical inputs |

Check the bounded file and dimensions before allocation. Both readers reject
unknown flag bits, nonzero reserved bytes, slack, gaps, overlapping ranges,
invalid names, incompatible shapes and forbidden numeric values, including
a nonzero final unused nibble. A valid checksum provides no authorization.
The canonical smoke fixture is 24,248 bytes. A cleared smoke bit alone
cannot identify a trained model.

## Controller layout

Four stride-two convolutions feed a flattened 4 × 4 map. Each linear or
convolution layer stores weights, biases, per-output-channel multipliers
and a shift. Signed i4 weights pack the first value in the low nibble.
`pred.act` has only a multiplier and shift. The input action grid uses
1/8192 standard deviations. Q16 means and positive deviations convert the
chosen action sequence to environment coordinates.

For the 96-dimensional i8 proposal graph the total is **182,384 bytes**.
The header occupies 128 bytes, 42 directory entries use 2,688 bytes, weights
use 172,976 bytes, biases use 3,272 bytes and requantization uses 3,320
bytes. Compression, training checkpoint size and runtime bytes are separate
quantities. Changing the stored CEM budget changes full-file identity.

## Evidence beside the file

The [registry schema](rfcs/RFC-0011-release-evidence.md#registry) binds
`models/z96_int8.jepa` to its file and byte records, train-only scaler,
student shape, solver, recipe, projection, checkpoint, 36 archives, scale
record, development validation and clean training and export manifests.
The [scale record](rfcs/RFC-0004-integer-export.md#scale-record) includes
the calibration window identity and per-layer ranges and clipping counts.

Keep the registry, settings, split, small receipts, metrics, tasks and
ordered results available offline. The weights of the teacher, raw data,
full labels, projection and training checkpoints stay in private storage
with recorded sizes, digests and regeneration instructions. `make evidence`
verifies the committed chain. `make gate` additionally requires the frozen
policy and all six measurements. See [measurement order](REPRODUCE.md#measurement-order).

## Validation and conversion

Read at most 2 MiB plus a sentinel. Validate the envelope, checked total
length and internal digest, then the solver, dimensions and scaler endpoints.
Inspect every directory field and the exact nonoverlapping payload partition
before decoding. Bound the latent to 192, each convolution width to 128,
predictor width to 512, proposal width to 256 and fan-in to 65,536. Reject
signed weight codes outside [−7,7] or [−127,127]. A reader can accept a
valid directory permutation. Writers always emit encoder, predictor,
optional proposal and finally the two `pred.act` fields. Each ordinary
layer orders `w`, `b`, `mult` and `shift`.

For positive scale ratios use one common shift in 0 through 62 and
nonzero multipliers below 2²⁴. If nearest-even rounding reaches 2²⁴,
decrease the shift once and recompute. Biases and each dequantized action
endpoint must fit signed i32. Test both ±32767 endpoints using widened
arithmetic. A standard deviation rounding to zero is invalid. The exporter
raises `E_NUMERIC` before narrowing invalid constants. `make parity` runs
[negative files](../fixtures/rejections.json) on all three hosts. Expect
`E_LIMIT` for oversize, `E_INTEGRITY` for digest mismatch and `E_FORMAT`
for malformed structure and semantics, including re-digested inputs.

## Native calls

The [C header](../rust/include/jepa_pusht.h) and [ownership rules](rfcs/RFC-0007-runtime-interfaces.md#abi)
are part of the distribution. Supply live aligned non-overlapping outputs,
two 12,288-byte images and an owned handle from `jepa_open`. Retrieve the
latent width d through `jepa_info`. For `jepa_plan` reserve 50 signed
16-bit actions, 50 signed 32-bit Q16 values, `6d` and `d` signed 16-bit
latent coordinates, 64 hash bytes and one signed 64-bit cost. A four-zero
budget selects header settings. Check the return code before reading outputs.
Retrieve `jepa_last_error` on the same thread. Close exactly once after
outstanding calls finish. Free each module allocation with its original
length. Run `make abi` to compile and exercise the distributed interface.
