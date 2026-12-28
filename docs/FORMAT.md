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
