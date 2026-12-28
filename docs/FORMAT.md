# The `.jepa` v2 format

One file holds everything the planner needs: architecture, weights, requantization constants,
action statistics and the default planning budget. All values are little-endian. The file has no
floating-point fields.

```
0        128                 128 + 64·n                        end
| header | n directory entries | tensor payload, back to back  |
```

## Header, 128 bytes

| Offset | Type | Field |
| ---: | --- | --- |
| 0 | 4 bytes | magic `JEPA` |
| 4 | u16 | version, 2 |
| 6 | u16 | flags: 1 = int4 weights, 2 = proposal network, 4 = random-weight test fixture |
| 8 | u32 | header size, 128 |
| 12 | u32 | payload size in bytes |
| 16 | 32 bytes | SHA-256 of bytes 0–15 followed by bytes 48–end |
| 48 | u16 × 5 | image size, latent dimension, action dimension, action block, horizon |
| 58 | u16 × 3 | CEM samples, elites, iterations |
| 64 | u64 | default CEM seed |
| 72 | u16 | tensor count *n* |
| 74 | u16 × 2 | initial and minimum CEM standard deviation (1/8192 of a dataset std) |
| 80 | i32 × 2 | action mean, Q16.16, environment units |
| 88 | i32 × 2 | action standard deviation, Q16.16 |
| 96 | 32 bytes | reserved, zero |

## Directory entry, 64 bytes

| Offset | Type | Field |
| ---: | --- | --- |
| 0 | 24 bytes | NUL-terminated name |
| 24 | u8 | rank |
| 25 | u8 | dtype: 0 = i8, 1 = i4, 2 = i32 |
| 26 | u16 × 4 | shape, padded with ones |
| 34 | u32 × 2 | payload offset, byte length |
| 42 | 22 bytes | reserved, zero |

i4 tensors are flattened and packed two per byte, low nibble first.

## Tensors

Layer `L` has `L.w` (weights, output channel first), `L.b` (i32 bias in accumulator units),
`L.mult` (one 24-bit multiplier per output channel) and `L.shift` (one shift).

| Layers | Role |
| --- | --- |
| `enc.conv0` … `enc.conv3`, `enc.fc` | image encoder |
| `pred.act` (`mult`, `shift` only) | rescales actions to the latent scale |
| `pred.fc0` … `pred.fc2` | residual latent predictor |
| `prop.fc0`, `prop.fc1` | proposal network, present when flag 2 is set |

## Validation

Both parsers reject a file on a wrong magic, version, length, digest or tensor size. The Rust
loader also checks every shape against the architecture before running anything.
