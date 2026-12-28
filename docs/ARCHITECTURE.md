# Architecture

## Teacher

LeWorldModel maps a 224×224 RGB frame to a 192-D latent with a ViT-Tiny encoder (patch 14, 12 layers, 3 heads) and a projection MLP. A 6-layer transformer predictor, conditioned on a block of 5 actions (10 values), predicts the next latent. Planning uses CEM with 300 samples, 30 elites, 30 iterations, horizon 5, and a 50-step evaluation budget. The public checkpoint is `quentinll/lewm-pusht`.

## Student

The deployed student is intentionally small and integer-friendly.

| Piece | Default |
| --- | --- |
| Input | 64×64×3, pixels mapped to Q8.8 as `(pixel - 128) << 8` |
| Encoder | 4 stride-2 3×3 convolutions, channels 16/32/48/64, ReLU, global average pool, linear projection |
| Latent | sweep over 16 / 32 / 64; smoke fixture uses 32 |
| Predictor | residual MLP: concat(`z`, 10-D action block) → 64 → 64 → Δz, then `z' = sat(z + Δz)` |
| Proposal | optional MLP from `[z, z_goal]` to the CEM mean |
| Cost | integer squared L2 between imagined terminal latent and goal latent |

Training keeps a linear map from the student latent to the teacher 192-D embedding. That map is discarded at export.

## Fixed-point math

All deployed inference is integer.

- Weights: symmetric int8 in `[-127, 127]` or packed int4 in `[-7, 7]`
- Bias: int32 in accumulator units
- Activations: signed saturating values in `[-32768, 32767]`
- Accumulator: `i64`
- Requantization: `sat_i16(round_shift(acc * multiplier, shift))`
- Rounding: nearest, ties away from zero
- Average pool: rounded integer division, then saturate
- CEM actions: int16 in `[-32767, 32767]`, interpreted as `action / 32767`

`choose_multiplier_shift` converts the real scale ratio `(w_scale * in_scale) / out_scale` into a positive int32 multiplier and a right shift. Python export and the integer reference use that pair; Rust never recomputes scales.

## CEM

The planner is deterministic.

1. Encode observation and goal.
2. Initialize the mean to zeros, or to the proposal net if present. Initial std is 16384.
3. Sample each action dimension with Irwin-Hall noise: sum of 12 `u16` draws from xorshift64*, centered by `6 * 65535`, scaled by `std / 65536`.
4. Roll the integer predictor for `horizon` action blocks.
5. Keep the lowest cost. Equal costs keep the earlier candidate.
6. Elite selection sorts by `(cost, index)`.
7. Mean is the rounded elite average. Std is `max(isqrt(variance), 256)`.
8. Seed `0` is replaced by `0x9E3779B97F4A7C15`.

The plan hash is SHA-256 over the little-endian int16 action sequence.

## `.jepa` byte format

Little-endian throughout.

Header, 128 bytes:

| Offset | Field |
| ---: | --- |
| 0 | magic `JEPA` |
| 4 | version `u16` = 1 |
| 6 | flags `u16`: bit0 int4, bit1 proposal, bit2 smoke |
| 8 | header bytes `u32` = 128 |
| 12 | payload bytes `u32` |
| 16 | payload SHA-256 |
| 48 | img, latent, action dim, action block, horizon, CEM samples/elites/iters as `u16` |
| 64 | CEM seed `u64` |
| 72 | tensor count, predictor hidden, proposal hidden as `u16` |
| 78 | four encoder channel widths as `u16` |

Each tensor directory entry is 64 bytes: 24-byte name, ndim, dtype (`0` int8, `1` int4, `2` int32), four `u16` shape dims, payload offset, payload nbytes.

Int4 packing stores two signed nibbles per byte, low nibble first.

`deployed_bytes` is the file length. That includes planner metadata in the header.

## Bit-exactness

Python `IntegerPlanner`, native `jepa-plan`, and the WASM exports share:

- the same `.jepa` bytes
- the same image bytes
- the same seed
- the same integer kernels

The parity script checks that the action buffers and SHA-256 hashes are identical. Floating-point teacher or student training is outside this guarantee; only the exported integer graph is bit-exact.

## Demo physics

The browser playground is a self-contained Push-T sketch for interaction and closed-loop playback. Official success rates use `stable-worldmodel` `swm/PushT-v1`, not the demo sketch and not the Python `TinyPushT` diagnostic env.
