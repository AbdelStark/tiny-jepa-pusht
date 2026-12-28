# RFC-0004: Calibration and quantised export

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.4

## Summary

Use symmetric per-output-channel weights and calibrated signed 16-bit
activations. Represent each affine scale change by a per-channel multiplier
and a shared shift. Record how calibration selected its windows and what
saturated, so a good floating loss cannot conceal a broken integer export.

## Motivation

The [plan contract](../spec/03-data-model.md#graph-and-plan) adds a predicted
residual to a latent and compares it with a goal. Independent scales there
would add incompatible units. The proposal emits standardised actions and
requires a different output scale.

## Goals

- Match fake and exported weights at 4 and 8 bits, including zero channels.
- Bound integer conversion before any narrowing and preserve action units.
- Reconstruct each layer's conversion from a recorded calibration.

## Non-Goals

- No activation fake quantisation during training, per-example scales or runtime floating scale estimation.

## Proposed Design

### Weight grid

`Student.fuse_batchnorm() -> None` requires eval mode, finite running
statistics and positive `variance+epsilon`. Per output channel compute
`g=gamma/sqrt(variance+epsilon)`, `W'=gW` and
`b'=g(b−running_mean)+beta`. Replace norms by identity. A second call is
a no-op. Train the folded student with fake weights, retaining f32 master
parameters and a straight-through gradient `w + detach(dequant(w)−w)`.

`quantize_weight(weight:f32[O,...], bits:4|8) -> (i8[O,...], f64[O])`
shares `weight_scale` with QAT. For each output use `qmax=7` or `127`
and `peak=max(max(abs(w)),1e−8)`. At 8 bits consider only `c=1`. At 4 bits
test `c=0.40,0.45,...,1.00` in ascending order. Compute `s=peak·c/qmax`,
`q=clip(round_even(w/s),−qmax,qmax)` and minimise `sum((q·s−w)²)` in
f32. Keep the first minimum. Widen the selected scale to f64 for conversion.
Export rounding uses nearest ties to even. Deployed integer division
uses [ties away](RFC-0006-integer-planner.md#arithmetic).

### Calibration

`export_student(student, *, bits, images:u8[N,64,64,3], blocks:f32[N,5,10],
action_mean:f64[2], action_std:f64[2], cem:CemConfig, smoke:bool=False) -> JepaFile`
runs in eval and no-grad mode on a fused copy with selected fake weights.
For release use the first two verified training-run shards. Enumerate their
9,884 eligible **training** starts. Use indices `starts[::max(1,len(starts)//2048)][:2048]`.
Reject empty or misaligned samples. Save `H([[episode,step],...])`.
Generate a single f32 normal array with a fresh CPU generator at seed 0.
Measure expert, noise and twice that same noise over all five steps,
starting each sequence from the original encoding. Pair the proposal
inputs with a one-row circular roll of the full encoded batch.

Record maximum absolute pre-ReLU affine outputs and the shared maximum
over initial and rolled latents and residuals. Use an initial floor of
1e−6. Update the latent peak to at least `32767/(8192·1.25)` so normalised
actions can enter the predictor. For measured domains use
`s_out=1.25·peak/32767`. Batch images in chunks of at most 64 while
preserving global row order and global extrema. Do not select dev or test
frames to improve a clipping rate.

### Conversion

```text
pixel scale                 = 1/255
enc.fc, pred.fc2, z, goal   = shared latent scale
pred.fc0 input, prop.fc0 in = shared latent scale
prop.fc1 output, plan       = 1/8192
bias_q[o]                   = round_even(b[o]/(s_in·s_w[o]))
real[o]                     = s_in·s_w[o]/s_out
pred.act real               = (1/8192)/latent_scale
```

Other layers consume the preceding output scale in their own branch.
`fixed_multipliers(real:f64[O]) -> (i32[O], int)` requires positive finite
ratios. Let `shift=clamp(23−floor(log2(max(real))),0,62)`. Compute
`m=round_even(real·2^shift)`. If any value rounds to 2²⁴, decrement shift
and recompute once. Reject negative shift, zero, non-finite or out-of-range
multipliers before casting. Require `|m/2^shift−real| ≤ 2^(−shift−1)`
up to one f64 unit of rounding. Convert means and standard deviations via
`round_even(value·65536)` and [check both endpoints](RFC-0005-jepa-v2.md#validation).
Reject overflow of any signed i32 field with `E_NUMERIC`. Parse the file
again and compare tensors before registry publication.

### Scale record

```text
ScaleRecord = {schema:1,kind:"scales",windows:u32,pairs_sha256:Hash,
  shards:Ref[],noise_seed:0,headroom:1.25,latent_scale:f64,
  mean:f64[2],std:f64[2],layers:map[string,LayerScale]}
LayerScale = {peak:f64,input:f64,output:f64,weight:f64[],
              clipped:u64,values:u64}
```

Use layer names from [the directory](RFC-0005-jepa-v2.md#tensor-inventory).
Count pre-saturation outputs beyond signed range on the same integer
calibration passes, before ReLU. Count the residual sum separately as
`pred.add` and use an empty weight vector for conversion-only domains.
Include the final proposal and `pred.act`. A value count must be positive
for each included layer. A clipped value is a diagnostic, not permission
to change the test set. Commit the record via the [model registry](RFC-0011-release-evidence.md#registry).

## Alternatives Considered

- One scale per layer would save multipliers but couples small filters to the largest channel.
- Percentile calibration limits the effect of outliers. Its chosen percentile would add a tuning dimension without current evidence.
- A scale for every residual reduces local quantisation error. It needs another conversion in the recurrent loop, changing v2 semantics.

## Drawbacks

Peak calibration is sensitive to rare actions. The straight-through gradient
ignores integer activation rounding. Restricting calibration to two shards
trades coverage for a fixed working set.

## Migration / Rollout

Land shared rounding tests first. Add a scale record, limit the calibration
prefix and include residuals before exporting the first release candidate.
These changes can change new bytes. Keep all existing v2 files readable.

## Testing Strategy

- Verify exact half ties of both signs, all-zero channels, equal clipping errors, a rounded-up 24-bit multiplier, 62-bit shift, tiny underflow and i32 bias overflow.
- Record exactly 2,048 starts for the reference run. Vary calibration chunk size and check order, count and the fixed noise stream. Compare folded/QAT outputs using [fixture tolerances](../spec/07-testing-strategy.md#invariants-under-test).
- Decode each exported matrix, check preactivation saturation counts, action endpoints and all scale transitions with proposal enabled and disabled.

## Open Questions

None. Replacing the peak rule requires comparative development evidence.

## References

- [Current quantiser](../../python/jepa_pusht/quant.py)
- [Current exporter](../../python/jepa_pusht/export.py)
- [Wire bounds](RFC-0005-jepa-v2.md#validation)
