# RFC-0006: Fixed-point prediction and seeded search

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.3

## Summary

Fix the integer computation from raw RGB through the final mean of seeded
cross-entropy search. Specify every rounding site, random draw, tie break
and byte conversion. A candidate's rank and emitted action depend only on
validated inputs.

## Motivation

[Exact planning](../spec/00-overview.md#release-criteria) is falsifiable
only when implementations agree on the entire trajectory. Selecting the
best sample instead of the refitted mean can change every action even with
the same random stream.

## Goals

- Make the independent reference, native scalar/vector paths and browser agree exactly.
- Bound all intermediate sums, products and rounding offsets.
- Preserve zero-iteration, no-proposal and zero-seed behaviour.

## Non-Goals

- No gradient planning, true Gaussian requirement, floating physics or training reproducibility guarantee.

## Proposed Design

### Arithmetic

`sat16(x:i64) -> i16` clamps to [−32768,32767]. `sat_action` clamps to
[−32767,32767]. For positive `b` use
`round_div(a,b)=sign(a)·((abs(a)+floor(b/2))//b)`. For `shift=0` keep
the numerator unchanged. Otherwise divide by `2^shift` with this rule.
Ties move away from zero. Evaluate affine rows as
`sat16(round_div((bias+Σxᵢwᵢ)·mult,2^shift))` and apply ReLU only after
saturation at hidden layers.

**NO-WRAP.** With fan-in at most 65,536, absolute accumulator is bounded by
`65536·32768·127+2³¹=274877906944=2³⁸`. Multiplication by `2²⁴−1` and
addition of at most `2⁶¹` gives 6,917,528,752,763,174,912, below `2⁶³`.
An i32 partial dot may sum at most 256 such products before widening.
The vector reference may use f64 dot products because every integer
intermediate is below 2⁵³. Cast back to i64 **before** requantisation.
No reduced-precision matrix path is admissible. Cost ≤ `192·65535² =
824608555200`. Elite squared differences sum to at most `1024·65534²`
per coordinate. Maintain i64 until the explicit saturations.

### Graph execution

`encode(RGB) -> i16[d]` transposes to CHW and maps each pixel to `2p−255`.
At output `(y,x)` gather a zero-padded 3×3 patch starting at
`(2y−1,2x−1)`, in channel, row, column order. Zero padding is activation
zero. Four affine/ReLU stages yield sides 32,16,8,4. Flatten CHW and
project with `enc.fc` without ReLU. Use identical processing for the goal.

`step(z:i16[d],a:i16[10]) -> i16[d]` requantises each action with
`pred.act` into the latent domain. Concatenate after z. Execute
`pred.fc0` and `pred.fc1` with ReLU and `pred.fc2` linearly, saturating
the delta before widening and adding it to z. Saturate the sum.
`propose(z,g)` runs `prop.fc0` with ReLU then `prop.fc1` linearly and
clamps to action range. When absent, initialise the plan to 50 zeros.

### Random stream

Use unsigned 64-bit words. Seed 0 maps to `0x9E3779B97F4A7C15`. For each
draw, update state in order with xor of itself shifted right 12, then left
25, then right 27. Truncate each update modulo 2⁶⁴. Return the updated word
times `0x2545F4914F6CDD1D` modulo 2⁶⁴ without storing the product.
One coordinate consumes exactly three words. Sum their 12 unsigned 16-bit
lanes, subtract `6·65535` and compute `round_div(sum·std,65536)` using the
centred sum. For seed 1 the first words in hex are `47e4ce4b896cdd1d`,
`abcfa6a8e079651d`, `b9d10d8feb731f57`. With std 8192 the first three
noise coordinates are `[7391,−10227,9587]`.

### Search

`plan(model, observation, goal, seed:u64, cem:CemConfig) -> Plan` uses
the [validated tuple](../spec/03-data-model.md#graph-and-plan).
Initialise one RNG, one mean and a 50-entry initial std vector per call.

1. For each iteration keep candidate 0 equal to the current mean, consuming
   no draws. For candidates 1 through S−1 in order, then coordinates 0..49
   in order, use `sat_action(mean+noise)`. Never reseed between rounds.
2. For each candidate roll five blocks from the same observation latent.
   Cost is the sum of squared widened differences from the goal at block
   five only. Rank by ascending `(cost, original_index)`. Select the first K.
   Partial selection is valid because the order is total.
3. Independently per coordinate set `m=round_div(sum(elite),K)`,
   `v=sum((elite−m)²)//(K−1)`, and `std=max(floor_sqrt(v),min_std)`.
   Use the rounded new mean. No extra cap or smoothing. Parallel scoring
   must preserve draw positions and indices. Scratch belongs to the call.
4. Return the last **mean**, including the initial mean at zero iterations.
   Recompute its six-state trajectory, terminal cost and goal vector.
   Hash the [action bytes](../spec/03-data-model.md#graph-and-plan).
   For alternating x,y axes emit `mean_q16+round_div(q·std_q16,8192)`
   as i32. Divide by 65,536 only at a host boundary.

Reject invalid shapes, budget or seed before drawing. Never truncate a
partial action block. A resource failure cannot return the last incomplete
iteration as an effective plan.

## Alternatives Considered

- Returning the lowest-cost sample is sensible for nonconvex search but changes the estimator used by the current solver.
- Floating normal draws are compact on the training host. A common integer stream avoids implementation-dependent transcendental functions.
- A complete sort is easy to review. Keep it as the reference and permit bounded partial selection with identical elite membership.

## Drawbacks

The noise has bounded tails. Saturation can bias the mean. The final mean
can score worse than a sampled candidate. No convergence guarantee follows.

## Migration / Rollout

Keep v2 semantics and add scalar trace tests before optimising a kernel.
A byte-changing solver needs a separate version and new evidence.

## Testing Strategy

- Check seed 0 noise `[−4124,3423,−1349]` and seed 9223372036854775813 noise `[−14306,−514,3157]` at std 8192. Assert exactly `3·50·(S−1)·iters` draws.
- Use constant dynamics and tied costs to select indices 0 through K−1. Check K=2, K=S, odd sums, negative ties, std floor and zero iterations with both proposal modes.
- Check every field of [the smoke case](../spec/11-baseline.md#integer-vector), extrema against scalar sums and concurrent calls with distinct seeds.

## Open Questions

None. Output parity is a release invariant.

## References

- [Vector reference](../../python/jepa_pusht/integer.py)
- [Native planner](../../rust/src/planner.rs)
- [Wire validation](RFC-0005-jepa-v2.md#validation)
