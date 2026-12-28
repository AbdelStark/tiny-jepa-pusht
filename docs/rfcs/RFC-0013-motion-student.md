# RFC-0013: A motion-aware student and a paired continuation study

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v1.1

## Summary

Ship `z96_motion` as the v1.1 controller. It estimates accumulated commands from image pairs and dedicates two coordinates to their integration. Preserve all v2 readers and planning semantics. Extend [RFC-0003](RFC-0003-student-training.md), [RFC-0008](RFC-0008-evaluation.md) and [RFC-0011](RFC-0011-release-evidence.md) with a new graph, protocol and decision. Preserve the entire v1.0 evidence chain.

## Motivation

The [v1.0 gate](../../models/gate.json) compared the controller with zero action. It cannot tell whether visual prediction adds value beyond the imitation head, or whether the pusher alone explains success. Of the original 500 tasks, 164 started within both object tolerances. The pusher position also enters the success criterion. A controller can often solve such a task without pushing the T. The [release criteria](../spec/00-overview.md#release-criteria) require exact plans at a fixed size. Improve control under those constraints and measure the contribution of the visual transition.

## Goals

- Use two RGB images, 25 controls, at most two observations and 9,000 sampled plans per observation. Retain the 182,384-byte container and all original vectors.
- Compare both controllers on identical additional episodes. Separate tasks requiring T motion, independently generated reachable goals and browser diagnostics.
- Publish enough information to recompute the primary decision offline and to repeat both controllers with the pinned inputs.

## Non-Goals

- A new planner, protocol replacement for historic scores, real robot control, self-supervised learning from scratch, equivalent performance without the proposal or a global size record.
- Treating additional episodes of known demonstrations as independent demonstration sources. Do not select another model on these outcomes.

## Proposed Design

### Representation and export

Use [the base training contract](RFC-0003-student-training.md#network-and-objective) unchanged. `make adapt` runs [the adaptation](../../python/checks/adapt.py) on CPU. Validate the complete local checkpoint manifests, the sorted tensor name and byte digest for `final.pt` then `float.pt`, all 36 archive references, 172,428 train starts and split membership. Read the base integer encoder in eight threads with ordered assembly. Scale its first 94 features to float units. Let `e(x) = [v(x), m(x)]` with `v: RGB → f32[94]` and `m: RGB → f32[2]`. For a training window `x₀ … x₂₅`, sum its raw command pairs in f64 and cast once to f32.

```text
d = m(x₂₅) − m(x₀) − Σₜ uₜ
V = mean((v(x) − frozen_v1(x)[:94])²) over both endpoints
C = mean(mean_batch(m(x))²) over the two coordinates
Lencoder = mean(ρ(d)) + λV + 0.001C
```

Start at the float encoder with the last two output rows and biases zero. Keep normalization statistics fixed. Draw 128 windows with replacement. Optimize only the encoder, first with squared residual and λ=0.35, then smooth L1 at β=0.1 and λ=0.25. Simulate 8-bit weights after normalization folding. Each phase resets AdamW, applies decay 0.0001 to all optimized parameters, clips norm at 1 and uses [the scheduled rate](../../python/jepa_pusht/spec.py). Fail on a nonfinite loss or gradient. Use deterministic CPU operations and one interop thread.

| Phase | Sampling stream | Steps | Base rate | Intra-op threads |
| --- | --- | ---: | ---: | ---: |
| Float | PCG64 seed 793 | 6,000 | 0.0012 | 10 |
| Folded quantization | continue stream | 1,200 | 0.00018 | 10 |
| Robust continuation | PCG64 seed 797 | 3,200 | 0.00022 | 9 |
| Dynamics and proposal | PCG64 seed 795 | 8,000 | 0.001 | 1 |

Freeze the adapted encoder. Cache 96 features in batches of 256 with nine threads. Initialize both heads from the float source, clear weights reading the two motion coordinates at either endpoint and train with 256 windows per update. Round standardized commands to Q13 with ties to even, saturate to ±32,767 and convert to f32. For five recursive five-action blocks, minimize average visual MSE to the frozen adapted encoder at all boundaries plus 0.1 times smooth L1 (β=1) on the proposal's 50 normalized controls.

**ADDITIVE-MOTION.** For each axis form `s = 5μ + σ Σ qᵢ` with normalized float commands `qᵢ` and training scaler `μ,σ`. Reserve the final four rows in each hidden layer for `ReLU(s)` and `ReLU(−s)` of both axes. Pass each through the second layer unchanged and subtract in the final two residual rows. Reset these 1,586 coefficient slots before each forward pass and after the final update. The other rows remain trainable. This identity holds before quantization and saturation. Motion is an approximation to actuator displacement.

**DISTANCE-GAIN.** Multiply the encoder's two motion rows including biases and the final two residual weight rows by six. Divide their input columns in the predictor and both halves of the proposal by six. In real arithmetic this preserves the visual prediction and proposal while multiplying squared motion error by 36. Requantization can affect all outputs. Reuse [integer export](RFC-0004-integer-export.md) and the original 2,048 calibration windows. Compare graph bytes after export. Never overwrite the distributed graph on a mismatch. Float reproducibility depends on the recorded host and libraries.

### Release records

```text
motion_student = {schema:1, kind:"motion_student", name:"z96_motion", file:Ref,
  base:Ref, trainer:Ref, recipe:Recipe, scales:Scales, bytes:ByteCounts}
Recipe = {encoder_seed:793, float_steps:6000, qat_steps:1200, robust_seed:797,
  robust_steps:3200, head_seed:795, head_steps:8000, gain:6, fixed_entries:1586}
motion_study = {schema:1, kind:"motion_study", protocol:"pusht-motion-v1",
  freeze:FrozenPlan, reserve:Sample[950], stress:Sample[190]}
Sample[N] = {pairs:[episode:u32,start:u16][N], demos:u32[N], need_move:bits[N],
  runs:map[policy, Run[N][]], forecast:map[model, Forecast], clipped:u32}
Run[N] = {seed:u32, outcomes:bits[N], plans:string[N] matching [12]+, source_sha256:Hash}
Forecast = {beats_permutation:f64, nmse:map[intervention, f64[6]]}
motion_gate = {schema:1, kind:"motion_gate", protocol:"pusht-motion-v1",
  registry:Ref, study:Ref, summary:Ref, freeze_sha256:Hash, minimum_gain:0.05,
  bootstrap_seed:4171, bootstrap_draws:20000, positive_lower_limit:true,
  positive_motion_gain:true, passed:true}
```

Use [canonical JSON and file references](RFC-0009-pipeline-records.md). The [frozen plan](../../results/motion/benchmark.json) is the original local object including input, script and policy hashes, seeds, margin, time and runtime. Check its exact canonical digest independently of the measured study digest. Its paths identify the original experiment. Source hashes identify private per-run logs, which include timing data. Published bitstrings are the auditable inputs to the decision. The [gate receipt](../../models/z96_motion.gate.json) and this RFC postdate scoring. The local timestamp has no independent attestation.

### Cohorts and estimands

**DISJOINT-EPISODES.** For each sorted test demonstration, draw 50 episodes without replacement using one PCG64 stream seeded 20261228. Exclude all episodes used by the original dev, official and test tasks. Require length greater than 25. Draw a start uniformly in `[0, length−25)` per episode and sort pairs. Screen both 64 × 64 RGB digests and raw first-five-state f32 byte strings against the label cache, previous evaluation endpoints, the development extension and accepted pairs, including each other. The extension samples 30 unused episodes per development demonstration with seed 20261227. On collision, take the first valid start in a permutation of the same episode using one fresh stream seeded 20261229. Fail on exhaustion. The screen changed 20 starts. Near duplicates can remain.

**PAIRED-OUTCOMES.** Use the [rendered evaluator](../../python/jepa_pusht/evaluate.py) with the original 25-step offset, 50-step budget, task-derived seeds and observation cadence. The joint four-coordinate position error must be below 20 and wrapped block angle error below 20 degrees on the same step. Initial block translation ≥20 or rotation ≥20 degrees defines the 620-task movement subset. Use seeds 42, 43 and 44, with one run for deterministic controls. An entry records one or two observations. Every miss requires two. Preserve order with eight planning threads. Fail closed on missing seeds, invalid bits, sample reuse, changed inputs or incomplete runs.

Average seeds within each task. Report task means. For the primary contrast, subtract v1.0 from v1.1 task by task and average within each demonstration. Resample 19 demonstration indices jointly with replacement in 20,000 rows using PCG64 seed 4171. Use linear-interpolated 2.5th and 97.5th percentiles of row means. Require a mean gain ≥0.05, strictly positive lower endpoint and positive movement-subset gains both by task and by demonstration. The original decision must also pass. Report all secondary contrasts descriptively without multiplicity claims.

**STRESS-SEPARATION.** Use ten more unused episodes per test demonstration, PCG64 seed 746326. Generate 25-step pushes toward the T with randomized overshoot, bend and follow-through. Require translation ≥40 or rotation ≥40 degrees. The [generator](../../python/checks/motion_tasks.py) fixes the draw order, bounds, retries and construction replay. Require 190/190 reachable. Store original source pairs, use sorted synthetic index with start zero for planning seeds and run seed 42 only. The directional sampling favors a straight push. Exclude stress and browser outcomes from the gate.

### Controls and delivery

Use the [replay command](../../python/checks/replay_motion.py) for the released pair, zero-iteration proposals, straight pusher, visual freeze, proposal removal, narrower search and corrected controls. The mixed-data variant is a disclosure of a separate experiment. Publish its ordered outcomes and graph digest. Exclude its weights and simulator-generated training paths. For the forecast check score the first 94 v1.0 coordinates for all models, normalizing MSE by mean target variance over episodes and six time points. Roll the episode axis by half its length for the permutation. Zero commands use normalized physical zero.

`motion.verify(root: Path) -> dict[str, Any]` validates the registry, sample and [derived report](../../web/comparison.json). Bind model, registry and policy in the [bundle](../../web/bundle.json) and release inventory. Use the same signed-tag process and timing limits as [RFC-0012](RFC-0012-delivery.md#distribution). The results page verifies size and SHA-256 of both data files before rendering. Display missing or corrupt data as unavailable. Keep local replay separate. Require all 152 plan hashes and stopping steps plus displayed pose coordinates within 0.00000501 of simulation, allowing rounding to five decimal places.

## Alternatives Considered

- A narrower search with analytic endpoint correction performs well. It depends on color thresholds and a floating-point model of the actuator outside the graph. Keep it as a control to preserve the portable integer contract.
- Removing the proposal saves 16,920 bytes. Its interval includes both benefit and harm. No non-inferiority margin was specified. Retain the selected graph.
- Reusing the 500 published tasks would simplify comparison but would measure performance on already inspected outcomes. New episodes reduce this dependence while leaving source overlap explicit.

## Drawbacks

The prior assumes relative commands and a visible pusher. Velocity, hidden contacts and changes to motor response can break the approximation. The paired comparison changes several training choices together. The 19 source clusters limit inference. The two simulators differ.

## Migration / Rollout

Use the named v1.1 graph by default on the site and for `make demo`. Preserve `MODEL=z96_int8`, v2 syntax, solver parameters, native ABI, old CLI, records and tag. Use `make adapt` and `make replay-motion` for this variant. Requalify the release host. Restore the complete verified v1.0.0 site for rollback.

## Testing Strategy

- Reject an altered outcome order with unchanged totals, duplicated seed, early miss, swapped policy or changed graph. Exercise the exact +5 point boundary, zero lower endpoint and both movement averages.
- Test signed command sums with nonzero means and unequal scales, sixfold scaling and proposal invariance in float. On integer inputs verify the motor ablation preserves the last two channels exactly while freezing the first 94.
- Preserve 18 old plans, add five complete vectors, rebuild both runtimes and compare 50 paired paths. Verify all task filters, keyboard replay, viewport widths down to 320 px and corrupt evidence responses.
- Run the independent adaptation, endpoint screen, reachable-goal witness and exact outcome replay before release. See [the runbook](../REPRODUCE.md#motion-student).

## Open Questions

None block this release. **RISK: transfer to unseen demonstrations.** The evaluation maintainer must freeze independent demonstration sources and off-trajectory goals in a successor RFC before expanding the claim. The present score remains specific to the recorded sources.

## References

[Model card](../../models/z96_motion.md) · [Study implementation](../../python/jepa_pusht/motion.py) · [LeWorldModel](https://arxiv.org/abs/2603.19312) · [V-JEPA 2](https://arxiv.org/abs/2506.09985)
