# RFC-0003: Projected targets and student optimisation

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.4

## Summary

Train a CPU student on real frame embeddings projected onto a training-only
orthonormal basis. Optimise the encoder and five-step residual dynamics
jointly. Fit the proposal from detached features, then fold batch normalisation
and finish with fake-quantised weights.

## Motivation

The [one-model criterion](../spec/00-overview.md#release-criteria) needs a
precise mapping from the [release configuration](../../python/configs/z96_int8.toml)
to a checkpoint. Changing PCA coordinates, mixing a validation frame into
the basis or updating batch statistics in validation changes the learned problem.

## Goals

- Bind one resolved config, split, label prefix, projection and seed to each run.
- Verify that proposal loss has no gradient path to the encoder.
- Reject invalid numerics before a bad optimiser step can become a checkpoint.

## Non-Goals

- No search over architectures, accelerator equivalence, teacher predictor imitation or mid-update resume.
- The existing self-target experiment is outside the release schema.

## Proposed Design

### Recipe

`TrainConfig.load(path: str | Path) -> TrainConfig` validates TOML before
loading labels. Use [Student](../spec/03-data-model.md#input-and-training-types)
and [graph bounds](../spec/03-data-model.md#graph-and-plan). Reject unknown
keys and implicit type coercions. Default values and the exact release overrides
are below. Save the fully resolved object.

```text
TrainConfig = {name:Id,student:Student,bits:4|8=8,target:"teacher"="teacher",
  steps:u32=20000,qat_steps:u32=2000,batch_windows:u16=64,extra_frames:u16=256,
  lr:f64=0.002,qat_lr:f64=0.0002,weight_decay:f64=0.0001,
  seed:u32=0,init_from:Path?=null}
Release = {name:"z96_int8",student:{latent_dim:96,channels:[16,32,48,32],
  pred_hidden:192,prop_hidden:64},steps:16000,qat_steps:1500}
```

Require positive float steps, batch and rates, nonnegative decay, at least
two images per batch, and train and dev windows. For internal warm starts
require a matching unfused float checkpoint, projection, config, scaler and
parents, then skip the float phase. Exclude warm starts from v1 evidence.
A zero QAT length is a diagnostic export. Allow the existing `target="self"`
and `sigreg_weight` only on the separate experimental path. Never repurpose
a teacher record to hold a self-target result.

### Windows and projection

`LabelSet(data, label_dir, max_shards)` validates the exact [receipts](RFC-0002-teacher-labels.md#shard-commit).
A start indexes six rows of one episode with steps `t+5k`, `k=0..5`.
Gather actions `t..t+24` as five consecutive pairs-of-axes blocks of width
10. Standardise in f64 with [training statistics](RFC-0001-inputs-and-tasks.md#action-statistics)
then cast to f32. The 36-shard prefix gives 172,428 train and 12,037 dev
windows. Include every training frame in PCA, even those too late to start a window.

`fit_projection(d: int) -> Projection` promotes training latents to f64.
Compute sample covariance of centred rows with divisor `F−1`. Use symmetric
eigendecomposition and descending eigenvalues. Reject `F≤d`, nonpositive
total variance or a nonpositive d-th eigenvalue. Orient each column so its
first largest-absolute component is positive. Save the f32 mean and columns,
and f64 sum of selected eigenvalues divided by their total. Verify
`max(abs(BᵀB−I)) ≤ 1e−5`. Persist actual columns because a tied eigenspace
has multiple bases. Use `y=(latent−mean)B` in f32 without whitening. Euclidean
distance is preserved only within the selected subspace.

### Network and objective

`Student.encode(u8[N,64,64,3]) -> f32[N,d]` maps to NCHW `(2p−255)/255`,
applies four 3×3 cross-correlations with stride 2, padding 1, batch
normalisation and ReLU, then flattens the 4×4 map in CHW order and projects
linearly. `step(z:f32[N,d],a:f32[N,10]) -> f32[N,d]` adds the output of
a three-linear-layer MLP on `[z,a]` to z. Use ReLU after the first two layers.
Initialise the last residual weight and bias to zero. `propose(z,g) -> f32[N,50]`
uses one ReLU hidden layer on concatenated inputs if enabled.

Seed Python, an explicit PCG64 generator and the CPU tensor RNG before
initialisation. One trainer owns the optimiser. Use f32, deterministic
algorithms with errors surfaced, fixed recorded intra-op threads and one
inter-op thread. Draw windows uniformly with replacement, then extra training
frames similarly. Encode the six images per window plus extra frames together.
Use the following means over all indicated elements.

```text
enc  = mean((z − y)^2) over all encoded frames
dyn  = mean((rollout(z0, blocks)[1..5] − y[1..5])^2) over windows, steps, d
prop = 0.1 · mean(smoothL1(propose(stopgrad(z0), stopgrad(z5)) − flatten(blocks)))
loss = enc + dyn + (prop if enabled else 0)
```

Use predictions recursively, with no teacher forcing. `smoothL1(e)` is
`e²/2` for `|e|<1` and `|e|−0.5` otherwise. The detached endpoints are
student encodings. Validate finite outputs, loss and gradients before
updating. Clip global gradient L2 norm to 1 with non-finite errors enabled.
Use a fresh AdamW each phase (betas 0.9, 0.999 and epsilon 1e−8), decay
only parameters of rank >1. For zero-based update `s` among `T`, set
`w=min(500,max(1,T//10))` and multiply the phase rate by
`min((s+1)/w, (1+cos(πs/T))/2)`. Reject non-finite parameters before saving.

### Lifecycle

`train(config, labels, out_dir, *, log_every=500, eval_every=2000) -> Student`
writes [metrics](../spec/05-observability.md#streams) at each log interval,
evaluation boundary and phase end, including a partial final interval.
Validate in eval and inference mode at evaluation boundaries and phase end,
restoring the prior mode. Use the ordered dev starts at stride
`max(1,len(dev_starts)//1500)`. Batch at most 64 windows. Aggregate sums
and counts in f64, including target per-coordinate means over windows
and all six times. Divide encoder MSE, rollout MSE at blocks 1, 3 and 5
and `mean((y0−y5)²)` by the common mean squared centred target. Reject
zero variance. Proposal validation uses unweighted standardised action MSE.

Commit `projection.npz` and `float.pt`, switch to eval, fold each norm once,
run the [QAT rule](RFC-0004-integer-export.md#weight-grid) and commit
`final.pt` with fused state and precision. Restore quantisation mode on
strict reload. Write the completed run receipt last. A failed phase keeps
only explicitly completed parents. Restart in a clean run directory.

## Alternatives Considered

- A learned 192-D projection head would avoid eigendecomposition. Removing it at export changes the cost metric, while the fixed basis directly defines the deployed coordinates.
- End-to-end proposal gradients could improve imitation. They would also steer the metric towards action labels and obscure prediction quality.
- Pooling the last map saves weights. It discards spatial information needed to distinguish translated blocks.

## Drawbacks

A low-variance direction can matter for contact. Window frequency reweights
longer demonstrations. A fixed seed cannot guarantee identical training
across math libraries. Store both validation and closed-loop evidence.

## Migration / Rollout

Validate configs and receipt-backed windows first. Add the projection
artifact and strict checkpoint schema before changing training outputs.
Retrain old candidates under the new scalar convention. Keep experimental
tests separate from the release gate.

## Testing Strategy

- Test a missing middle frame despite matching endpoint episodes, an invalid late start, a sign-flipped eigenvector, a constant target and a dev-only perturbation.
- Isolate proposal loss and assert zero encoder gradients. Test scheduler values at update 0, warmup end and last update, and a 17-step final interval.
- Run the [small training checks](../spec/07-testing-strategy.md#invariants-under-test). Inject a non-finite gradient, reload both fusion states and compare validation before and after reload.

## Open Questions

None. The saved projection fixes replay when eigenvectors are not unique.

## References

- [Starting objective](../../python/jepa_pusht/train.py)
- [Layer definitions](../../python/jepa_pusht/student.py)
- [Measurement boundary](RFC-0008-evaluation.md#protocol)
