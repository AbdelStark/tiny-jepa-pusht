# 07. Testing strategy

## Verification tiers

All commands run from the root unless a directory is specified. These are
v1 acceptance commands. The [baseline](11-baseline.md#starting-point)
describes the original checkout. Provision locked dependencies and browser binaries
first. Default tests must then run without credentials, network or GPU.

| Tier | Entry point | Required evidence |
| --- | --- | --- |
| Pure | `make test-rust` and `make test-python` | Scalar oracles, malformed records, tiny simulated dataset, native round trips, training and metric tests. A missing library fails the job. |
| Contract | `make parity` | Read-only golden checks on both models and independent cross-engine vectors. Repeat after `make wasm`. |
| Integration | `make check` | Locked dependencies, lint, formatting, public types, unit and fixture pipeline, parity, docs and fixture gate/report checks. Verify real records when present. |
| Browser | `make setup` and browser installation during provisioning, then `make e2e` | Real served page, six task outcomes and every digest, input, failure, cancellation and keyboard flows. Test the comparison filters, trace integrity, mobile widths and all 50 replay pairs. |
| Full local review | `make review` | Integration checks, a clean rebuild of the browser module, parity on rebuilt bytes, served pages and installed archive checks. |
| Research | [reproduction sequence](../rfcs/RFC-0011-release-evidence.md#measurement-order) | Verified inputs, accepted run records, reviewed candidate and paired results. Explicit opt-in only. |
| Release | `make release-check` | Complete real gate, read-only report, clean package install, fresh module parity, browser, rights and performance reports. Missing evidence always fails. |

## Invariants under test

- **FIXTURE-INDEPENDENCE.** Keep the current miniature simulator dataset
  and analytic pseudo-labels for fast tests. Include distinct demonstrations
  sharing multiple episodes. Corrupt a step, swap a demo, truncate a shard,
  change only a test action and rerun. No fitted statistic may change from
  that last mutation. Verify every published [fingerprint](11-baseline.md#input-fingerprints)
  in the separate data-enabled check.
- **NUMERICS.** Compare convolution corners and dense rows to unbounded
  scalar integer sums. Enumerate signed nibble values and odd lengths.
  Exercise positive and negative half ties, saturation boundaries, shift
  0 and 62, extreme valid fan-in, equal costs, no proposal, zero iterations,
  `K=S` and high-bit seeds. Include validly re-digested invalid containers.
- **LEARNING.** Folded/unfolded encoder `atol=rtol=1e−4`. Fake quantised
  weights versus decoded weights times scale `atol=1e−5`, `rtol=0`.
  On the existing seeded small models (bits 4 and 8, seeds 0 and 1),
  relative RMS error `sqrt(mean((actual−expected)²)/mean(expected²))`
  must stay below 0.002 for encoding and 0.005 for five-block prediction
  and clipped proposal. If reference RMS is zero require exact zero.
  Compare to the fused fake-quantised float graph using identical inputs.
  These tolerances apply to the controlled fixture, never integer parity.
- **TRAINING-LOOP.** Run 30 float and six QAT steps on the small fixture.
  The last ten-step mean encoder loss must fall below the first. Reload
  the checkpoint, compare evaluated outputs, check all five prediction
  steps, detached proposal gradients, unchanged validation buffers,
  positive variance and final phase metrics. Inject a non-finite gradient
  and require no completed checkpoint.
- **EVALUATION.** Recorded replay solves six simulated tasks at seed 3.
  One/four workers and a singleton subset agree for the student. Assert
  strict thresholds, terminal masking, block boundaries, task identity,
  metric reconstruction and resource cleanup after a mid-plan exception.
- **NEGATIVE-PATHS.** Test each [failure code](04-error-model.md#failure-catalogue)
  at its producing boundary. Include a conflicting writer, redaction
  markers, stale result on a different file, missing disclosure review,
  disabled network and an unchanged tree after read-only checks.
- **MOTION-REPLAY.** [The motion checks](../REPRODUCE.md#motion-student)
  must recover both cohorts, compare policy bits in order and verify each
  forecast intervention. Mutating a bitstring while keeping the same total
  must fail. Smoke-test the signed sum, scaling and frozen-visual ablation
  independently of the paired result. Require [both gates](00-overview.md#motion-release).

## Golden cases

Retain the two existing three-case [rendered fixtures](../../fixtures/golden.json)
as integration checks. Isolate byte parity from renderer drift using the
following versioned successor. Golden authorship belongs to the Python
reference. Store integer array values as JSON numbers and seeds as strings.

```text
Golden = {schema:1,kind:"golden",models:GoldenModel[]}
GoldenModel = {model:Ref,cases:Case[]}
Case = {input:Frames|Pose,seed:string,cem:CemConfig,plan:Plan,
        env_q16:i32[50],obs_sha256:Hash,goal_sha256:Hash}
Frames = {kind:"rgb",obs:Ref,goal:Ref}
Pose   = {kind:"pose",start:f64[7],goal:f64[7]}
```

The v1.1 suite retains all 18 predecessor plans and adds five complete
motion-graph plans. The 41 malformed graphs must still fail on each host.
Compare all 152 local plan hashes and stopping steps separately from the
golden cases. The native and browser replay must match the published
[traces](../../web/replays.json) within the [pose tolerance](../rfcs/RFC-0013-motion-student.md#controls-and-delivery).

Keep the original weights for regression and add fixed black/white and
nonuniform RGB files. For an updated demo preserve the original baseline
file by digest or retrieve it from the pinned baseline commit during
fixture preparation, then bundle all inputs needed for offline checks.
Check [the smoke vector](11-baseline.md#integer-vector), both precisions,
proposal on/off, seeds 0, 1, 2 and 9223372036854775813. A small generated
matrix may complement the two persistent models. Native, committed and
rebuilt browser runtimes compare raw actions, recomputed hash, goal,
imagined states, environment coordinates and final cost independently.
If a rendered image hash differs, fail the renderer integration case first
and still run raw vectors.

**NO-REBASELINE.** Never regenerate expectations during a check. A fixture
update must explain the affected domain, include old/new digests, obtain
review and preserve unchanged vectors. Run the prior corpus against the new
reader. Treat an unplanned byte change as a regression.
