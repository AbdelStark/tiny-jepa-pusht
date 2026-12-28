# 00. Scope and intent

## Source of intent

The [original brief](https://github.com/AbdelStark/tiny-jepa-pusht/blob/897e9d4f41281563e2ec67db4b9305e8845fdb8c/README.md)
calls for a compact visual model that can plan pushes on two hosts. [Architecture](../ARCHITECTURE.md)
commits to a student trained on teacher embeddings and to one integer graph.
[Reproduction](../REPRODUCE.md) and the [checked-in recipe](../../python/configs/z96_int8.toml)
identify the working path. Where the old quickstart describes a different
pipeline, use the [baseline inventory](11-baseline.md#starting-point) and this specification.
No separate requirements document or measured accuracy target accompanies that revision.

A researcher needs to audit a score from its tasks and exact model. A runtime
maintainer needs to reproduce a disagreement with two 12,288-byte frames,
without the teacher or data. A visitor needs to see where prediction diverges
from a physical rollout. The project joins these uses through identical
deployed bytes. It makes no claim of novelty or superiority over other planners.

## Release criteria

All rows apply to the v1.0 baseline. Keep its artifacts and measurements
intact for v1.1. A negative result remains publishable as a research
observation. It cannot qualify a controller for release.

| Invariant | Observable predicate | Rationale |
| --- | --- | --- |
| **ONE-MODEL** | A trained `z96_int8` registry entry, evaluation and demo identify the same full-file SHA-256. Its size is 182,384 bytes. Report runtime bytes separately. | The [v2 layout](../rfcs/RFC-0005-jepa-v2.md#tensor-inventory) fixes size before training. |
| **EXACT-PLAN** | For common accepted inputs, all three engines return equal 100 action bytes, environment Q16 values, goal, six latent states, final cost and action hash. Both committed and rebuilt modules pass. | Hash equality alone can miss an incorrect diagnostic or scaler. |
| **HELD-OUT** | Student fitting, normalisation, PCA and calibration use training demonstrations only. Fix recipe and budget before scoring. Report the 50 comparison tasks and 500 test tasks separately. | Replays sharing a demonstration are related. See [task overlap](11-baseline.md#input-fingerprints). |
| **USEFUL-CONTROL** | On ordered test tasks the student must solve more than the paired zero-action policy and have a two-sided 95% Wilson lower endpoint ≥ 0.04. Also measure teacher and zero-action controls on the 50 comparison tasks. | The [dev control](11-baseline.md#control-floor) sets a modest floor before viewing student test results. Use this rule for promotion only. |
| **REPLAYABLE** | An offline clean checkout after dependency installation reproduces vectors, verifies evidence, builds the docs index and packages, and passes the [demo and timing checks](08-performance-budget.md#qualification). Only the explicit data stage acquires research inputs. | Reviewers should not need a training run to verify a release. |

A measurement must name its system, task digest, versioned protocol, count,
numerator, interval, model identity where applicable and environment. Keep
the complete ordered outcomes, including failures. Do not copy a published
score into a measured field. Never infer training status from an unset smoke bit.

### Motion release

**MOTION-GATE.** For v1.1, apply ONE-MODEL to `z96_motion` and retain
EXACT-PLAN and REPLAYABLE. Fit on the original training demonstrations only.
Use [the paired protocol](../rfcs/RFC-0013-motion-student.md#cohorts-and-estimands)
in place of reusing the 500 examples for model selection. Require the
[original gate](../../models/gate.json) and a [new passing receipt](../../models/z96_motion.gate.json).
The 950 additional episodes share sources with earlier measurements.
The 190 generated pushes test a second goal distribution. Report those
and the 50 local replays separately. Neither can qualify the model.

## Boundaries

- The release path uses one CPU recipe, one CEM profile and the existing
  two-axis environment. Keep 4-bit packing, other supported widths, no-proposal
  graphs and zero-iteration plans as compatibility tests. No sweep, new data
  collection, accelerator backend or retraining service is required.
- The existing self-target experiment can remain internal with smoke coverage.
  It cannot supply release evidence. No claim concerns unseen teacher data,
  general-purpose robotics, an independent blind test or a particular paper score.
- The browser provides a local illustration. The native policy in the pinned
  simulator supplies results. Floating training, resizing, simulator contact and
  timing depend on the environment. The equality boundary starts at image bytes.
- Keep wire version 2. A new task, solver, observation shape, wire version or
  hosted API requires a separate proposal after v1.

## Risk register

- **RISK: evaluation exposure.** The demo already includes a sample of test
  states. The evaluation maintainer freezes the recipe and records exposure
  before scoring, reports per-demo counts and forbids test-driven selection.
- **RISK: numerical drift.** The training maintainer persists projection and
  scale identities, exercises the full precision checks and publishes a new
  model digest after any retrain. Exactness starts again at that file.
- **RISK: misleading deployment evidence.** The release maintainer verifies
  the web copy, runtime, task selection, model card, distribution rights and
  [gate](../rfcs/RFC-0011-release-evidence.md#promotion) as one set before tagging.
