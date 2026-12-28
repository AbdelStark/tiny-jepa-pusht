# tiny-jepa-pusht v1

The release unit is one compact Push-T controller. Two RGB images, one validated
`.jepa` v2 file, a planning budget and a seed determine 25 two-axis actions.
The reference, native library and browser must agree on every action byte.
The release also needs a measured result for those exact weights in the pinned
simulator. Training and physics have separate reproducibility limits.

The [v1.1 controller](models/z96_motion.md) combines 94 learned visual
features with two motion coordinates. [RFC-0013](docs/rfcs/RFC-0013-motion-student.md)
defines its adaptation and paired continuation study. Use the original
v1.0 decision for the archived model only. The new model must pass its
own gate as well as preserving the old one.

## How to use this specification

Start with the [release criteria](docs/spec/00-overview.md#release-criteria).
The numbered chapters define the contracts. Accepted RFCs fix algorithms and
rollout details within those contracts. Change a conflicting contract and its
RFC together before changing behaviour. A newer decision must name its
predecessor. Existing code, examples and [baseline observations](docs/spec/11-baseline.md)
describe the starting point. Acceptance records a design decision, not its implementation.

## Contracts

| System | Operations | Verification |
| --- | --- | --- |
| [00 Scope and intent](docs/spec/00-overview.md) | [04 Errors and recovery](docs/spec/04-error-model.md) | [07 Tests and parity](docs/spec/07-testing-strategy.md) |
| [01 Architecture](docs/spec/01-architecture.md) | [05 Observability](docs/spec/05-observability.md) | [08 Performance budget](docs/spec/08-performance-budget.md) |
| [02 Public API](docs/spec/02-public-api.md) | [06 Security](docs/spec/06-security.md) | [09 Release policy](docs/spec/09-release-and-versioning.md) |
| [03 Data model](docs/spec/03-data-model.md) | [10 Glossary](docs/spec/10-glossary.md) | [11 Baseline and vectors](docs/spec/11-baseline.md) |

## Decision index

| RFC | Decision | Target |
| --- | --- | --- |
| [0001](docs/rfcs/RFC-0001-inputs-and-tasks.md) | Verified inputs and demonstration splits | v0.3 |
| [0002](docs/rfcs/RFC-0002-teacher-labels.md) | Teacher inference and resumable label shards | v0.4 |
| [0003](docs/rfcs/RFC-0003-student-training.md) | Projected targets and student optimisation | v0.4 |
| [0004](docs/rfcs/RFC-0004-integer-export.md) | Calibration and quantised export | v0.4 |
| [0005](docs/rfcs/RFC-0005-jepa-v2.md) | The bounded .jepa v2 container | v0.3 |
| [0006](docs/rfcs/RFC-0006-integer-planner.md) | Fixed-point prediction and seeded search | v0.3 |
| [0007](docs/rfcs/RFC-0007-runtime-interfaces.md) | Native and browser planner interfaces | v0.3 |
| [0008](docs/rfcs/RFC-0008-evaluation.md) | Closed-loop evaluation and paired outcomes | v1.0 |
| [0009](docs/rfcs/RFC-0009-pipeline-records.md) | Stage records, diagnostics and recovery | v0.4 |
| [0010](docs/rfcs/RFC-0010-browser-demo.md) | Offline simulation and interactive replay | v1.0 |
| [0011](docs/rfcs/RFC-0011-release-evidence.md) | Model promotion and measured reports | v1.0 |
| [0012](docs/rfcs/RFC-0012-delivery.md) | Build, verification and distribution | v1.0 |
| [0013](docs/rfcs/RFC-0013-motion-student.md) | Motion coordinates, paired evidence and replay | v1.1 |

Use the [implementation tracker](docs/roadmap/IMPLEMENTATION.md) to find
the issues for each [milestone](docs/spec/09-release-and-versioning.md#milestones),
their prerequisites and the [contract coverage map](docs/roadmap/IMPLEMENTATION.md#contract-coverage).
Each RFC lists its own closure tests and unresolved checks.
