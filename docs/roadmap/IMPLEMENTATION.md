# Implementation Tracker (2026-12-28)

[Specification PR #3](https://github.com/AbdelStark/tiny-jepa-pusht/pull/3) defines v1 at
[`a5ee928394`](https://github.com/AbdelStark/tiny-jepa-pusht/blob/a5ee928394fb6a2db9847b362a48e4cc86e5892c/SPEC.md). The [current index](../../SPEC.md)
links the contracts and decisions. The original v1.0 filing snapshot covers
75 implementation issues, 12 subsystem trackers and 123 direct dependencies.
Use the linked issues for current status. Each implementation issue covers
one reviewable change. The first RFC in each row identifies the owning
subsystem. Other RFCs describe contracts the change consumes or enforces.

[Setup and parity](#milestone-v03) · [Candidate](#milestone-v04) ·
[Release](#milestone-v10) · [Motion](#milestone-v11) · [Trackers](#tracking-issues) ·
[Contract coverage](#contract-coverage) · [Dependencies](#cross-cutting-dependencies)

[Milestones](../spec/09-release-and-versioning.md#milestones) group delivery.
A child can unblock work before its tracker closes. Close a tracker only after
its children pass a combined verification. Only direct dependencies appear
in the tables. The [dependency list](#cross-cutting-dependencies) gives the reasons.

**Starting points.** Restore the locked Python environment in [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17)
and define shared failures in [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16). Independent work can start on
numeric checks and the model reader ([#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18), [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19), [#20](https://github.com/AbdelStark/tiny-jepa-pusht/issues/20)),
documentation and private reporting ([#21](https://github.com/AbdelStark/tiny-jepa-pusht/issues/21), [#22](https://github.com/AbdelStark/tiny-jepa-pusht/issues/22), [#23](https://github.com/AbdelStark/tiny-jepa-pusht/issues/23), [#24](https://github.com/AbdelStark/tiny-jepa-pusht/issues/24))
and the asset review ([#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52)). Use the
[offline test path](../spec/07-testing-strategy.md#verification-tiers) for review.

**Release decisions.** [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67) records the reference host and
[#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52) records the distribution decision for each asset. Freeze
the candidate in [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) before measuring the comparison set
in [#83](https://github.com/AbdelStark/tiny-jepa-pusht/issues/83) or the test set in [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84).
A failed [promotion check](../rfcs/RFC-0011-release-evidence.md#promotion)
leaves [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) and [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90) open regardless of test coverage.

**Reading the tables.** p0 protects execution, evidence or publication.
p1 completes the required functionality and review gates. p2 covers smaller
supporting changes required for v1. Effort estimates are up to one contributor
day (s), two to three days (m) and four to five days (l). For a tracker the
estimate covers integration and review only. It excludes child work, approvals
and unattended compute time.

## Milestone: v0.3

[36 changes and 4 trackers](https://github.com/AbdelStark/tiny-jepa-pusht/milestone/1).

| # | Title | Area | Priority | Effort | RFC | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) | pipeline: Define typed stage failures and consistent command exits | pipeline | p0 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#diagnostics) | Open |
| [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) | release: Restore the locked CPU setup and verify simulator imports | release | p0 | s | [0012](../rfcs/RFC-0012-delivery.md#environment) | Open |
| [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18) | export: Unify folded QAT and export weight rounding | export | p1 | s | [0004](../rfcs/RFC-0004-integer-export.md#weight-grid), [0003](../rfcs/RFC-0003-student-training.md#network-and-objective) | Open |
| [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19) | format: Check tensor semantics before allocating the native model | format | p0 | l | [0005](../rfcs/RFC-0005-jepa-v2.md#validation), [0007](../rfcs/RFC-0007-runtime-interfaces.md#abi) | Open |
| [#20](https://github.com/AbdelStark/tiny-jepa-pusht/issues/20) | planner: Prove fixed-point rounding and accumulator bounds in both engines | planner | p1 | s | [0006](../rfcs/RFC-0006-integer-planner.md#arithmetic), [0005](../rfcs/RFC-0005-jepa-v2.md#validation) | Open |
| [#21](https://github.com/AbdelStark/tiny-jepa-pusht/issues/21) | release: Build the local documentation index and check contract links | release | p1 | m | [0012](../rfcs/RFC-0012-delivery.md#documentation) | Open |
| [#22](https://github.com/AbdelStark/tiny-jepa-pusht/issues/22) | release: Replace obsolete quickstarts with the verified v2 workflow | release | p1 | s | [0012](../rfcs/RFC-0012-delivery.md#documentation), [0005](../rfcs/RFC-0005-jepa-v2.md#wire-layout) | Open |
| [#23](https://github.com/AbdelStark/tiny-jepa-pusht/issues/23) | release: Document contribution, citation and compatibility rules | release | p2 | s | [0012](../rfcs/RFC-0012-delivery.md#documentation) | Open |
| [#24](https://github.com/AbdelStark/tiny-jepa-pusht/issues/24) | release: Establish a verified private vulnerability reporting route | release | p1 | s | [0012](../rfcs/RFC-0012-delivery.md#documentation) | Open |
| [#25](https://github.com/AbdelStark/tiny-jepa-pusht/issues/25) | data: Validate expert row layout before exposing episodes | data | p0 | s | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#source-validation), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#26](https://github.com/AbdelStark/tiny-jepa-pusht/issues/26) | export: Reject invalid multipliers, biases and Q16 action endpoints | export | p0 | s | [0004](../rfcs/RFC-0004-integer-export.md#conversion), [0005](../rfcs/RFC-0005-jepa-v2.md#validation) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27) | format: Validate the complete v2 graph in the Python reader | format | p0 | m | [0005](../rfcs/RFC-0005-jepa-v2.md#validation), [0009](../rfcs/RFC-0009-pipeline-records.md#diagnostics) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#28](https://github.com/AbdelStark/tiny-jepa-pusht/issues/28) | planner: Enforce latent shapes and exact residual arithmetic | planner | p1 | m | [0006](../rfcs/RFC-0006-integer-planner.md#graph-execution), [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) | pipeline: Confine pipeline outputs to an explicit checkout and work root | pipeline | p0 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#entry-points) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) | pipeline: Version artifact references and derive stable run identities | pipeline | p0 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31) | labels: Check RGB rendering and area resize at both resolutions | labels | p2 | s | [0002](../rfcs/RFC-0002-teacher-labels.md#teacher-boundary), [0008](../rfcs/RFC-0008-evaluation.md#protocol) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) |
| [#32](https://github.com/AbdelStark/tiny-jepa-pusht/issues/32) | demo: Guard simulator contact, settling and raster tolerances | demo | p2 | s | [0010](../rfcs/RFC-0010-browser-demo.md#simulation), [0008](../rfcs/RFC-0008-evaluation.md#protocol) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) |
| [#33](https://github.com/AbdelStark/tiny-jepa-pusht/issues/33) | release: Harden review workflows and separate offline verification | release | p0 | m | [0012](../rfcs/RFC-0012-delivery.md#review-gates), [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) |
| [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34) | bindings: Validate native planner arguments and publish atomic action files | bindings | p1 | s | [0007](../rfcs/RFC-0007-runtime-interfaces.md#native-command), [0009](../rfcs/RFC-0009-pipeline-records.md#diagnostics) | Open · blocked by [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19) |
| [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35) | format: Canonicalise v2 serialisation and prove byte accounting | format | p1 | m | [0005](../rfcs/RFC-0005-jepa-v2.md#byte-accounting), [0004](../rfcs/RFC-0004-integer-export.md#conversion) | Open · blocked by [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27) |
| [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) | planner: Preserve the exact random stream and final CEM mean | planner | p0 | m | [0006](../rfcs/RFC-0006-integer-planner.md#search), [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership) | Open · blocked by [#28](https://github.com/AbdelStark/tiny-jepa-pusht/issues/28) |
| [#37](https://github.com/AbdelStark/tiny-jepa-pusht/issues/37) | training: Validate and resolve the student recipe before loading data | training | p1 | m | [0003](../rfcs/RFC-0003-student-training.md#recipe), [0009](../rfcs/RFC-0009-pipeline-records.md#entry-points) | Open · blocked by [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) |
| [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38) | pipeline: Enforce stage-specific arguments and diagnostic routing | pipeline | p1 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#entry-points), [0008](../rfcs/RFC-0008-evaluation.md#policies) | Open · blocked by [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) |
| [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) | data: Persist a disjoint split keyed by source demonstration | data | p0 | m | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#source-validation), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#25](https://github.com/AbdelStark/tiny-jepa-pusht/issues/25), [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) |
| [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) | pipeline: Publish stage outputs atomically and protect completed runs | pipeline | p0 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29), [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) |
| [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41) | release: Type-check public Python signatures and artifact validators | release | p1 | m | [0012](../rfcs/RFC-0012-delivery.md#review-gates), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17), [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) |
| [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) | bindings: Harden ABI allocation, error and budget handling | bindings | p0 | m | [0007](../rfcs/RFC-0007-runtime-interfaces.md#abi), [0006](../rfcs/RFC-0006-integer-planner.md#search) | Open · blocked by [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19), [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) |
| [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43) | bindings: Freeze versioned raw-frame and pose golden vectors | bindings | p1 | m | [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance), [0006](../rfcs/RFC-0006-integer-planner.md#search), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30), [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35), [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) |
| [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44) | data: Freeze task order and reject incompatible evaluation draws | data | p0 | m | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#task-order), [0008](../rfcs/RFC-0008-evaluation.md#protocol) | Open · blocked by [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) |
| [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45) | data: Separate student and teacher action normalisation | data | p0 | s | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#action-statistics), [0003](../rfcs/RFC-0003-student-training.md#windows-and-projection), [0008](../rfcs/RFC-0008-evaluation.md#policies) | Open · blocked by [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) |
| [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46) | data: Verify all seven downloads before replacing cached inputs | data | p0 | m | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#pins), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) |
| [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) | bindings: Validate native array buffers and close model handles safely | bindings | p0 | m | [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership), [0006](../rfcs/RFC-0006-integer-planner.md#graph-execution) | Open · blocked by [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) |
| [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) | bindings: Guard browser buffers and free partial runtime allocations | bindings | p0 | m | [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership), [0010](../rfcs/RFC-0010-browser-demo.md#worker-protocol) | Open · blocked by [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) |
| [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) | labels: Restrict teacher loading and verify frozen inference | labels | p0 | m | [0002](../rfcs/RFC-0002-teacher-labels.md#teacher-boundary), [0001](../rfcs/RFC-0001-inputs-and-tasks.md#pins) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17), [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46) |
| [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50) | format: Compare rejection of re-digested invalid v2 fixtures | format | p1 | m | [0005](../rfcs/RFC-0005-jepa-v2.md#testing-strategy), [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance) | Open · blocked by [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27), [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) |
| [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) | bindings: Compare full plans on native and both browser builds | bindings | p0 | l | [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance), [0006](../rfcs/RFC-0006-integer-planner.md#search), [0012](../rfcs/RFC-0012-delivery.md#review-gates) | Open · blocked by [#20](https://github.com/AbdelStark/tiny-jepa-pusht/issues/20), [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34), [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43), [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47), [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50) |
| [#4](https://github.com/AbdelStark/tiny-jepa-pusht/issues/4) | [Tracking] Verified inputs and demonstration splits | data | p0 | m | [0001](../rfcs/RFC-0001-inputs-and-tasks.md#proposed-design) | Open · 5 children |
| [#8](https://github.com/AbdelStark/tiny-jepa-pusht/issues/8) | [Tracking] The bounded .jepa v2 container | format | p0 | m | [0005](../rfcs/RFC-0005-jepa-v2.md#proposed-design) | Open · 4 children |
| [#9](https://github.com/AbdelStark/tiny-jepa-pusht/issues/9) | [Tracking] Fixed-point prediction and seeded search | planner | p0 | m | [0006](../rfcs/RFC-0006-integer-planner.md#proposed-design) | Open · 3 children |
| [#10](https://github.com/AbdelStark/tiny-jepa-pusht/issues/10) | [Tracking] Native and browser planner interfaces | bindings | p0 | m | [0007](../rfcs/RFC-0007-runtime-interfaces.md#proposed-design) | Open · 6 children |

## Milestone: v0.4

[30 changes and 4 trackers](https://github.com/AbdelStark/tiny-jepa-pusht/milestone/2).

| # | Title | Area | Priority | Effort | RFC | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52) | release: Verify distribution rights and carry upstream notices | release | p0 | m | [0012](../rfcs/RFC-0012-delivery.md#distribution), [0010](../rfcs/RFC-0010-browser-demo.md#bundle) | Open |
| [#53](https://github.com/AbdelStark/tiny-jepa-pusht/issues/53) | evaluation: Validate paired outcomes and recompute interval edge cases | evaluation | p1 | s | [0008](../rfcs/RFC-0008-evaluation.md#statistics) | Open · blocked by [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) |
| [#54](https://github.com/AbdelStark/tiny-jepa-pusht/issues/54) | evaluation: Pin simulator reset, goal and terminal semantics | evaluation | p0 | m | [0008](../rfcs/RFC-0008-evaluation.md#protocol), [0002](../rfcs/RFC-0002-teacher-labels.md#teacher-boundary) | Open · blocked by [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31) |
| [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) | pipeline: Emit ordered stage events and redact operational diagnostics | pipeline | p1 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#diagnostics), [0003](../rfcs/RFC-0003-student-training.md#lifecycle), [0008](../rfcs/RFC-0008-evaluation.md#result-record) | Open · blocked by [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30), [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38) |
| [#56](https://github.com/AbdelStark/tiny-jepa-pusht/issues/56) | evaluation: Track independent student queues and replan seeds per task | evaluation | p0 | m | [0008](../rfcs/RFC-0008-evaluation.md#policies), [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership) | Open · blocked by [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44), [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) |
| [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57) | release: Build installable packages and verify them outside the checkout | release | p1 | l | [0012](../rfcs/RFC-0012-delivery.md#distribution), [0007](../rfcs/RFC-0007-runtime-interfaces.md#abi) | Open · blocked by [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17), [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47), [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52) |
| [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58) | demo: Validate model, module and task identities before demo startup | demo | p0 | m | [0010](../rfcs/RFC-0010-browser-demo.md#bundle), [0001](../rfcs/RFC-0001-inputs-and-tasks.md#task-order), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40), [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44), [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) |
| [#59](https://github.com/AbdelStark/tiny-jepa-pusht/issues/59) | demo: Cancel stale worker requests and isolate episode generations | demo | p1 | m | [0010](../rfcs/RFC-0010-browser-demo.md#worker-protocol), [0007](../rfcs/RFC-0007-runtime-interfaces.md#budget-and-ownership) | Open · blocked by [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) |
| [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) | labels: Make label generation ordered and bounded across workers | labels | p1 | m | [0002](../rfcs/RFC-0002-teacher-labels.md#row-plan), [0001](../rfcs/RFC-0001-inputs-and-tasks.md#source-validation) | Open · blocked by [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31), [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39), [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) |
| [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61) | evaluation: Record comparable teacher and zero-action controls | evaluation | p1 | m | [0008](../rfcs/RFC-0008-evaluation.md#policies), [0001](../rfcs/RFC-0001-inputs-and-tasks.md#action-statistics), [0002](../rfcs/RFC-0002-teacher-labels.md#teacher-boundary) | Open · blocked by [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45), [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) |
| [#62](https://github.com/AbdelStark/tiny-jepa-pusht/issues/62) | demo: Make replay controls and latent diagnostics keyboard accessible | demo | p1 | m | [0010](../rfcs/RFC-0010-browser-demo.md#interaction) | Open · blocked by [#59](https://github.com/AbdelStark/tiny-jepa-pusht/issues/59) |
| [#63](https://github.com/AbdelStark/tiny-jepa-pusht/issues/63) | labels: Resume labelling from verified shard receipts | labels | p1 | m | [0002](../rfcs/RFC-0002-teacher-labels.md#shard-commit), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) |
| [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) | evaluation: Persist ordered outcomes and reproducible evaluation records | evaluation | p0 | l | [0008](../rfcs/RFC-0008-evaluation.md#result-record), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#53](https://github.com/AbdelStark/tiny-jepa-pusht/issues/53), [#54](https://github.com/AbdelStark/tiny-jepa-pusht/issues/54), [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55), [#56](https://github.com/AbdelStark/tiny-jepa-pusht/issues/56), [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61) |
| [#65](https://github.com/AbdelStark/tiny-jepa-pusht/issues/65) | release: Benchmark native and module plans with fixed byte inputs | release | p1 | m | [0012](../rfcs/RFC-0012-delivery.md#review-gates), [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance) | Open · blocked by [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) |
| [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) | training: Reject misaligned trajectories in the training window loader | training | p0 | m | [0003](../rfcs/RFC-0003-student-training.md#windows-and-projection), [0002](../rfcs/RFC-0002-teacher-labels.md#shard-commit), [0001](../rfcs/RFC-0001-inputs-and-tasks.md#action-statistics) | Open · blocked by [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45), [#63](https://github.com/AbdelStark/tiny-jepa-pusht/issues/63) |
| [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67) | release: Qualify the reference host against the pinned control workload | release | p0 | s | [0012](../rfcs/RFC-0012-delivery.md#open-questions) | Open · blocked by [#65](https://github.com/AbdelStark/tiny-jepa-pusht/issues/65) |
| [#68](https://github.com/AbdelStark/tiny-jepa-pusht/issues/68) | labels: Produce and audit the 36-shard release label prefix | labels | p1 | m | [0002](../rfcs/RFC-0002-teacher-labels.md#shard-commit), [0003](../rfcs/RFC-0003-student-training.md#windows-and-projection), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55), [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) |
| [#69](https://github.com/AbdelStark/tiny-jepa-pusht/issues/69) | training: Persist the training-only projection and its numerical checks | training | p1 | m | [0003](../rfcs/RFC-0003-student-training.md#windows-and-projection), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) |
| [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) | training: Make student updates deterministic and fail before invalid steps | training | p1 | m | [0003](../rfcs/RFC-0003-student-training.md#network-and-objective), [0004](../rfcs/RFC-0004-integer-export.md#weight-grid) | Open · blocked by [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18), [#37](https://github.com/AbdelStark/tiny-jepa-pusht/issues/37), [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) |
| [#71](https://github.com/AbdelStark/tiny-jepa-pusht/issues/71) | export: Bound calibration and reproduce the exact rollout sample | export | p1 | m | [0004](../rfcs/RFC-0004-integer-export.md#calibration), [0003](../rfcs/RFC-0003-student-training.md#windows-and-projection) | Open · blocked by [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18), [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) |
| [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72) | training: Bind float and fused checkpoints to their run and projection | training | p0 | m | [0003](../rfcs/RFC-0003-student-training.md#lifecycle), [0004](../rfcs/RFC-0004-integer-export.md#weight-grid), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18), [#69](https://github.com/AbdelStark/tiny-jepa-pusht/issues/69) |
| [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73) | training: Batch dev validation and preserve complete phase metrics | training | p1 | m | [0003](../rfcs/RFC-0003-student-training.md#lifecycle), [0009](../rfcs/RFC-0009-pipeline-records.md#diagnostics) | Open · blocked by [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55), [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) |
| [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) | export: Record per-layer scales and integer saturation diagnostics | export | p1 | m | [0004](../rfcs/RFC-0004-integer-export.md#scale-record), [0005](../rfcs/RFC-0005-jepa-v2.md#byte-accounting), [0006](../rfcs/RFC-0006-integer-planner.md#graph-execution) | Open · blocked by [#26](https://github.com/AbdelStark/tiny-jepa-pusht/issues/26), [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35), [#71](https://github.com/AbdelStark/tiny-jepa-pusht/issues/71) |
| [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) | training: Exercise the complete miniature training and export path offline | training | p1 | m | [0003](../rfcs/RFC-0003-student-training.md#testing-strategy), [0002](../rfcs/RFC-0002-teacher-labels.md#shard-commit), [0004](../rfcs/RFC-0004-integer-export.md#scale-record), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47), [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72), [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73), [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) |
| [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) | evidence: Bind exported graphs to a verifiable model registry | evidence | p0 | m | [0011](../rfcs/RFC-0011-release-evidence.md#registry), [0004](../rfcs/RFC-0004-integer-export.md#scale-record), [0009](../rfcs/RFC-0009-pipeline-records.md#commit-protocol) | Open · blocked by [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55), [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72), [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) |
| [#77](https://github.com/AbdelStark/tiny-jepa-pusht/issues/77) | training: Train the release student and retain reproducible run evidence | training | p0 | l | [0003](../rfcs/RFC-0003-student-training.md#lifecycle), [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#68](https://github.com/AbdelStark/tiny-jepa-pusht/issues/68), [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) |
| [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) | evidence: Recompute promotion predicates from ordered evidence | evidence | p0 | l | [0011](../rfcs/RFC-0011-release-evidence.md#promotion), [0008](../rfcs/RFC-0008-evaluation.md#statistics), [0009](../rfcs/RFC-0009-pipeline-records.md#identity) | Open · blocked by [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64), [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) |
| [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79) | evidence: Generate reproducible measured tables and the size figure | evidence | p1 | m | [0011](../rfcs/RFC-0011-release-evidence.md#reports), [0012](../rfcs/RFC-0012-delivery.md#documentation) | Open · blocked by [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) |
| [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) | evidence: Export, validate and freeze the development candidate | evidence | p0 | m | [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order), [0004](../rfcs/RFC-0004-integer-export.md#calibration), [0008](../rfcs/RFC-0008-evaluation.md#result-record) | Open · blocked by [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51), [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52), [#77](https://github.com/AbdelStark/tiny-jepa-pusht/issues/77), [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) |
| [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81) | release: Exercise positive and negative evidence paths in offline CI | release | p1 | m | [0012](../rfcs/RFC-0012-delivery.md#review-gates), [0011](../rfcs/RFC-0011-release-evidence.md#promotion) | Open · blocked by [#33](https://github.com/AbdelStark/tiny-jepa-pusht/issues/33), [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79) |
| [#5](https://github.com/AbdelStark/tiny-jepa-pusht/issues/5) | [Tracking] Teacher inference and resumable label shards | labels | p1 | m | [0002](../rfcs/RFC-0002-teacher-labels.md#proposed-design) | Open · 5 children |
| [#6](https://github.com/AbdelStark/tiny-jepa-pusht/issues/6) | [Tracking] Projected targets and student optimisation | training | p1 | l | [0003](../rfcs/RFC-0003-student-training.md#proposed-design) | Open · 8 children |
| [#7](https://github.com/AbdelStark/tiny-jepa-pusht/issues/7) | [Tracking] Calibration and quantised export | export | p1 | m | [0004](../rfcs/RFC-0004-integer-export.md#proposed-design) | Open · 4 children |
| [#12](https://github.com/AbdelStark/tiny-jepa-pusht/issues/12) | [Tracking] Stage records, diagnostics and recovery | pipeline | p1 | m | [0009](../rfcs/RFC-0009-pipeline-records.md#proposed-design) | Open · 6 children |

## Milestone: v1.0

[9 changes and 4 trackers](https://github.com/AbdelStark/tiny-jepa-pusht/milestone/3).

| # | Title | Area | Priority | Effort | RFC | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82) | demo: Exercise the served demo through failure and recovery | demo | p1 | m | [0010](../rfcs/RFC-0010-browser-demo.md#testing-strategy), [0012](../rfcs/RFC-0012-delivery.md#review-gates) | Open · blocked by [#32](https://github.com/AbdelStark/tiny-jepa-pusht/issues/32), [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58), [#62](https://github.com/AbdelStark/tiny-jepa-pusht/issues/62) |
| [#83](https://github.com/AbdelStark/tiny-jepa-pusht/issues/83) | evaluation: Measure three systems on the frozen 50-task comparison set | evaluation | p1 | s | [0008](../rfcs/RFC-0008-evaluation.md#protocol), [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order) | Open · blocked by [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) |
| [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84) | evaluation: Measure the frozen student and control on all 500 test tasks | evaluation | p1 | s | [0008](../rfcs/RFC-0008-evaluation.md#result-record), [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order) | Open · blocked by [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) |
| [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) | evidence: Verify the measured candidate and publish its evidence card | evidence | p0 | m | [0011](../rfcs/RFC-0011-release-evidence.md#promotion), [0008](../rfcs/RFC-0008-evaluation.md#statistics) | Open · blocked by [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79), [#83](https://github.com/AbdelStark/tiny-jepa-pusht/issues/83), [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84) |
| [#86](https://github.com/AbdelStark/tiny-jepa-pusht/issues/86) | demo: Stage the verified controller and rebuild the static bundle | demo | p1 | m | [0010](../rfcs/RFC-0010-browser-demo.md#bundle), [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order), [0007](../rfcs/RFC-0007-runtime-interfaces.md#conformance) | Open · blocked by [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82), [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) |
| [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) | release: Record candidate timing and memory against the qualified control | release | p0 | m | [0012](../rfcs/RFC-0012-delivery.md#open-questions), [0011](../rfcs/RFC-0011-release-evidence.md#measurement-order) | Open · blocked by [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67), [#86](https://github.com/AbdelStark/tiny-jepa-pusht/issues/86) |
| [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) | release: Fail release verification on stale, incomplete or unsafe artifacts | release | p0 | l | [0012](../rfcs/RFC-0012-delivery.md#distribution), [0011](../rfcs/RFC-0011-release-evidence.md#promotion), [0010](../rfcs/RFC-0010-browser-demo.md#bundle) | Open · blocked by [#21](https://github.com/AbdelStark/tiny-jepa-pusht/issues/21), [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41), [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57), [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81), [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) |
| [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89) | release: Automate reviewed tag publication and static rollback | release | p0 | m | [0012](../rfcs/RFC-0012-delivery.md#distribution), [0011](../rfcs/RFC-0011-release-evidence.md#promotion) | Open · blocked by [#24](https://github.com/AbdelStark/tiny-jepa-pusht/issues/24), [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) |
| [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90) | release: Publish v1.0.0 from the reviewed release inventory | release | p0 | s | [0012](../rfcs/RFC-0012-delivery.md#distribution), [0011](../rfcs/RFC-0011-release-evidence.md#promotion) | Open · blocked by [#22](https://github.com/AbdelStark/tiny-jepa-pusht/issues/22), [#23](https://github.com/AbdelStark/tiny-jepa-pusht/issues/23), [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89) |
| [#11](https://github.com/AbdelStark/tiny-jepa-pusht/issues/11) | [Tracking] Closed-loop evaluation and paired outcomes | evaluation | p0 | l | [0008](../rfcs/RFC-0008-evaluation.md#proposed-design) | Open · 7 children |
| [#13](https://github.com/AbdelStark/tiny-jepa-pusht/issues/13) | [Tracking] Offline simulation and interactive replay | demo | p1 | m | [0010](../rfcs/RFC-0010-browser-demo.md#proposed-design) | Open · 6 children |
| [#14](https://github.com/AbdelStark/tiny-jepa-pusht/issues/14) | [Tracking] Model promotion and measured reports | evidence | p0 | m | [0011](../rfcs/RFC-0011-release-evidence.md#proposed-design) | Open · 5 children |
| [#15](https://github.com/AbdelStark/tiny-jepa-pusht/issues/15) | [Tracking] Build, verification and distribution | release | p0 | l | [0012](../rfcs/RFC-0012-delivery.md#proposed-design) | Open · 16 children |

## Milestone: v1.1

[PR #94](https://github.com/AbdelStark/tiny-jepa-pusht/pull/94) adds [RFC-0013](../rfcs/RFC-0013-motion-student.md)
and six implementation issues. [The subsystem tracker](https://github.com/AbdelStark/tiny-jepa-pusht/issues/101)
records acceptance through deployment. The older tables remain the v1.0 filing
snapshot. Follow the status links for current results.

| # | Title | Area | Priority | Effort | RFC | Status |
| --- | --- | --- | --- | --- | --- | --- |
| [#95](https://github.com/AbdelStark/tiny-jepa-pusht/issues/95) | training: Adapt two motion coordinates and export the v2 controller | training | p0 | l | 0013, 0003, 0004 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/95) |
| [#96](https://github.com/AbdelStark/tiny-jepa-pusht/issues/96) | evaluation: Reconstruct additional episodes and reachable push goals | evaluation | p0 | m | 0013, 0001, 0008 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/96) |
| [#97](https://github.com/AbdelStark/tiny-jepa-pusht/issues/97) | evaluation: Replay paired controller ablations and forecast interventions | evaluation | p0 | m | 0013, 0006, 0008 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/97) |
| [#98](https://github.com/AbdelStark/tiny-jepa-pusht/issues/98) | evidence: Verify the paired gate and render both controller tables | evidence | p0 | m | 0013, 0009, 0011 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/98) |
| [#99](https://github.com/AbdelStark/tiny-jepa-pusht/issues/99) | demo: Publish the motion planner and compare all 50 paired replays | demo | p1 | m | 0013, 0007, 0010 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/99) |
| [#100](https://github.com/AbdelStark/tiny-jepa-pusht/issues/100) | release: Qualify, sign and deploy the v1.1.0 inventory | release | p0 | m | 0013, 0012 | [View](https://github.com/AbdelStark/tiny-jepa-pusht/issues/100) |

### Motion dependencies

- [#95](https://github.com/AbdelStark/tiny-jepa-pusht/issues/95) blocks [#97](https://github.com/AbdelStark/tiny-jepa-pusht/issues/97) because it supplies the graph and ablation weights.
- [#96](https://github.com/AbdelStark/tiny-jepa-pusht/issues/96) blocks [#97](https://github.com/AbdelStark/tiny-jepa-pusht/issues/97) because it pins both ordered cohorts and goals.
- [#97](https://github.com/AbdelStark/tiny-jepa-pusht/issues/97) blocks [#98](https://github.com/AbdelStark/tiny-jepa-pusht/issues/98) because it establishes each ordered run and forecast.
- [#98](https://github.com/AbdelStark/tiny-jepa-pusht/issues/98) blocks [#99](https://github.com/AbdelStark/tiny-jepa-pusht/issues/99) because it provides the validated site comparison and model receipt.
- [#99](https://github.com/AbdelStark/tiny-jepa-pusht/issues/99) blocks [#100](https://github.com/AbdelStark/tiny-jepa-pusht/issues/100) because it completes the release bundle and runtime parity checks.
- All six checks must pass before [#101](https://github.com/AbdelStark/tiny-jepa-pusht/issues/101) closes. [Reproduction steps](../REPRODUCE.md#motion-student) and [validation matrix](VALIDATION.md#motion-release) define the evidence.

## Tracking Issues

- [#101](https://github.com/AbdelStark/tiny-jepa-pusht/issues/101) [Tracking] Motion student and paired Push-T evaluation

Each checklist owns its linked children. A change that implements several
RFCs has one parent and carries a label for every linked RFC.

- [#4](https://github.com/AbdelStark/tiny-jepa-pusht/issues/4) [Tracking] Verified inputs and demonstration splits · 5 changes · v0.3
- [#5](https://github.com/AbdelStark/tiny-jepa-pusht/issues/5) [Tracking] Teacher inference and resumable label shards · 5 changes · v0.4
- [#6](https://github.com/AbdelStark/tiny-jepa-pusht/issues/6) [Tracking] Projected targets and student optimisation · 8 changes · v0.4
- [#7](https://github.com/AbdelStark/tiny-jepa-pusht/issues/7) [Tracking] Calibration and quantised export · 4 changes · v0.4
- [#8](https://github.com/AbdelStark/tiny-jepa-pusht/issues/8) [Tracking] The bounded .jepa v2 container · 4 changes · v0.3
- [#9](https://github.com/AbdelStark/tiny-jepa-pusht/issues/9) [Tracking] Fixed-point prediction and seeded search · 3 changes · v0.3
- [#10](https://github.com/AbdelStark/tiny-jepa-pusht/issues/10) [Tracking] Native and browser planner interfaces · 6 changes · v0.3
- [#11](https://github.com/AbdelStark/tiny-jepa-pusht/issues/11) [Tracking] Closed-loop evaluation and paired outcomes · 7 changes · v1.0
- [#12](https://github.com/AbdelStark/tiny-jepa-pusht/issues/12) [Tracking] Stage records, diagnostics and recovery · 6 changes · v0.4
- [#13](https://github.com/AbdelStark/tiny-jepa-pusht/issues/13) [Tracking] Offline simulation and interactive replay · 6 changes · v1.0
- [#14](https://github.com/AbdelStark/tiny-jepa-pusht/issues/14) [Tracking] Model promotion and measured reports · 5 changes · v1.0
- [#15](https://github.com/AbdelStark/tiny-jepa-pusht/issues/15) [Tracking] Build, verification and distribution · 16 changes · v1.0

## Contract coverage

Use this index for requirements shared across areas. The subsystem
checklists cover the individual algorithms and rollout steps.

| Chapter | Implementation and verification |
| --- | --- |
| [00 Scope](../spec/00-overview.md#release-criteria) | Freeze identities and the pass rule [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80), [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78). Preserve failed trials and reject unsupported claims [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84), [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85). |
| [01 Architecture](../spec/01-architecture.md#change-impact) | Enforce [stage boundaries](../spec/01-architecture.md#isolation-rules) [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29), [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38), [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75). Invalidate stale parents and recover complete stages [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30), [#63](https://github.com/AbdelStark/tiny-jepa-pusht/issues/63), [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40). |
| [02 Public API](../spec/02-public-api.md#stability-boundary) | Check Python and native contracts [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41), [#28](https://github.com/AbdelStark/tiny-jepa-pusht/issues/28), [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47), [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42), module and commands [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48), [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34), [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38), [standalone replay](../spec/02-public-api.md#minimal-replay) [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57). |
| [03 Data model](../spec/03-data-model.md#notation) | Validate artifact identities [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30), [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76), [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) and [tensor inventory](../rfcs/RFC-0005-jepa-v2.md#tensor-inventory) [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27), [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19), [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35). |
| [04 Errors](../spec/04-error-model.md#failure-catalogue) | Map exceptions and exits [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16), [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34). Preserve the cause during cancellation and cleanup [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40), [#54](https://github.com/AbdelStark/tiny-jepa-pusht/issues/54), [#59](https://github.com/AbdelStark/tiny-jepa-pusht/issues/59). |
| [05 Observability](../spec/05-observability.md#redaction) | Check streams and redaction [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55), [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46), training and clipping [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73), [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74), timing units and reported values [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61), [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64), [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79). |
| [06 Security](../spec/06-security.md#trust-model) | Confine paths and verify inputs [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29), [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46), [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49), [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72). Guard buffers, static delivery and private reporting [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42), [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48), [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58), [#24](https://github.com/AbdelStark/tiny-jepa-pusht/issues/24). |
| [07 Testing](../spec/07-testing-strategy.md#verification-tiers) | Run the miniature pipeline and evidence matrix [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75), [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81). Exercise invalid files, the [random stream](../rfcs/RFC-0006-integer-planner.md#random-stream), frame vectors, committed and rebuilt parity, and the served page [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50), [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36), [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43), [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51), [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82). |
| [08 Performance](../spec/08-performance-budget.md#workload) | Preflight research resources [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60), [#37](https://github.com/AbdelStark/tiny-jepa-pusht/issues/37). Compare verified control and candidate distributions [#65](https://github.com/AbdelStark/tiny-jepa-pusht/issues/65), [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67), [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) against [the initial probe](../spec/11-baseline.md#timing-probe). |
| [09 Release](../spec/09-release-and-versioning.md#compatibility) | Document contribution, version and correction policy [#23](https://github.com/AbdelStark/tiny-jepa-pusht/issues/23). Check rights, package inventory, rollback and publication [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52), [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57), [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88), [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89), [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90). |
| [10 Glossary](../spec/10-glossary.md) | Use consistent terms in setup, model claims, demo diagnostics and measured tables [#22](https://github.com/AbdelStark/tiny-jepa-pusht/issues/22), [#62](https://github.com/AbdelStark/tiny-jepa-pusht/issues/62), [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79), [#21](https://github.com/AbdelStark/tiny-jepa-pusht/issues/21). |
| [11 Baseline](../spec/11-baseline.md#environment) | Reproduce installation [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17), [task identities](../spec/11-baseline.md#protocol-compatibility) [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44), [#53](https://github.com/AbdelStark/tiny-jepa-pusht/issues/53) and the [integer vector](../spec/11-baseline.md#integer-vector) [#20](https://github.com/AbdelStark/tiny-jepa-pusht/issues/20), [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43). |

## Cross-Cutting Dependencies

Grouped by the area providing the prerequisite. This includes dependencies
within a single subsystem so each edge has one stated reason. Tracker
checklists record membership separately.

### Data

- [#25](https://github.com/AbdelStark/tiny-jepa-pusht/issues/25) blocks [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) because split membership needs a validated source-demo column.
- [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) blocks [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44) because eligible pair indices depend on frozen membership.
- [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) blocks [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45) because student transition membership comes from the approved train group.
- [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) blocks [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) because only training and development episodes may enter the queue.
- [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44) blocks [#56](https://github.com/AbdelStark/tiny-jepa-pusht/issues/56) because seed identities require checked episode and start pairs.
- [#44](https://github.com/AbdelStark/tiny-jepa-pusht/issues/44) blocks [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58) because the demo subset must be selected from the exact test order.
- [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45) blocks [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61) because only the teacher may use all-demo action statistics.
- [#45](https://github.com/AbdelStark/tiny-jepa-pusht/issues/45) blocks [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) because blocks must use train-only statistics.
- [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46) blocks [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) because the loader must consume verified weights and config.

### Labels

- [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31) blocks [#54](https://github.com/AbdelStark/tiny-jepa-pusht/issues/54) because first observation and goal must reuse checked state rendering.
- [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31) blocks [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) because workers must use the checked renderer.
- [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) blocks [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) because ordered batching requires the frozen teacher contract.
- [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) blocks [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61) because the measured comparison must use the verified frozen checkpoint.
- [#60](https://github.com/AbdelStark/tiny-jepa-pusht/issues/60) blocks [#63](https://github.com/AbdelStark/tiny-jepa-pusht/issues/63) because the receipt must describe the actual row and batch plan.
- [#63](https://github.com/AbdelStark/tiny-jepa-pusht/issues/63) blocks [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) because window indexing assumes an exact checked row plan.
- [#68](https://github.com/AbdelStark/tiny-jepa-pusht/issues/68) blocks [#77](https://github.com/AbdelStark/tiny-jepa-pusht/issues/77) because the full run requires the audited teacher targets.

### Training

- [#37](https://github.com/AbdelStark/tiny-jepa-pusht/issues/37) blocks [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) because the trainer needs a typed resolved schedule.
- [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) blocks [#68](https://github.com/AbdelStark/tiny-jepa-pusht/issues/68) because the receipt audit checks exact contiguous training and development windows.
- [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) blocks [#69](https://github.com/AbdelStark/tiny-jepa-pusht/issues/69) because the projection must consume the validated training frame mask.
- [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) blocks [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) because the optimisation loop consumes checked training frames and five-block windows.
- [#66](https://github.com/AbdelStark/tiny-jepa-pusht/issues/66) blocks [#71](https://github.com/AbdelStark/tiny-jepa-pusht/issues/71) because calibration starts require checked training-only blocks.
- [#69](https://github.com/AbdelStark/tiny-jepa-pusht/issues/69) blocks [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72) because the checkpoint must identify persisted target coordinates.
- [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) blocks [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73) because the metric reducer needs phase-specific loss and pre-clip gradient values.
- [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72) blocks [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) because the smoke run reloads both float and fused states.
- [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72) blocks [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) because the registry must bind the trained fusion state and target basis.
- [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73) blocks [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) because the regression checks complete phase and validation records.
- [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) blocks [#77](https://github.com/AbdelStark/tiny-jepa-pusht/issues/77) because the full run follows the offline training and export regression.
- [#77](https://github.com/AbdelStark/tiny-jepa-pusht/issues/77) blocks [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) because the release export must consume the audited final student.

### Export

- [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18) blocks [#70](https://github.com/AbdelStark/tiny-jepa-pusht/issues/70) because QAT must use the same clipping and tie rules as export.
- [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18) blocks [#71](https://github.com/AbdelStark/tiny-jepa-pusht/issues/71) because measurements use the same fake-quantised filters as export.
- [#18](https://github.com/AbdelStark/tiny-jepa-pusht/issues/18) blocks [#72](https://github.com/AbdelStark/tiny-jepa-pusht/issues/72) because reload must restore the exact folded fake-weight mode.
- [#26](https://github.com/AbdelStark/tiny-jepa-pusht/issues/26) blocks [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) because counts must use valid deployed multipliers.
- [#71](https://github.com/AbdelStark/tiny-jepa-pusht/issues/71) blocks [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) because scale provenance needs the exact measured domains.
- [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) blocks [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) because the integration path must inspect the exported scale and clip evidence.
- [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) blocks [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) because export must provide the complete scale and saturation record.

### Format

- [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19) blocks [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34) because the CLI must use the bounded native graph reader.
- [#19](https://github.com/AbdelStark/tiny-jepa-pusht/issues/19) blocks [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) because handle construction must call the bounded native parser.
- [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27) blocks [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35) because canonical output must pass the shared shape and range checks.
- [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27) blocks [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50) because the reference must expose the common rejection classes.
- [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35) blocks [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43) because fixtures need stable model bytes.
- [#35](https://github.com/AbdelStark/tiny-jepa-pusht/issues/35) blocks [#74](https://github.com/AbdelStark/tiny-jepa-pusht/issues/74) because the audit must reload the canonical exported graph.
- [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50) blocks [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) because the parity entry point must run the shared rejection vectors.

### Planner

- [#20](https://github.com/AbdelStark/tiny-jepa-pusht/issues/20) blocks [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) because all plan checks rely on verified rounding and accumulator bounds.
- [#28](https://github.com/AbdelStark/tiny-jepa-pusht/issues/28) blocks [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) because search results must expose complete typed trajectories.
- [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) blocks [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) because entry validation must forward the same effective CEM limits.
- [#36](https://github.com/AbdelStark/tiny-jepa-pusht/issues/36) blocks [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43) because expected plans must come from the checked independent solver.

### Bindings

- [#34](https://github.com/AbdelStark/tiny-jepa-pusht/issues/34) blocks [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) because the native executable must expose the same action file contract.
- [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) blocks [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) because the wrapper needs stable info, allocation and error semantics.
- [#42](https://github.com/AbdelStark/tiny-jepa-pusht/issues/42) blocks [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) because the host needs checked allocator, status and model-info contracts.
- [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43) blocks [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) because all hosts must consume identical reviewed expected fields.
- [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) blocks [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) because the native harness needs validated public arrays.
- [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) blocks [#56](https://github.com/AbdelStark/tiny-jepa-pusht/issues/56) because threaded solves depend on validated shared native ownership.
- [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) blocks [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57) because the installed planner needs explicit library selection.
- [#47](https://github.com/AbdelStark/tiny-jepa-pusht/issues/47) blocks [#75](https://github.com/AbdelStark/tiny-jepa-pusht/issues/75) because the second engine must return verified complete plans.
- [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) blocks [#50](https://github.com/AbdelStark/tiny-jepa-pusht/issues/50) because the module loader must surface stable errors and release failed allocations.
- [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) blocks [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58) because the validated module must use bounded browser buffers.
- [#48](https://github.com/AbdelStark/tiny-jepa-pusht/issues/48) blocks [#59](https://github.com/AbdelStark/tiny-jepa-pusht/issues/59) because worker shutdown must dispose actual runtime and simulator resources.
- [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) blocks [#65](https://github.com/AbdelStark/tiny-jepa-pusht/issues/65) because the benchmark must verify exact identities and outputs before accepting timing.
- [#51](https://github.com/AbdelStark/tiny-jepa-pusht/issues/51) blocks [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) because the candidate must reproduce verified raw-frame plans.

### Evaluation

- [#53](https://github.com/AbdelStark/tiny-jepa-pusht/issues/53) blocks [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) because the record validator must recompute intervals and grouped counts.
- [#54](https://github.com/AbdelStark/tiny-jepa-pusht/issues/54) blocks [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) because the result must carry verified simulator outcomes.
- [#56](https://github.com/AbdelStark/tiny-jepa-pusht/issues/56) blocks [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) because student settings and plan times must be task-stable.
- [#61](https://github.com/AbdelStark/tiny-jepa-pusht/issues/61) blocks [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) because control records need honest timing and scaler fields.
- [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) blocks [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) because the gate needs validated ordered task, control and model outcomes.
- [#83](https://github.com/AbdelStark/tiny-jepa-pusht/issues/83) blocks [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) because coverage requires three official control and model records.
- [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84) blocks [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) because usefulness requires the paired test outcomes.

### Pipeline

- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#25](https://github.com/AbdelStark/tiny-jepa-pusht/issues/25) because the loader must distinguish invalid rows from altered bytes.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#26](https://github.com/AbdelStark/tiny-jepa-pusht/issues/26) because export must emit typed layer-specific conversion failures.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#27](https://github.com/AbdelStark/tiny-jepa-pusht/issues/27) because the reader needs the stable format, integrity and resource exceptions.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#28](https://github.com/AbdelStark/tiny-jepa-pusht/issues/28) because public array and action validation must raise the declared typed errors.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) because path rejection must use the shared configuration and usage codes.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) because the shared reader must distinguish schema and integrity failures.
- [#16](https://github.com/AbdelStark/tiny-jepa-pusht/issues/16) blocks [#53](https://github.com/AbdelStark/tiny-jepa-pusht/issues/53) because invalid pairings must return the common evaluation error.
- [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) blocks [#37](https://github.com/AbdelStark/tiny-jepa-pusht/issues/37) because configuration names must follow the same output containment policy.
- [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) blocks [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38) because the CLI must resolve diagnostic and canonical destinations safely.
- [#29](https://github.com/AbdelStark/tiny-jepa-pusht/issues/29) blocks [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) because temporary and public paths must share confinement rules.
- [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) blocks [#39](https://github.com/AbdelStark/tiny-jepa-pusht/issues/39) because the split requires canonical logical hashing.
- [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) blocks [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) because receipt publication needs strict byte identities.
- [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) blocks [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41) because strict checking includes the actual versioned record interfaces.
- [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) blocks [#43](https://github.com/AbdelStark/tiny-jepa-pusht/issues/43) because the case file requires version and reference validation.
- [#30](https://github.com/AbdelStark/tiny-jepa-pusht/issues/30) blocks [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) because events need the stage run ID and schema.
- [#38](https://github.com/AbdelStark/tiny-jepa-pusht/issues/38) blocks [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) because the outer dispatcher must own output and cancellation.
- [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) blocks [#46](https://github.com/AbdelStark/tiny-jepa-pusht/issues/46) because acquisition needs exclusive staging and cleanup.
- [#40](https://github.com/AbdelStark/tiny-jepa-pusht/issues/40) blocks [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58) because bundle publication must preserve the previous complete directory.
- [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) blocks [#64](https://github.com/AbdelStark/tiny-jepa-pusht/issues/64) because result publication must use the stage identity and diagnostic protocol.
- [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) blocks [#68](https://github.com/AbdelStark/tiny-jepa-pusht/issues/68) because the full run must retain ordered completion records.
- [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) blocks [#73](https://github.com/AbdelStark/tiny-jepa-pusht/issues/73) because validation records must use the shared metric schema.
- [#55](https://github.com/AbdelStark/tiny-jepa-pusht/issues/55) blocks [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) because the registry includes verified producer manifests.

### Demo

- [#32](https://github.com/AbdelStark/tiny-jepa-pusht/issues/32) blocks [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82) because the simulation oracle needs established contact and rendering coverage.
- [#58](https://github.com/AbdelStark/tiny-jepa-pusht/issues/58) blocks [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82) because startup failure tests need versioned assets.
- [#59](https://github.com/AbdelStark/tiny-jepa-pusht/issues/59) blocks [#62](https://github.com/AbdelStark/tiny-jepa-pusht/issues/62) because controls must use the cancellation-safe generation protocol.
- [#62](https://github.com/AbdelStark/tiny-jepa-pusht/issues/62) blocks [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82) because the real page must expose the keyboard and diagnostic states.
- [#82](https://github.com/AbdelStark/tiny-jepa-pusht/issues/82) blocks [#86](https://github.com/AbdelStark/tiny-jepa-pusht/issues/86) because the candidate must pass the complete served-page suite.
- [#86](https://github.com/AbdelStark/tiny-jepa-pusht/issues/86) blocks [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) because the final module and exact measured graph must be the ones timed.

### Evidence

- [#76](https://github.com/AbdelStark/tiny-jepa-pusht/issues/76) blocks [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) because the identity predicate requires a strict model registry.
- [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) blocks [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79) because reporting must reuse the promotion readers and policy status.
- [#78](https://github.com/AbdelStark/tiny-jepa-pusht/issues/78) blocks [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) because the frozen policy must satisfy the reviewed validator schema.
- [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79) blocks [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81) because the matrix must exercise real report generation and validation.
- [#79](https://github.com/AbdelStark/tiny-jepa-pusht/issues/79) blocks [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) because public claims must originate from the verified renderer.
- [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) blocks [#83](https://github.com/AbdelStark/tiny-jepa-pusht/issues/83) because official scoring requires the reviewed frozen candidate.
- [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) blocks [#84](https://github.com/AbdelStark/tiny-jepa-pusht/issues/84) because no test access before freezing the reviewed candidate.
- [#85](https://github.com/AbdelStark/tiny-jepa-pusht/issues/85) blocks [#86](https://github.com/AbdelStark/tiny-jepa-pusht/issues/86) because only passing scientific evidence can mark the web model released.

### Release

- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#31](https://github.com/AbdelStark/tiny-jepa-pusht/issues/31) because the renderer fixture imports the missing image and geometry dependencies.
- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#32](https://github.com/AbdelStark/tiny-jepa-pusht/issues/32) because the agreement suite needs the pinned simulator environment.
- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#33](https://github.com/AbdelStark/tiny-jepa-pusht/issues/33) because review jobs need a clean reproducible CPU installation.
- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41) because checker pinning must extend the repaired lock.
- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#49](https://github.com/AbdelStark/tiny-jepa-pusht/issues/49) because the pinned simulator and teacher imports require the repaired CPU environment.
- [#17](https://github.com/AbdelStark/tiny-jepa-pusht/issues/17) blocks [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57) because builds must use the pinned toolchains and dependency locks.
- [#21](https://github.com/AbdelStark/tiny-jepa-pusht/issues/21) blocks [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) because the gate must validate the local documentation index.
- [#22](https://github.com/AbdelStark/tiny-jepa-pusht/issues/22) blocks [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90) because the installation and usage instructions must match the shipped API.
- [#23](https://github.com/AbdelStark/tiny-jepa-pusht/issues/23) blocks [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90) because versioned contribution, citation and change policies must be available.
- [#24](https://github.com/AbdelStark/tiny-jepa-pusht/issues/24) blocks [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89) because an incident route must work before distributing the release.
- [#33](https://github.com/AbdelStark/tiny-jepa-pusht/issues/33) blocks [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81) because the fixture gate belongs in the controlled offline review jobs.
- [#41](https://github.com/AbdelStark/tiny-jepa-pusht/issues/41) blocks [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) because the complete gate must run strict interface checks.
- [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52) blocks [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57) because all package copies require the reviewed notice inventory.
- [#52](https://github.com/AbdelStark/tiny-jepa-pusht/issues/52) blocks [#80](https://github.com/AbdelStark/tiny-jepa-pusht/issues/80) because committing derived weights requires a completed asset review.
- [#57](https://github.com/AbdelStark/tiny-jepa-pusht/issues/57) blocks [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) because verification must install and inspect actual packages.
- [#65](https://github.com/AbdelStark/tiny-jepa-pusht/issues/65) blocks [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67) because qualification needs the shared sampling routine and exact parity checks.
- [#67](https://github.com/AbdelStark/tiny-jepa-pusht/issues/67) blocks [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) because candidate measurements require the approved reference host and controls.
- [#81](https://github.com/AbdelStark/tiny-jepa-pusht/issues/81) blocks [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) because the release check extends the same reviewed evidence validators.
- [#87](https://github.com/AbdelStark/tiny-jepa-pusht/issues/87) blocks [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) because release acceptance requires paired timing and memory evidence.
- [#88](https://github.com/AbdelStark/tiny-jepa-pusht/issues/88) blocks [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89) because publication must consume a complete verified archive set.
- [#89](https://github.com/AbdelStark/tiny-jepa-pusht/issues/89) blocks [#90](https://github.com/AbdelStark/tiny-jepa-pusht/issues/90) because the reviewed publication and rollback procedure must be exercised.
