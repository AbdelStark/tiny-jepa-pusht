# Implementation verification

The [backlog](IMPLEMENTATION.md) records scope and issue dependencies.
This index maps that scope to executable checks. The [runbook](../REPRODUCE.md)
gives the commands in order. Runtime parity, training reproducibility,
control quality and distribution approval answer different questions.

## Motion release

[The motion decision](../rfcs/RFC-0013-motion-student.md) adds four checks.
Keep the v1.0 evidence in the matrix below.

| Question | Execution | Required observation |
| --- | --- | --- |
| Can the student be rebuilt? | [Training replay](../REPRODUCE.md#motion-student), `make adapt` | Same bytes and calibration from verified labels on the reference host. |
| Can the comparison be reproduced? | `make screen-motion`, `make replay-motion` | 950 screened episodes, 190 reachable goals, matching policy outcomes and forecasts for both released graphs. |
| Is the claim supported? | `make evidence gate report`, `git diff --exit-code` | Both decisions pass, bootstrap and movement gains match, no table drift. |
| Do hosts agree? | `make parity e2e release-check` | 23 complete plans, 41 rejected cases, 50 paired paths and a matching installation. |

## Review matrix

Run `make check` after setup. Run `make wasm`, check for a clean web
diff and repeat `make parity e2e package`. The matrix below uses the
first RFC of each issue as its primary owner. A test name identifies a
starting point for diagnosing a failure. The [release criteria](../spec/00-overview.md#release-criteria)
remain conjunctive.

| Tracker | Implementation issues | Evidence to inspect |
| --- | --- | --- |
| #4 Inputs | #25, #39, #44, #45, #46 | [Input cases](../../python/tests/test_labels.py) and [acquisition faults](../../python/tests/test_pipeline.py) check frame layout, cache replacement, split leakage, scaler and task sampling. [Opt-in input audit](../../python/checks/research_inputs.py) checks real counts, ordering and demonstration overlap. |
| #5 Labels | #31, #49, #60, #63, #68 | [Label tests](../../python/tests/test_labels.py) cover RGB, teacher guards, worker order, interrupted prefixes and corruption. The opt-in audit reopens each archive and checks frozen teacher buffers. |
| #6 Training | #37, #66, #69, #70, #72, #73, #75, #77 | [Training tests](../../python/tests/test_train.py) exercise the 30+6 loop, held-out perturbations, projection, schedule, gradient isolation and checkpoint failures. [Checkpoint replay](../../python/checks/replay_training.py) recomputes the final dev metrics. |
| #7 Export | #18, #26, #71, #74 | [Scale checks](../../python/tests/test_export.py), [folding tests](../../python/tests/test_train.py) and [graph comparisons](../../python/tests/test_integer.py) cover the trained and quantized domains. |
| #8 Container | #19, #27, #35, #50 | [Wire tests](../../python/tests/test_format.py) exercise the canonical writer. The [portable rejection cases](../../fixtures/rejections.json) include changed bytes with recomputed digests. |
| #9 Planning | #20, #28, #36 | [Arithmetic](../../python/tests/test_fixedpoint.py) and [planning](../../python/tests/test_integer.py) check integer sums, saturation, ties, draw order and final mean against scalar oracles. |
| #10 Bindings | #34, #42, #43, #47, #48, #51 | The [C client](../../tests/abi.c), [native tests](../../python/tests/test_native.py), [host checks](../../tests/runtime.mjs), [plan replay](../../python/checks/parity.py) and [module replay](../../tests/parity.mjs) cover allocation, closure and every plan field. |
| #11 Evaluation | #53, #54, #56, #61, #64, #83, #84 | [Protocol tests](../../python/tests/test_protocol.py) and [expert replay](../../python/tests/test_evaluate.py) check step boundaries, controls, worker order, pairing and statistics. The last two issues also require full scored runs. |
| #12 Pipeline | #16, #29, #30, #38, #40, #55 | [Boundary tests](../../python/tests/test_pipeline.py) cover errors, stream isolation, argument checks, identities, contention, output aliases and recovery. |
| #13 Browser | #32, #58, #59, #62, #82, #86 | [Installation tests](../../python/tests/test_bundle.py), [session faults](../../tests/session.mjs) and [served-page checks](../../tests/e2e.cjs) cover the rollback copy, delayed replies, cancellation, keyboard and pointer input, diagnostics and six local tasks. Release status needs separate approval. |
| #14 Evidence | #76, #78, #79, #80, #85 | [Gate tests](../../python/tests/test_gate.py) use disposable populations to exercise the real readers, the 28/29 boundary, equal wins, changed identities and stale reports. [Offline inspection](../../python/checks/evidence.py) validates declared records without using private arrays. |
| #15 Delivery | #17, #21, #22, #23, #24, #33, #41, #52, #57, #65, #67, #81, #87, #88, #89, #90 | [Review jobs](../../.github/workflows/ci.yml) check the interpreter matrix, types, docs, package installation and module rebuild. [Timing](../../python/tests/test_bench.py), [archive](../../python/tests/test_archives.py), [inventory](../../python/tests/test_distribution.py) and [release](../../python/tests/test_release.py) tests exercise invalid evidence and rollback. |

## Interpreting a passing review

- A training-only tree can prove a complete chain of input, label and run
  receipts. Each stored training run needs its own validated parents.
  Missing rows, orphan outputs and unexpected files fail review.
- A registered candidate adds the graph, export and calibration contracts.
  Run `make freeze` only after committing its development record. A
  candidate may still lack official and test outcomes.
- A measured candidate must pass the [six checks](../rfcs/RFC-0011-release-evidence.md#promotion)
  on the same frozen bytes. A negative decision remains reviewable.
- The [release checklist](../REPRODUCE.md#release-checklist) covers version changes,
  host review, publication and restoration. `make release-check` also needs the reviewed distribution inventory,
  qualifying timed runs, release version, signed-off site status and
  regenerated reports. A local archive or fixture pass grants no permission
  to tag, publish or deploy.
