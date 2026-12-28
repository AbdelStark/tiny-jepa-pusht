# 01. Architecture

## Stage graph

```text
data -> label -> train -> export -> eval -> gate -> report
  |                           |          |       |
  +-- ordered tasks ----------+----------+       +-- demo -> fixture -> parity -> e2e
                              +-- .jepa -> reference / native / browser
```

The data stage pins state, action and teacher files. Label workers render
frames, then one teacher encodes them in order. Training fits a projection
and distils a student. Export calibrates on training windows and writes an
integer graph. Evaluation consumes that file through the native library and
the ordered tasks. The evidence gate binds the model and results. Reports
read the validated records. Demo assembly copies the same file and draws tasks
from those inputs. Fixture generation records reference responses for parity
and page tests. Publication requires all branches to finish.

For [v1.1](../rfcs/RFC-0013-motion-student.md), the base checkpoints, verified label
shards and base integer encoder feed `checks/adapt.py`. Its calibrated output
must match the registered motion graph. `checks/motion_tasks.py` reconstructs
both cohorts. `checks/replay_motion.py` compares controls and forecasts.
`motion.py` recomputes the decision and site data from ordered outcomes.
`checks/replays.py` verifies the separate simulator traces. No browser
measurement enters either release gate.

## Ownership

Paths below are relative to [the Python package](../../python/jepa_pusht/)
or the repository root where a directory is shown. Each row defines a boundary
and the issue area responsible for it.

| Area | Owns | Takes → returns | Decision |
| --- | --- | --- | --- |
| data | `data.py` | verified files → `ExpertData`, split, ordered `Episodes` | [0001](../rfcs/RFC-0001-inputs-and-tasks.md) |
| labels | `teacher.py`, `render.py`, `labels.py` | states, weights → indexed paired images and embeddings | [0002](../rfcs/RFC-0002-teacher-labels.md) |
| training | `train.py`, `student.py` | validated windows, config → projection, student checkpoints, metrics | [0003](../rfcs/RFC-0003-student-training.md) |
| export | `quant.py`, `export.py` | fused student, calibration → integer tensors and scale record | [0004](../rfcs/RFC-0004-integer-export.md) |
| format | `format.py`, `rust/src/format.rs`, graph loader | untrusted bytes → validated immutable graph | [0005](../rfcs/RFC-0005-jepa-v2.md) |
| planner | `integer.py`, `fixedpoint.py`, `prng.py` and native twins, `rust/src/model.rs`, `planner.rs` | graph, frames, budget, seed → `Plan` | [0006](../rfcs/RFC-0006-integer-planner.md) |
| bindings | `native.py`, `rust/src/ffi.rs`, `rust/src/bin/jepa-plan.rs`, `web/runtime.js` | owned buffers → checked runtime calls and copies | [0007](../rfcs/RFC-0007-runtime-interfaces.md) |
| evaluation | `evaluate.py`, `metrics.py` | policy, tasks → ordered outcomes and summaries | [0008](../rfcs/RFC-0008-evaluation.md) |
| pipeline | `cli.py`, `provenance.py` | arguments, parent identities → stage runs, events and records | [0009](../rfcs/RFC-0009-pipeline-records.md) |
| demo | `rust/src/sim.rs`, `web/` worker and page | checked local bundle → simulation and diagnostics | [0010](../rfcs/RFC-0010-browser-demo.md) |
| evidence | gate, registry, `report.py`, `models/`, `results/` | measured records → decision, tables and model card | [0011](../rfcs/RFC-0011-release-evidence.md) |
| release | build manifests, `Makefile`, workflows and distribution docs | reviewed source and evidence → verified archives and tag | [0012](../rfcs/RFC-0012-delivery.md) |

## Isolation rules

**LAYERING.** CLI handlers compose stages. Data and format modules never
import a training framework. Keep numeric constants in `spec.py` and model
metadata in the file. The reference cannot call the native graph to compute
expected outputs. The shared native library contains no teacher code, file
fetch or simulator feedback in its planner. A browser worker owns mutable
simulation state. The UI can request predictions but cannot change planner
arithmetic. Offline reads, including `--help`, parity and gate checks, must
neither fetch inputs nor require a running service.

**SINGLE-WRITER.** One writer owns a run directory. Reuse an existing stage
only after validating its [input identities](03-data-model.md#lineage).
Label workers return arrays in task order. Each planning call owns its RNG,
candidate storage and predictor scratch. Only the validated model is shared.
No global cache may change a plan. The main thread collects evaluation
outcomes by original task index, never completion order.

## Change impact

| Changed input | Earliest invalid stage | Reuse that remains valid |
| --- | --- | --- |
| state, action, split, renderer, teacher, phase, label precision | split or labels as applicable | independently verified downloads |
| student, projection, optimisation seed, action statistics | train | matching raw label shards |
| quantisation or calibration recipe | export, or train if fake weights change | compatible earlier checkpoints |
| default solver fields | reserialise and rescore | tensors only, after validation |
| task selection, simulator, policy settings | eval | unchanged graph and integer vectors |
| runtime implementation | parity, timing and affected measurements | model if wire contract unchanged |
| formatting only | report or docs | validated results |

A new consumer should start from [the public API](02-public-api.md#python),
then read the owning RFC and its executable checks. Adding a second source of
truth for tensor shapes, task order or outcome counts is a contract change.
