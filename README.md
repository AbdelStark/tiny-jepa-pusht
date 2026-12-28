# Tiny JEPA for Push-T

[Run the planner](https://abdelstark.github.io/tiny-jepa-pusht/) · [Explore results and replays](https://abdelstark.github.io/tiny-jepa-pusht/evidence.html) · [v1.1.0 video and downloads](https://github.com/AbdelStark/tiny-jepa-pusht/releases/tag/v1.1.0) · [Model card](models/z96_motion.md)

Tiny JEPA is a **distilled, action-conditioned JEPA-style world model for
simulated Push-T**. It sees two 64 × 64 RGB images, one of the starting
scene and one of the goal. It predicts how candidate pushes change the
scene’s features and searches for a sequence that brings them close to
the goal. The entire integer model fits in **182,384 bytes**.

On **950 additional episodes from 19 previously evaluated demonstrations**,
v1.1 reached the goal **68.8%** of the time on average, up from **42.4%**
for v1.0 on the same episodes. On a separate set of 190 generated pushes,
a straight-line controller beat both models. [See the comparison](#measurements).

## Try the controller

[Open the planner](https://abdelstark.github.io/tiny-jepa-pusht/) and
press **Run**. Compare the dashed prediction with the observed distance
to the goal. Drag the goal or use the arrow keys to try a different push.
All planning runs locally. The browser module adds 115,716 bytes to the
graph, before application code and task data. On the [reference host](docs/REPRODUCE.md#motion-release-verification),
median planning time was 133 ms native and 406 ms in the browser module.
Actual page latency depends on the device and browser.

[Compare the two releases side by side](https://abdelstark.github.io/tiny-jepa-pusht/evidence.html).
The browser simulator uses different physics and rendering from the
research evaluator. On its 50 public tasks, v1.1 solved 31 and v1.0
solved 19. The replay shows both successes and misses.

## What changed

The [v1.0 student](models/z96_int8.md) distilled a frozen
[LeWorldModel](https://arxiv.org/abs/2603.19312) teacher into 96 visual
features. The [v1.1 student](models/z96_motion.md) keeps 94 visual targets
and learns two coordinates whose change estimates the sum of relative
motor commands. An additive prior updates those two coordinates during
prediction. We also refit the visual transition and action proposal.
The experiment measures the combined change.

A learned proposal seeds the search. Each round ranks 300 plans by predicted
terminal feature distance and retains 30. After 30 rounds the controller
executes up to 25 actions and can replan once. It uses no state labels
at inference. The [architecture](docs/ARCHITECTURE.md) explains why this
counts as representation prediction and how distillation, imitation and
the motor prior contribute.

## Measurements

### Paired continuation study

<!-- motion:start -->

**+26.5 percentage points** for v1.1 over v1.0 (95% paired interval **+22.7 to +30.2**).

| Controller | Hits out of 950 by seed | Mean success | T must move (620) | Generated pushes (190) |
| --- | ---: | ---: | ---: | ---: |
| [v1.1](models/z96_motion.jepa) | 657 / 649 / 656 | 68.8% | 57.5% | 50/190 |
| [v1.0](models/z96_int8.jepa) | 396 / 410 / 401 | 42.4% | 35.8% | 27/190 |
| v1.1 proposal only | 471 | 49.6% | 40.3% | 29/190 |
| v1.1 motor dynamics only | 563 / 559 / 550 | 58.7% | 46.7% | 48/190 |
| Straight pusher | 399 | 42.0% | 33.2% | 75/190 |

The 620 movement tasks are a subset of the 950 episodes from 19 demonstrations. Planner seeds are 42, 43 and 44 in order. Deterministic controls run once. The generated pushes use different episodes and seed 42 only.

<!-- motion:end -->

A hit requires a joint position error below 20 world units across the pusher
and block **and** a wrapped block-angle error below 20° on the same step
within 50 steps. The recorded goal is 25 steps ahead. “T must move” means
the T starts outside at least one object tolerance.

The primary comparison improved on all 19 demonstrations. We averaged
planner seeds within each task and resampled paired demonstrations 20,000
times. The intervals reflect these sources. The student training split
excluded them, but earlier evaluation used them and the teacher’s exposure
is unknown. Treat the other contrasts as diagnostics.

The generated goals favor straight pushes toward the T. A separate
controller that applies a hand-coded endpoint correction reached 71.6%
on the 950 episodes with the original model and narrower search. It adds
simulator-specific processing outside the integer runtime. See
[all 12 controllers](models/z96_motion.md#controls), the
[ordered outcomes](results/motion/benchmark.json) and the
[decision rule](docs/rfcs/RFC-0013-motion-student.md#cohorts-and-estimands).

### Historical v1.0.0 measurements

These results use [the original graph](models/z96_int8.jepa) and different
task sets. The 211/500 result belongs to this release alone.

<!-- measurements:start -->

Scientific gate **passed** for `pusht-rendered-v1`. The [policy](models/gate.json) fixes the test criterion.

| Set | System | Solved | Rate | Wilson 95% | Demos | File bytes | Native bytes | Median ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dev | [z96_int8](results/dev/z96_int8.json) | 61/200 | 30.5% | 24.5–37.2% | 9 | 182384 | 464736 | 143.0 per plan |
| official | [no-op](results/official/no-op.json) | 0/50 | 0.0% | 0.0–7.1% | 45 | — | — | — |
| official | [teacher](results/official/teacher.json) | 46/50 | 92.0% | 81.2–96.8% | 45 | 72290721 | — | 343523.1 per batch |
| official | [z96_int8](results/official/z96_int8.json) | 27/50 | 54.0% | 40.4–67.0% | 45 | 182384 | 464736 | 130.1 per plan |
| test | [no-op](results/test/no-op.json) | 0/500 | 0.0% | 0.0–0.8% | 19 | — | — | — |
| test | [z96_int8](results/test/z96_int8.json) | 211/500 | 42.2% | 37.9–46.6% | 19 | 182384 | 464736 | 132.0 per plan |

| Paired set | Control | Student only | Control only | Exact McNemar p |
| --- | --- | ---: | ---: | ---: |
| [official](results/official/tasks.json) | no-op | 27 | 0 | 1.49012e-08 |
| [official](results/official/tasks.json) | teacher | 1 | 20 | 2.09808e-05 |
| [test](results/test/tasks.json) | no-op | 211 | 0 | 6.07716e-64 |

- [Student SHA-256 `bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772`](models/z96_int8.json)
- [Native SHA-256 `eb23bc47ee92ba7ee680a6971ca02d54d6101375b698c318483cf4b0740f49f5`](results/dev/z96_int8.json)
- [Teacher SHA-256 `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607`](results/official/teacher.json)

The student file and teacher checkpoint use different formats. The native size excludes the host. Teacher solve batches vary in size. Student timings measure individual plans.

Images use rendered states. Training demonstrations overlap 44 of 50 official tasks. The 500 test tasks share 19 demonstrations, including states already shown in the demo. Intervals and paired counts describe these tasks. They do not establish population-level superiority.

![File sizes and task success fractions for the rows in the table](docs/results/size-success.svg)

<!-- measurements:end -->

[Model card](models/z96_int8.md) · [Frozen run and timing records](docs/REPRODUCE.md#frozen-run-of-2026-12-28)

## Local replay

Use the pinned toolchain in `rust-toolchain.toml`, Python 3.12.16 with
`uv` 0.14.0, Node 22 and a C11 compiler. Run from the repository root.

```sh
make setup native
npm ci
npx playwright install chromium
make check
make wasm
make parity e2e
make serve
```

Open [the local page](http://localhost:8080/). The demo runs in the browser.
Stop the server with Ctrl+C. The offline checks after provisioning require
no expert dataset or teacher. The [minimal Python example](docs/spec/02-public-api.md#minimal-replay)
checks the smoke model on a black observation and white goal against a fixed
plan hash and cost. Changing the goal in the page creates a custom diagnostic.

## Research workflow

Start with the [specification](SPEC.md), [training and evaluation runbook](docs/REPRODUCE.md#motion-student)
and [verification matrix](docs/roadmap/VALIDATION.md). After setup, `make evidence`
checks both decisions without any private inputs. `make replay-motion` uses the
verified expert data to rerun both releases and their controls. `make adapt`
rebuilds the v1.1 file from the original training checkpoints and labels.

Only `make data` fetches the pinned research inputs. The base run includes
36 teacher-label shards, 16,000 float updates, 1,500 quantization-aware
updates, calibration, closed-loop evaluation and a predeclared test gate.
Use the [runbook](docs/REPRODUCE.md) for clean checkouts and freeze order.
Keep private inputs, labels and training checkpoints under `work/`.

The student stores 173,794 coefficients including its proposal head. The
[size comparison](models/z96_motion.md#size-and-prior-work) distinguishes
parameters, stored values and runtime bytes. We claim no size record.
The [file format](docs/FORMAT.md) counts the header, directory, weights,
biases and requantization parameters. The runtime, task data and page are
separate. Bit equality starts at identical RGB bytes, file bytes, planner
settings and seed. It excludes training, renderer differences and contacts.

## Source and terms

- `python/jepa_pusht/` contains data preparation, learning, integer reference, evaluation and evidence readers.
- `rust/` builds the planner, native command, simulator and browser module.
- `fixtures/` and `tests/` hold replay inputs and cross-runtime checks.
- `web/` contains the static application and local worker.

Project code uses the [MIT license](LICENSE). Upstream artifacts have their
own terms. See the [distribution policy](docs/spec/06-security.md#distribution)
before sharing any derived model, task data or simulator bundle.

[Work tracker](docs/roadmap/IMPLEMENTATION.md) · [Contributing](CONTRIBUTING.md) · [Conduct](CODE_OF_CONDUCT.md) · [Private reporting](SECURITY.md) · [Citation](CITATION.cff) · [Changes](CHANGELOG.md) · [Notices](NOTICE)
