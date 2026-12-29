# Tiny JEPA for Push-T

**A 182,384-byte distilled, action-conditioned JEPA-style world model for simulated Push-T.**

[![Main branch CI](https://img.shields.io/github/actions/workflow/status/AbdelStark/tiny-jepa-pusht/ci.yml?branch=main&label=CI&style=for-the-badge)](https://github.com/AbdelStark/tiny-jepa-pusht/actions/workflows/ci.yml)
[![Latest release](https://img.shields.io/github/v/release/AbdelStark/tiny-jepa-pusht?color=155CA8&style=for-the-badge)](https://github.com/AbdelStark/tiny-jepa-pusht/releases)
[![MIT licence](https://img.shields.io/github/license/AbdelStark/tiny-jepa-pusht?label=licence&color=191919&style=for-the-badge)](LICENSE)
[![Python and Rust toolchains](https://img.shields.io/badge/Code-Python%20%2B%20Rust-191919?style=for-the-badge)](docs/spec/09-release-and-versioning.md#dependency-contract)
[![Open the browser planner](https://img.shields.io/badge/Demo-Run-155CA8?style=for-the-badge)](https://abdelstark.github.io/tiny-jepa-pusht/)

**[Quickstart](#local-replay) · [Measurements](#measurements) · [How it works](#what-changed) · [Reproduce](#research-workflow) · [Model card](models/z96_motion.md) · [Video and downloads](https://github.com/AbdelStark/tiny-jepa-pusht/releases/tag/v1.1.0)**

Given two 64 × 64 RGB images, the planner searches for pushes that bring
the start scene closer to the goal. The model predicts how each push
changes visual features. [Compare predictions with actual motion](https://abdelstark.github.io/tiny-jepa-pusht/).

> **Scope.** The 950 additional episodes come from 19 previously evaluated
> demonstrations. On 190 separately generated pushes, a straight-line
> controller beat both models. Performance on new demonstrations and
> physical robots remains unknown. [Study limits](models/z96_motion.md#limitations-and-reproduction)

## Measurements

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

[Study design and controls](#paired-continuation-study) · [Ordered outcomes](results/motion/benchmark.json) · [Original v1.0 results](#historical-v100-measurements)

## Try the controller

[Open the planner](https://abdelstark.github.io/tiny-jepa-pusht/) and
press **Run**. Compare the dashed prediction with the observed distance
to the goal. Drag the goal or use the arrow keys to try a different push.
Changing the goal creates a custom diagnostic.

[Compare the releases side by side](https://abdelstark.github.io/tiny-jepa-pusht/evidence.html).
The browser simulator uses different physics and rendering from the
research evaluator. On its [50 public tasks](web/replays.json), v1.1
solved 31 and v1.0 solved 19. The replay shows both hits and misses.

### Local replay

From the repository root, use Python 3 and Make to serve the checked-in
controller. No model download, compilation or training is needed.

```sh
make serve
```

Open [the local planner](http://127.0.0.1:8080/). Expect **Task 1 of 50**
and **182,384 bytes**. Press **Run** without moving the goal. The first
task ends with **Not solved within 50 steps.** Select **Next task** to try
another start. Stop the server with Ctrl+C.

All planning runs locally. The browser module adds 115,716 bytes to the
graph, before application code and task data. On the [reference host](docs/REPRODUCE.md#motion-release-verification),
median time per plan over 20 timed calls after three warmups was 133 ms
native and 406 ms in the browser module. Page latency varies by device.

## What changed

The [v1.0 student](models/z96_int8.md) distilled a frozen
[LeWorldModel](https://arxiv.org/abs/2603.19312) teacher into 96 visual
features. The [v1.1 student](models/z96_motion.md) keeps 94 visual targets
and learns two coordinates whose change estimates the sum of relative
motor commands. An additive prior updates those two coordinates during
prediction. We also refit the visual transition and action proposal.
The experiment measures the combined change.

A learned proposal seeds the search. Each round ranks 300 plans by predicted
terminal feature distance and retains 30. After 30 rounds it returns the [final mean](docs/rfcs/RFC-0006-integer-planner.md#proposed-design).
The controller executes up to 25 actions and can replan once. It uses no state labels
at inference. The [architecture](docs/ARCHITECTURE.md) explains why this
counts as representation prediction and how distillation, imitation and
the motor prior contribute.

## Paired continuation study

A hit requires a joint position error below 20 world units across the pusher
and block **and** a wrapped block-angle error below 20° on the same step
within 50 steps. The recorded goal is 25 steps ahead. “T must move” means
the T starts outside at least one object tolerance.

The primary comparison improved on all 19 demonstrations. We averaged
planner seeds within each task and resampled paired demonstrations 20,000
times. The intervals reflect these sources. The student training split
excluded them, but earlier evaluation used them and the teacher’s exposure
is unknown. Treat the other contrasts as diagnostics.

The generated goals favour straight pushes toward the T. A separate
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
| dev | [z96_int8](results/dev/z96_int8.json) | 61/200 | 30.5% | 24.5% to 37.2% | 9 | 182384 | 464736 | 143.0 per plan |
| official | [no-op](results/official/no-op.json) | 0/50 | 0.0% | 0.0% to 7.1% | 45 | N/A | N/A | N/A |
| official | [teacher](results/official/teacher.json) | 46/50 | 92.0% | 81.2% to 96.8% | 45 | 72290721 | N/A | 343523.1 per batch |
| official | [z96_int8](results/official/z96_int8.json) | 27/50 | 54.0% | 40.4% to 67.0% | 45 | 182384 | 464736 | 130.1 per plan |
| test | [no-op](results/test/no-op.json) | 0/500 | 0.0% | 0.0% to 0.8% | 19 | N/A | N/A | N/A |
| test | [z96_int8](results/test/z96_int8.json) | 211/500 | 42.2% | 37.9% to 46.6% | 19 | 182384 | 464736 | 132.0 per plan |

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

## Research workflow

Start with the [specification](SPEC.md), [training and evaluation runbook](docs/REPRODUCE.md#motion-student)
and [verification matrix](docs/roadmap/VALIDATION.md). After setup, `make evidence`
checks both decisions without any private inputs. `make replay-motion` uses the
verified expert data to rerun both releases and their controls. `make adapt`
rebuilds the v1.1 file from the original training checkpoints and labels.

Only `make data` fetches the pinned research inputs. The base run includes
36 teacher-label shards, 16,000 float updates, 1,500 quantisation-aware
updates, calibration, closed-loop evaluation and a predeclared test gate.
Use the [runbook](docs/REPRODUCE.md) for clean checkouts and freeze order.
Keep private inputs, labels and training checkpoints under `work/`.

The student stores 173,794 coefficients including its proposal head. The
[size comparison](models/z96_motion.md#size-and-prior-work) distinguishes
parameters, stored values and runtime bytes. We claim no size record.
The [file format](docs/FORMAT.md) counts the header, directory, weights,
biases and requantisation parameters. The runtime, task data and page are
separate. Bit equality starts at identical RGB bytes, file bytes, planner
settings and seed. [Plan parity](docs/spec/00-overview.md#release-criteria)
excludes training, renderer differences and contacts.

## Development

The reference build uses [Python 3.12.16](python/.python-version), [Rust 1.99.1](rust-toolchain.toml)
and [Node 22.24.0](.nvmrc). Review the [dependency advisory](SECURITY.md#research-dependencies) before
[provisioning a full clone](docs/REPRODUCE.md#provisioning). Run `make check`
for routine CPU checks. On a clean tree, `make review` also rebuilds the
browser module, exercises both pages and verifies the installed packages.
The [minimal example](docs/spec/02-public-api.md#minimal-replay) checks
a fixed plan hash and cost. See the [contributor guide](AGENTS.md) for a
single regression test.

## Source and terms

| Directory | Contents |
| --- | --- |
| [python/](python/) | Data, learning, integer reference, evaluation and release checks |
| [rust/](rust/) | Native planner, C interface, simulator and browser module |
| [web/](web/) | Local planner, worker and comparison page |
| [models/](models/) | Released graphs, model cards, registry entries and promotion decisions |
| [results/](results/) | Ordered tasks, outcomes, run records and paired study |
| [fixtures/](fixtures/) | Test models, image pairs and expected plans |
| [tests/](tests/) | C and JavaScript checks across hosts |
| [tools/](tools/) | Source checker with a separate development lock |
| [docs/](docs/) | Contracts, decisions, reproduction guide and timing records |

Code, documentation and both released graphs use the [MIT licence](LICENSE).
The replay states and derived traces retain the [upstream notices](NOTICE).
The release excludes the teacher weights and source dataset. Consult the
[distribution inventory](docs/distribution.json) before redistributing assets.

AI assistance contributed to the code, documentation and interpretation of
the results. The [report generator](python/jepa_pusht/report.py) computes
the tables from checked records. The [study protocol](docs/rfcs/RFC-0013-motion-student.md)
defines the comparison.

[Cite this version](CITATION.cff) · [Contribute](CONTRIBUTING.md) · [Work tracker](docs/roadmap/IMPLEMENTATION.md) · [Conduct](CODE_OF_CONDUCT.md) · [Report a vulnerability privately](SECURITY.md#private-reporting) · [Changes](CHANGELOG.md)
