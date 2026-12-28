# Tiny JEPA for Push-T

How small can a visual world model be and still plan a push? This project
distils a 192-dimensional teacher into a 96-dimensional integer student.
The controller sees a start image and a goal image. It samples 25-action
plans, predicts their latent trajectories, and selects a plan by distance
to the encoded goal. The browser displays predictions beside a local
physics rollout. A separate simulator scores the controller.

[Specification](SPEC.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproduction](docs/REPRODUCE.md) · [Work tracker](docs/roadmap/IMPLEMENTATION.md) · [Verification](docs/roadmap/VALIDATION.md)

## Try the controller

[Open the planner](https://abdelstark.github.io/tiny-jepa-pusht/) or
[download v1.0.0](https://github.com/AbdelStark/tiny-jepa-pusht/releases/tag/v1.0.0).
Press **Run** to compare the dashed prediction with the observed distance.
Drag the goal to test a different push. All planning runs locally.

The model occupies 182,384 bytes. The browser module adds 115,716 bytes.
On the [reference workload](docs/REPRODUCE.md#release-timing-and-identity)
the module planned in 374 ms at the median and 377 ms at p95.
The [research score](#measurements) comes from a separate simulator.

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

## Measurements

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

## Research workflow

Only `make data` fetches the pinned research inputs. The full run includes
36 teacher-label shards, 16,000 float updates, 1,500 quantization-aware
updates, calibration, closed-loop evaluation and a predeclared test gate.
Use the [runbook](docs/REPRODUCE.md) for clean checkouts and freeze order.
Keep private inputs, labels and training checkpoints under `work/`.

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

[Contributing](CONTRIBUTING.md) · [Conduct](CODE_OF_CONDUCT.md) · [Private reporting](SECURITY.md) · [Citation](CITATION.cff) · [Changes](CHANGELOG.md) · [Notices](NOTICE)
