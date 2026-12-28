# Tiny JEPA for Push-T

How small can a visual world model be and still plan a push? This project
distils a 192-dimensional teacher into a 96-dimensional integer student.
The controller sees a start image and a goal image. It samples 25-action
plans, predicts their latent trajectories, and selects a plan by distance
to the encoded goal. The browser displays predictions beside a local
physics rollout. A separate simulator scores the controller.

[Specification](SPEC.md) · [Architecture](docs/ARCHITECTURE.md) · [Reproduction](docs/REPRODUCE.md) · [Work tracker](docs/roadmap/IMPLEMENTATION.md) · [Verification](docs/roadmap/VALIDATION.md)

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

This source checkout contains no complete research scorecard. The bundled
development model and the synthetic test fixtures have no release status.
Run `make evidence` to inspect present research records. `make gate` requires
a frozen model and all six real result records.

<!-- measurements:end -->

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
