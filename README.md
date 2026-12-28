# Byte-scale JEPA Push-T world model

[Canonical v1 specification](SPEC.md) · [Verified baseline and replay commands](docs/spec/11-baseline.md#environment)

The original project description below predates the v2 pipeline. Use the linked baseline for current setup and the specification for release requirements.

A compact Joint-Embedding Predictive Architecture (JEPA) student for Push-T, exported to a self-describing `.jepa` file and planned with a **bit-exact integer Cross-Entropy Method (CEM)** in native Rust and in the browser through WebAssembly.

The teacher is the public LeWorldModel checkpoint [`quentinll/lewm-pusht`](https://huggingface.co/quentinll/lewm-pusht) (`weights.pt`, **72,290,721 bytes**). Distillation, quantization-aware training, and the official 50-step Push-T evaluation are implemented here. **Measured distilled success rates are not reported until that GPU run finishes.**

## Published baselines

These numbers come from `stable-worldmodel` `docs/baselines.md` and the LeWM paper. They are published reference scores under a fixed 50-step budget, not measurements from this repository.

| Model | Push-T success | Deployed size | Status |
| --- | ---: | ---: | --- |
| LeWM (`quentinll/lewm-pusht`) | 96% | 72.3 MB | published baseline |
| PLDM | 78% | — | published baseline |
| DINO-WM | 74% | — | published baseline |
| Distilled student, latent 16, int8 | `[pending GPU run]` | `[pending GPU run]` | not measured |
| Distilled student, latent 32, int8 | `[pending GPU run]` | `[pending GPU run]` | not measured |
| Distilled student, latent 64, int8 | `[pending GPU run]` | `[pending GPU run]` | not measured |
| Distilled student, latent 32, int4 | `[pending GPU run]` | `[pending GPU run]` | not measured |

Independent reproductions of the released LeWM checkpoint have reported lower Push-T scores than the paper table. This repo treats 96% as the published figure and leaves a measured teacher rerun to the GPU runbook.

## What ships today

- Python training, distillation, QAT, export, Wilson/bootstrap metrics, and a Pareto runner
- Integer encoder, residual dynamics predictor, optional proposal net, and deterministic CEM
- Native Rust planner and the same planner compiled to `wasm32-unknown-unknown`
- Browser split-screen demo with a clearly labeled **untuned smoke** `.jepa` fixture
- Bit-exact parity check: Python integer reference = native Rust = WASM, same action bytes and SHA-256 plan hash

The smoke fixture exists so the demo and parity tests run before any GPU job. It is not a trained controller.

## Architecture

```
pixels 64x64x3
    │
    ▼
tiny conv encoder ──► latent z  (16 / 32 / 64)
    │                      │
    │                      ▼
    │              residual MLP predictor  z' = z + f(z, action block)
    │                      │
    └──── goal encoder ────┤
                           ▼
                 integer CEM  (fixed seed, elite tie-break by index)
                           │
                           ▼
                 action plan + SHA-256 hash
```

Teacher training uses a ViT-Tiny encoder and a 6-layer transformer predictor with 192-D latents. The student replaces that stack with a convolutional encoder and a compact predictor so the deployed artifact can be quantized and executed without floating-point arithmetic.

## Quickstart

```bash
# Python integer reference and unit tests
cd python
uv sync --extra dev --extra train
uv run pytest

# Smoke fixture used by the demo and parity tests
uv run python scripts/export_smoke.py

# Rust tests, native planner, WASM build
cd ../rust
cargo test
cargo build --release
rustup target add wasm32-unknown-unknown
cargo build --release --target wasm32-unknown-unknown
cp target/wasm32-unknown-unknown/release/jepa_pusht.wasm ../web/jepa_pusht.wasm

# Python vs Rust vs WASM bit-exact check
cd ..
python3 python/scripts/parity_check.py

# Browser demo
python3 -m http.server 8080 --directory web
```

One-shot local verification: `bash scripts/build.sh`.

## Repository layout

```
python/     training, distillation, QAT, export, integer reference, eval
rust/       bit-exact integer planner, native CLI, WASM FFI
web/        split-screen Push-T demo
docs/       fixed-point math, byte format, GPU runbook
fixtures/   smoke .jepa weights
```

## Honest accounting

`deployed_bytes` is the full `.jepa` file: header, planner metadata, tensor directory, packed weights, and requantization parameters. The WASM runtime is reported separately and is not folded into the model-size claim.

## Next GPU step

The [CPU reproduction guide](docs/REPRODUCE.md) supersedes the earlier GPU runbook. Consult the [release sequence](docs/rfcs/RFC-0011-release-evidence.md#measurement-order) before promoting any model.
