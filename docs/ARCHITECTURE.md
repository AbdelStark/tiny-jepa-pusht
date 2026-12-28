# Architecture

## Data flow

```
expert states ──► official renderer ──► 224 px ──► LeWM encoder ──► 192-D latent ─► top-d PCA ─┐
 (HF, 84 MB)                    └─────► 64 px ───► student ◄────────── regression targets ◄───┘
                                                     │ QAT, integer export
                                                     ▼
                                                model.jepa
                                                     │
                 ┌───────────────────────────────────┼───────────────────────────────┐
         NumPy reference                     native Rust (cdylib)              Rust in WASM
        (golden plans)                    (official evaluation)               (browser demo)
```

The three runtimes are tested to give the same plan bytes. The evaluator drives the same Rust
code that the browser runs.

## Student

| Part | Structure |
| --- | --- |
| Input | 64×64 RGB, area-downsampled from the simulator's 224×224 frame |
| Encoder | four 3×3 stride-2 convolutions with ReLU, flattened 4×4 map, linear to *d* |
| Predictor | `z + MLP([z, a])`, two hidden ReLU layers; `a` is one block of 5 actions |
| Proposal | one-hidden-layer MLP from `[z, z_goal]` to a full 25-step plan, the CEM's first mean |
| Cost | squared L2 between the final imagined latent and the goal latent |

BatchNorm is used in training and folded into the convolutions before quantization. The 4×4 map
is flattened instead of pooled because planning needs to know where things are.

## Integer arithmetic

- A tensor value `q` means `q · scale`. Pixels are `2p − 255`, exactly. Actions are in 1/8192 of a
  dataset standard deviation. Latents, the predictor's residual and the goal share one scale.
- Weights are symmetric i8 or i4 with one scale per output channel. Activations are i16.
- Accumulators are i64. Requantization is `sat16(round(acc · mult / 2^shift))` with 24-bit
  multipliers. The widest layer keeps accumulators below 2^39, so the product fits in 63 bits.
- Rounding is to nearest, ties away from zero, everywhere.

## Planner

Integer cross-entropy method, following LeWM's solver:

1. Encode the observation and the goal.
2. Set the mean to the proposal (or zero) and the standard deviation to one dataset std.
3. Draw candidates `mean + std · noise`. Candidate 0 is the mean itself. Noise is a centred sum of
   twelve 16-bit draws from xorshift64\*.
4. Roll the predictor five blocks ahead, score, and sort by `(cost, index)`.
5. Refit mean and standard deviation to the elites. Repeat, then return the mean.

The plan hash is SHA-256 over the plan's little-endian i16 actions.

## Simulator port

`rust/src/sim.rs` reimplements the parts of Chipmunk2D and of the pygame renderer that Push-T
uses, so the demo needs no server. It is floating point and outside the bit-exactness guarantee.
All reported success rates come from the official Python simulator, not from this port.
