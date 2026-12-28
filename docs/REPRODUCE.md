# Reproducing the results

You need [uv](https://docs.astral.sh/uv/), a Rust toolchain, Node 22 and about 2 GB of disk. No
GPU is required.

```bash
make setup native
make data                       # verified downloads: states, actions, teacher weights
make labels                     # render frames, encode them with the teacher
make train export               # python/configs/base_int8.toml -> models/base_int8.jepa
make eval                       # 50 official tasks
make eval TASKS=test            # 500 tasks from held-out demonstrations
make eval MODEL=teacher         # LeWM through the upstream planner, slow on a CPU
make demo wasm parity report    # ship the model, refresh golden plans, rebuild the README tables
```

Each stage reads its inputs from disk, so any stage can be rerun alone. `make labels` resumes
after an interruption.

## Variants

The other models have their own configs: `make train export MODEL=small_int8`. `base_int4` starts
from the float checkpoint of `base_int8`, so train that one first. Planner variants are flags of
the evaluation command, run from `python/`:

```bash
uv run jepa-pusht eval base_int8 --tasks test --execute-blocks 5 --label open-loop
uv run jepa-pusht eval base_int8 --tasks test --no-proposal --label no-proposal
uv run jepa-pusht eval base_int8 --tasks test --cem 8 2 0 --label proposal-only
uv run jepa-pusht eval base_int8 --tasks dev --cem 300 30 30 --label cem-300x30
uv run jepa-pusht eval-port base_int8
uv run jepa-pusht eval teacher --tasks test --n 100
```

## What is pinned

- Dataset and teacher: Hugging Face revision plus SHA-256 of every file (`data.py`, `teacher.py`).
- Python packages: `python/uv.lock`. Rust crates: `rust/Cargo.lock`.
- Splits, evaluation tasks, label phases, initialization and planner noise: fixed seeds.

## What is exact and what is not

Given a `.jepa` file, plans are bit-identical on every machine. Training runs in multithreaded
floating point, so a retrained model will differ slightly from the published one. Every record in
`models/` and `results/` stores the commit, package versions, CPU and model hash it came from.
