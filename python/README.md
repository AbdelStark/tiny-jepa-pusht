# jepa-pusht

The Python side of [tiny-jepa-pusht](../README.md): data, labelling, distillation, quantization,
export, the NumPy integer reference and closed-loop evaluation.

| Module | Role |
| --- | --- |
| `data`, `render`, `teacher`, `labels` | pinned downloads, demo-level split, frame rendering, teacher latents |
| `student`, `quant`, `train` | network, fake quantization, distillation and QAT |
| `export`, `format` | integer conversion and the `.jepa` file |
| `integer`, `fixedpoint`, `prng` | executable specification of the planner |
| `native` | ctypes binding to the Rust planner and simulator |
| `evaluate`, `metrics` | official simulator protocol and statistics |
| `provenance`, `report`, `cli` | manifests, README generation, command line |

Run `uv run jepa-pusht --help`, or use the Makefile in the repository root.
