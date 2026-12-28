# Push-T controller z96_int8

The [scientific gate](../docs/results/decision.json) **passed**. This record describes
the frozen experiment. Consult the [distribution inventory](../docs/distribution.json)
for licence and review decisions. The project code licence alone grants no
permission to redistribute the model or the replay states.

## Intended use

Plan 25 two-axis actions from two 64 × 64 RGB frames in simulated Push-T.
The model uses a 96-dimensional latent, residual action-conditioned dynamics,
an initial proposal and 30 rounds of 300 candidates with 30 elites. The
[graph](./z96_int8.jepa) occupies 182,384 bytes. Its full SHA-256 is
`bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772`. The planner and host runtime ship separately.
Do not connect this research model to physical actuators.

## Training and freeze

The [recipe](../python/configs/z96_int8.toml) fits a student on 36 shards.
Only training demonstrations supply the action scaler, projection and
calibration. The CPU run uses 16,000 float updates, followed by 1,500
quantization-aware updates. The [registry](./z96_int8.json) records
the projection, checkpoint, validation metrics and export scales.

- Training run `8b81df9f3e9bc03dab036d9e4b77bb959afd313a9d20d6b2246711ff27ace3ca`
- Export run `9ea045f53ac95a3b8727b79055b3335e257b60188240da3eca411fbe3f6e8775`
- [Frozen policy](./gate.json) at `8458ec1ec5616ee199ac19a191de869d12f58be6`

## Measurements and limitations

The [test record](../results/test/z96_int8.json) has 211/500
successes with Wilson 95% endpoints 0.379466 and 0.465723. The
[zero-action policy](../results/test/no-op.json) has 0/500.
Only the student solved 211 tasks and only the control solved
0. The threshold uses unrounded values.

The first failures in [test order](../results/test/tasks.json) use zero-based
indices. Examples include row 0, episode 1731, start 16 and row 2, episode 1736, start 48 and row 3, episode 1743, start 40.
A failure means the controller missed the goal within the 50-step budget.
The outcome bits cannot identify the cause of a miss.

The [full comparison](../README.md#measurements) separates development,
official and held-out tasks. Official tasks overlap training demonstrations
in 44 of 50 cases. Test tasks share 19 demonstrations and the browser exposes
50 states from that selection. Images come from rerendered states. The
teacher comparison uses the same local evaluation protocol. Neither a
published teacher score nor browser physics defines these measurements.
