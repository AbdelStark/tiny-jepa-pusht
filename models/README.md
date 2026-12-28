# Models

| File | Role |
| --- | --- |
| `base_int8.jepa` | released model, used by the browser demo |
| `base_int4.jepa` | same network with 4-bit weights |
| `small_int8.jepa` | narrower network |
| `small_int8_expert_only.jepa` | ablation: no symmetry augmentation |
| `small_int8_no_teacher.jepa` | ablation: trained from scratch |

The `.json` next to each file is its record: SHA-256, byte breakdown, dev metrics during training,
full training config, data and teacher revisions, commit and package versions. `gate.json` holds
the thresholds a release must clear (`make gate`).

**Intended use.** Research on small world models and integer planning, in the simulated Push-T task.

**Inputs.** Two 64×64 RGB images from the Push-T renderer, area-downsampled from 224×224.

**Not suitable for** real robots, other scenes or other camera views. The models have only seen
clean renderings of one simulator, and goals 25 steps away.

**Training data.** Teacher latents of re-rendered frames from LeWM's Push-T dataset, which replays
human demonstrations from Diffusion Policy. Results and limitations are in the
[main README](../README.md).
