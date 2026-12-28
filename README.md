# A Push-T world model in 287 kB

[LeWorldModel](https://arxiv.org/abs/2603.19312) (LeWM) learns to push a T-shaped block to a goal
pose from raw pixels, by imagining futures in a latent space. This repository distills its 72 MB
public checkpoint into a 287 kB integer network, and plans with it in about 10 ms on a CPU, natively
or in a browser tab.

- **It works on scenes it has not seen.** The student solves 404 of 500 tasks (80.8%) drawn from
  human demonstrations that were held out of its training.
- **It is measured in the official simulator**, with the LeWM task protocol and on real data.
- **Its plans are bit-identical** in NumPy, native Rust and WebAssembly. No floating point is
  involved between the input pixels and the plan.
- **It needs no GPU.** Labelling, training and evaluation ran on 4 virtual CPU cores.

![The browser demo: simulator on the left, the model's inputs and latent forecast on the right](docs/figures/demo.png)

## Results

<!-- BEGIN results -->
| System | Size | Official, 50 tasks | Held-out demos | Median plan |
| --- | ---: | ---: | ---: | ---: |
| LeWM teacher, upstream planner | 72.3 MB | 92.0% (46/50) [81, 97] | 89.0% (89/100) [81, 94] | 7.4 s |
| **Student, base int8** | 287 kB | 84.0% (42/50) [71, 92] | 80.8% (404/500) [77, 84] | 10 ms |
| Student, base int4 | 149 kB | 78.0% (39/50) [65, 87] | 73.8% (369/500) [70, 77] | 8 ms |
| Student, small int8 | 182 kB | 82.0% (41/50) [69, 90] | 69.8% (349/500) [66, 74] | 7 ms |
| Student, base int8, LeWM schedule | 287 kB | 84.0% (42/50) [71, 92] | 61.8% (309/500) [57, 66] | 13 ms |
| Do nothing | – | 0.0% (0/50) [0, 7] | 0.2% (1/500) [0, 1] | – |
| Replay the recorded human actions | – | 100.0% (50/50) [93, 100] | 99.6% (498/500) [99, 100] | – |
<!-- END results -->

Brackets are 95% Wilson intervals. Each task starts from a recorded state and asks for the state 25
steps later. It counts as solved if, within 50 steps, the pusher and block come within 20 px of the
goal and the block within 20°. *Official* is the 50-task draw of LeWM's evaluation script. *Held-out*
tasks come from 19 demonstrations that the student never saw. Latency is per plan on 4
vCPUs: with four plans in parallel for the student, and batch time divided by plans for the teacher,
which also evaluates 9,000 candidate futures per plan where the student evaluates 192.

**Against the teacher.** The student is about 8 points behind. On the same tasks it solves 42 of 50
against 46 (official) and 81 of 100 against 89 (held-out). Neither gap is statistically significant
(p = 0.34 and 0.17), but these samples are too small to call the two equal. The teacher ran on fewer
held-out tasks because it needs 7.4 s per plan on this CPU. Its 92% on official tasks is in line with
the 96.0 ± 2.8% in the LeWM paper.

The comparison is not like for like in one respect: the student replans every 5 steps, the teacher
every 25 with LeWM's own planner. On LeWM's schedule the student falls clearly behind on held-out
tasks (59 of 100 against 89).

![Success on held-out demonstrations for every variant](docs/figures/success.svg)

### What mattered

Each row changes one thing and compares outcomes on the same 500 held-out tasks (exact McNemar test).

<!-- BEGIN ablations -->
| Change | Before | After | Tasks gained / lost | p |
| --- | ---: | ---: | ---: | ---: |
| Drop symmetry augmentation | 70% | 50% | +42 / −141 | < 0.001 |
| Drop the teacher, train from scratch | 70% | 8% | +3 / −313 | < 0.001 |
| Small network instead of base | 81% | 70% | +35 / −90 | < 0.001 |
| int4 weights instead of int8 | 81% | 74% | +30 / −65 | < 0.001 |
| Plan once per 25 steps, as LeWM does | 81% | 62% | +21 / −116 | < 0.001 |
| Drop the proposal network | 81% | 70% | +34 / −87 | < 0.001 |
| Proposal network only, no search | 81% | 53% | +27 / −164 | < 0.001 |
<!-- END ablations -->

**Symmetry augmentation.** The dataset has 18,685 episodes but only 185 human demonstrations. Each is
replayed about 100 times with noise, always from the same start state. Away from the walls, Push-T
does not care if the whole scene is rotated, mirrored or shifted, so every trajectory can be moved to
a new place, re-rendered and labelled by the teacher. The moved actions replay in the simulator as
accurately as the originals (median block error 0.38 px against 0.36 px over 25 steps).

**A fixed arrival time.** Replanning every five steps helps only if the horizon shrinks as the
deadline approaches. In a pilot on 200 dev tasks with the small
model, replanning with a constant 25-step horizon cut success
from 54% to 20%: the planner always expects to arrive 25 steps from now, so the pusher never does.
Here each replan refines the unexecuted rest of the previous plan.

**The teacher.** The same network trained from scratch with LeWM's own loss mostly fails. That run
reused the distillation hyperparameters and was not tuned, so read it as "distillation is far easier
at this budget", not as a limit of small JEPAs.

**Search budget did not matter**, within the resolution of 200 dev tasks. LeWM's budget is the last
row. The shipped model uses the first, the cheapest.

<!-- BEGIN budget -->
| Samples × iterations | Elites | Rollouts | Dev success | Median plan |
| --- | ---: | ---: | ---: | ---: |
| 64 × 3 | 8 | 192 | 78.0% (156/200) [72, 83] | 8 ms |
| 100 × 5 | 10 | 500 | 74.5% (149/200) [68, 80] | 18 ms |
| 100 × 10 | 10 | 1,000 | 76.5% (153/200) [70, 82] | 35 ms |
| 300 × 5 | 30 | 1,500 | 77.5% (155/200) [71, 83] | 53 ms |
| 300 × 10 | 30 | 3,000 | 76.5% (153/200) [70, 82] | 104 ms |
| 300 × 30 | 30 | 9,000 | 74.0% (148/200) [68, 80] | 336 ms |
<!-- END budget -->

## Method

```
expert states ─► official renderer ─► 224 px ─► LeWM encoder ─► 192-D latent ─► top-96 PCA ─┐
                              └─────► 64 px ──► student ◄───────── regression targets ◄─────┘
```

1. **Targets that preserve the planner's cost.** LeWM scores a plan by squared distance between
   latents. The student regresses the teacher's latents projected on their top 96 principal
   directions. The projection is orthonormal and keeps 99% of the variance, so distances survive.
2. **Dynamics from real futures.** The predictor is trained to land on the teacher's encoding of
   frames that actually happened, one to five action blocks ahead. The teacher's own predictor is
   never imitated.
3. **A learned first guess.** A small network proposes a plan from the current and goal latents. The
   search starts there.
4. **Integers only.** Weights are 8-bit after a short quantization-aware phase, activations 16-bit.
   The cross-entropy search, its random numbers and its tie-breaking are integer too.

The student is four strided convolutions, a residual MLP predictor and the proposal network.
[Architecture](docs/ARCHITECTURE.md) and the [file format](docs/FORMAT.md) are documented separately.

## Try it

```bash
make serve          # http://localhost:8080, needs only Python
```

The page runs the simulator, renderer and planner in a Web Worker, with no server and no
dependencies. Drag the outlined T to set your own goal, or run the benchmark. The runtime is a
109 kB WASM file, not counted in the model size.

From Python, after `make setup native`:

```python
from jepa_pusht.format import load
from jepa_pusht.native import NativeModel

model = NativeModel(load("models/base_int8.jepa"))
plan, actions = model.plan(observation, goal, seed=0)   # two 64x64x3 uint8 images
print(plan.hash, actions.shape)                         # 25 (dx, dy) actions
```

## Reproduce it

```bash
make setup native
make data labels          # 160 MB of verified downloads, then a bit over an hour of labelling
make train export         # about an hour for the base model
make eval TASKS=test
make report               # rebuilds every table and the results figure from results/
```

[docs/REPRODUCE.md](docs/REPRODUCE.md) covers the details. Engineering safeguards:

- Data and teacher are pinned by revision and SHA-256; dependencies by lockfiles.
- The split is by human demonstration, not by episode. Test demonstrations are never rendered during
  labelling. The planning budget and schedule were chosen on 9 separate dev demonstrations.
- Every model and result file records its commit, package versions, CPU and model hash.
- CI checks lint, unit tests, cross-runtime golden plans, the page in Chromium, a
  [release gate](models/gate.json) on size and success, and that this README matches `results/`.

## Limitations

- **The teacher has an advantage on held-out tasks.** Its checkpoint was trained on the full dataset,
  including the demonstrations held out here. The student also inherits its latent space, so the
  teacher's exposure reaches the student indirectly.
- **Official tasks overlap training.** 47 of the 50 official tasks come from demonstrations in the
  student's train or dev sets. The held-out column is the one to trust for generalization.
- **Frames are re-rendered.** The evaluator draws start and goal images from the stored states instead
  of reading the dataset's compressed frames. They differ by about 0.3 grey levels on average.
- **Action statistics use the whole dataset**, held-out demonstrations included, as LeWM's do.
- **One training seed.** The intervals cover task sampling, not training variance.
- **Short horizon, one task.** Goals are 25 steps away. Longer goals, other blocks, other
  backgrounds and real images are untested.
- **The demo simulator is a port.** Reported results use the official simulator. On 200 dev tasks the
  port solved 159 and the official simulator 156.

## Repository

| Path | Contents |
| --- | --- |
| `python/` | data, labelling, training, export, NumPy reference, evaluation |
| `rust/` | integer planner and simulator port, built natively and for WASM |
| `web/` | browser demo |
| `models/`, `results/` | released files, their records, and per-task outcomes |
| `tests/` | cross-runtime and browser tests |

## Credits

This work builds on [LeWorldModel](https://arxiv.org/abs/2603.19312) (Maes, Le Lidec, Scieur, LeCun and
Balestriero, 2026) and its [checkpoint](https://huggingface.co/quentinll/lewm-pusht), on
[stable-worldmodel](https://github.com/galilai-group/stable-worldmodel) for the simulator and
evaluation, and on [Diffusion Policy](https://arxiv.org/abs/2303.04137) (Chi et al., 2023) for the
human demonstrations. States and actions come from the
[64 px redistribution](https://huggingface.co/datasets/JU9999/lewm_pusht_64px) of LeWM's dataset. The
from-scratch ablation uses SIGReg from [LeJEPA](https://arxiv.org/abs/2511.08544) (Balestriero and
LeCun, 2025). The simulator port follows [Chipmunk2D](https://chipmunk-physics.net) (MIT).

Code is released under the [MIT license](LICENSE).
