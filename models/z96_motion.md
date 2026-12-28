# z96_motion · Tiny JEPA for Push-T v1.1.0

[Graph](z96_motion.jepa) · [Registry](z96_motion.json) · [Decision](z96_motion.gate.json) · [Paired study](../results/motion/benchmark.json) · [Interactive results](https://abdelstark.github.io/tiny-jepa-pusht/evidence.html)

A distilled, action-conditioned JEPA-style latent world model with a learned action proposal and an additive motor prior. Intended for research and teaching in the pinned Push-T simulation. No validation on camera images, different actuators or real robots.

| Property | Release contract |
| --- | --- |
| Full file SHA-256 | `172c998122870513ccb5d5c5d4f8d71f3afb1040132c41e2199fe3b43bae9a03` |
| Source model | [z96_int8](z96_int8.json) · `bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772` |
| Input | Start and goal, each `uint8[64,64,3]` RGB. The planner also takes a seed and search budget. No state or velocity input. |
| Output | 25 two-axis commands, goal features, six latent states and terminal cost. A task allows 50 steps with a second plan if needed. |
| Graph | [v2 integer file](../docs/FORMAT.md), 182,384 bytes. The browser module adds 115,716 bytes, excluding interface, task files and host. |
| Planning | 30 rounds × 300 candidates, 30 elites, five 5-step transitions. Default planner seed 42. |
| Rights | [MIT](../LICENSE) for the adapted graph. See [training inputs and notices](../NOTICE). |

## Why the name fits

The encoder maps each image to a learned representation. The transition predicts a different observation's features given the start features and an action block. Search recursively applies that transition to compare future plans. It scores terminal feature distance without reconstructing pixels or predicting rewards. This is the mechanism behind the term “world model” here.

[I-JEPA](https://arxiv.org/abs/2301.08243) predicts representations across views. [V-JEPA 2-AC](https://arxiv.org/abs/2506.09985) illustrates action-conditioned prediction with a pretrained representation. Our [base recipe](../docs/rfcs/RFC-0003-student-training.md) distils a frozen [LeWorldModel](https://arxiv.org/abs/2603.19312) teacher and uses expert actions for imitation. The adapted student also has fixed arithmetic. These supervision sources matter when interpreting the JEPA label.

## Training and selection

The [base run](../docs/REPRODUCE.md#recorded-cpu-run) fits the projection, scalers and weights using the training partition of 157 demonstrations. The original demonstration split reserves nine for development and 19 for test. Labels come from the pinned teacher and rendered states. Only training windows contribute gradients. The model learns from the image renderer used by this project.

The [adaptation](../python/checks/adapt.py) starts with the float encoder, predicts the first 94 features of the original integer student and uses the change in the final two coordinates to estimate the sum of relative commands. It fits the visual transition and action proposal again. A fixed subnetwork integrates commands. Scaling the two motor coordinates by six increases their weight in squared distance. See [the complete objective, schedule and seeds](../docs/rfcs/RFC-0013-motion-student.md#representation-and-export).

Development informed the selected recipe. The selected model solved 127/200 on development and 170/270 on an extension from the same development demonstrations. Two additional adaptation-seed checks after selection gave 132/200 and 175/270, then 128/200 and 166/270. Those runs shared the pretrained source and planner seed. They do not measure end-to-end training variability.

## Controls

In the [ordered study](../results/motion/benchmark.json), a hit requires joint Euclidean position error below 20 across both objects and wrapped T-angle error below 20° on the same step. The 950 continuations use 50 additional episodes per previously evaluated demonstration. Each goal comes from 25 steps later. Count any hit within 50 steps. The published rows use seeds 42, 43 and 44 in order. A deterministic controller runs once. The movement column covers 620 tasks with the initial T outside its own position or angle tolerance.

<!-- motion:start -->

| Controller | Hits out of 950 by seed | Mean success | T must move (620) | Generated pushes (190) |
| --- | ---: | ---: | ---: | ---: |
| [v1.1](z96_motion.jepa) | 657 / 649 / 656 | 68.8% | 57.5% | 50/190 |
| [v1.0](z96_int8.jepa) | 396 / 410 / 401 | 42.4% | 35.8% | 27/190 |
| v1.1 proposal only | 471 | 49.6% | 40.3% | 29/190 |
| v1.1 motor dynamics only | 563 / 559 / 550 | 58.7% | 46.7% | 48/190 |
| Straight pusher | 399 | 42.0% | 33.2% | 75/190 |
| v1.1 without proposal | 647 / 641 / 626 | 67.2% | 56.6% | 56/190 |
| v1.0 proposal only | 395 | 41.6% | 33.5% | 18/190 |
| v1.0 narrow search | 426 / 446 / 440 | 46.0% | 39.3% | 26/190 |
| v1.0 narrow search + correction | 669 / 695 / 677 | 71.6% | 61.0% | 66/190 |
| v1.0 proposal + correction | 634 | 66.7% | 55.6% | 57/190 |
| Mixed predictor | 464 / 478 / 477 | 49.8% | 45.0% | 31/190 |
| Mixed predictor + correction | 700 / 704 / 712 | 74.2% | 63.9% | 69/190 |

<!-- motion:end -->

The [protocol](../docs/rfcs/RFC-0013-motion-student.md#cohorts-and-estimands) fixed the primary comparison locally before scoring these episodes. The original freeze digest is `0baaccddc702233355547a41c47fdb009a5369cc0dc15ad892ef6d31a14afe02`. This timestamp was recorded locally. We published the receipt after observing the outcomes.

- **Primary comparison.** The gain over v1.0 was 26.5 percentage points, with a paired 95% demonstration-bootstrap interval of +22.7 to +30.2 points. All 19 demonstration means increased. The change includes encoder, dynamics, cost weighting and proposal fitting. This comparison cannot isolate one cause.
- **Learned effects.** Search gained 19.3 points over the new proposal alone [+15.1, +23.4]. Restoring learned visual transitions gained 10.2 points over the motor-only transition [+6.7, +13.3]. The motor-only control retains the original start and goal features, inverse head, search and integrated axes. The original v1.0 planner gained only 0.8 points over its own proposal [−2.5, +4.0].
- **Smaller control.** Removing the proposal saves 16,920 bytes and starts search at zero in normalized units. The measured contribution of the proposal was +1.7 points [−1.1, +4.7]. These data do not establish equivalence.
- **Analytic controls.** Narrow search halves the initial deviation. Correction adjusts the plan with blue-pixel centroids and a free-space actuator response assuming zero starting velocity. It runs outside the graph. The mixed predictor uses 32,768 additional simulated paths and narrow search. Its outcomes and digest are included for context. Its weights and training inputs are outside this release.
- **Stress test.** Each of 190 separate episodes supplies a starting state for a generated, reachable push. Each goal moves the T by at least 40 units or turns it by at least 40°. Construction replay solved 190/190. Generating initial motion toward the block favors the straight pusher. Its 75 successes exceed the new model’s 50. Stress runs use seed 42 only.

Only the primary contrast has a preselected decision rule. Secondary intervals are descriptive without adjustment for multiple comparisons. Seed averages describe planner randomness. They do not multiply the number of independent tasks.

## Forecast check

At step 25, divide visual MSE by mean target variance across the 950 windows and six time points. All models use the same frozen v1.0 targets, excluding the two rescaled coordinates. Lower is better.

| Model | Recorded commands | Another episode | Zero commands | Reversed | Copy start |
| --- | ---: | ---: | ---: | ---: | ---: |
| v1.0 | 0.601 | 1.449 | 1.380 | 0.966 | 1.467 |
| v1.1 | 0.521 | 1.384 | 1.331 | 0.905 | 1.437 |

Recorded commands beat permuted commands in 97.2% of v1.1 windows. The normalized input conversion clipped 91 of 47,500 scalar values. The test probes action sensitivity on recorded paths. It cannot certify accurate ranking of unfamiliar contacts. The [replay](../python/checks/replay_motion.py) checks each five-step boundary.

## Size and prior work

Count weights and biases actually stored after folding normalization. The encoder has 82,064 coefficients, the predictor 76,128 and the action head 15,602. This yields 158,192 in the predictive core and **173,794** in the controller, including **1,586 fixed entries**. The file comprises 172,976 int8 weights, 3,272 bytes of int32 biases, 3,320 bytes for requantization, a 2,688-byte directory and a 128-byte header.

[LatentTinker’s source](https://github.com/kashyin0810/latenttinker/blob/23b33d1a2964ab9649edbe8f9d3dca83f03bd1c6/src/core.js#L434-L477) gives 13,066 parameters including the readout for a toy robot. [ORBIT’s export](https://github.com/ArtAndrew/tiny-jepa-lab/blob/26a85a0f5bfeaf7afd5aef42c54a08e2bcf5c6a0/artifacts/action_jepa/manifest.json) gives 105,824 in its encoder and predictor for a ball simulator. These smaller counts rule out an unrestricted parameter record. File sizes also depend on encoding. We have no matched survey establishing a Push-T byte record.

## Rebuild and timing

An [independent rebuild](../docs/REPRODUCE.md#motion-release-verification)
from the 36 verified label shards reproduced the graph and calibration.
On the reference host the native p95 was 137 ms and the browser module
p95 was 415 ms per plan. Each distribution contains 20 timed calls with
fixed inputs after three warmups. Those times exclude simulation.

## Limitations and reproduction

- The 950 episodes are disjoint from earlier evaluation episodes. We screened exact image and visible-pose matches. Similar states and shared demonstration histories remain. Teacher exposure is unknown. A claim about new demonstrations requires independent sources.
- Different command scaling, contact dynamics, unseen velocity or an occluded pusher can defeat the motion approximation. Neither observation includes velocity. Use the stress results when assessing this risk.
- The [browser replays](../web/replays.json) use a separate simulator. On the 50 public tasks, v1.1 solved 31 and v1.0 solved 19. Fifteen changed from miss to hit and three from hit to miss. These are diagnostics. The original [211/500 result](../results/test/z96_int8.json) belongs only to v1.0.
- Follow the [reproduction guide](../docs/REPRODUCE.md#motion-student). `make evidence` recomputes the comparison offline. `make replay-motion` requires verified inputs. `make adapt` needs the original checkpoints and label shards. Integer plan equivalence begins at identical model, image, solver and seed bytes.
