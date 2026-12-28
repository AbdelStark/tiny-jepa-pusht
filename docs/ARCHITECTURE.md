# From a recorded pose to an integer plan

The release target is one controller for the pinned Push-T simulation. The
[architecture contract](spec/01-architecture.md#ownership) assigns each
boundary to a module. The [runbook](REPRODUCE.md) separates offline
verification from the research stages that produce evidence.

## Learning path

1. Verify the pinned state and action arrays, recover episode offsets and
   split whole demonstrations. Fit action statistics only on nonterminal
   transitions in the 157 training demonstrations. Never estimate a scaler
   using evaluation tasks.
2. Select ordered training and development frames and render 224 × 224 RGB
   from the recorded state. The frozen teacher produces 192 values per frame.
   The paired student frame is an area resize to 64 × 64. Commit an immutable
   receipt for each completed shard. See [teacher and rows](rfcs/RFC-0002-teacher-labels.md#row-plan).
3. Fit and persist a sign-canonical 96-component projection on training
   labels. Learn an encoder, dynamics and proposal on valid same-episode
   windows. The [objective](rfcs/RFC-0003-student-training.md#network-and-objective)
   separates representation, multi-step prediction and proposal losses.
   Re-evaluate the saved projection and fused checkpoint on all dev windows.
4. Fold batch normalization, train on the quantization grid, then calibrate
   on 2,048 fixed training windows. Store integer tensors, per-channel
   multipliers and layer shifts in a [v2 file](FORMAT.md). The registry
   retains the full digest, byte counts, calibration and parent identities.

5. For [the motion variant](rfcs/RFC-0013-motion-student.md#representation-and-export),
   preserve 94 visual targets from the first graph. Learn two more
   coordinates from sums of commands between paired frames. Fit the
   transition and proposal again. A fixed subnetwork implements the
   command sum in the last two residual rows. A sixfold gain on these
   axes increases their weight in the search cost. Quantize and calibrate
   again. No additional inference code or observation enters the planner.

## Planning path

The graph consumes two RGB arrays in height, width, channel order. Four
stride-two convolutions leave a 4 × 4 × 32 feature map. Flattening it in
channel-first order preserves position for the final linear layer. The
proposal maps the start and goal latents to 50 coordinates. The predictor
takes a latent and ten coordinates, computes a residual, then adds it with
saturation. Five blocks simulate 25 actions. Squared distance from the
terminal latent to the goal defines cost.

Each planner call owns its random stream. Candidate zero uses the mean.
Other candidates perturb it with a centred sum of twelve 16-bit lanes.
Order by cost then draw index. Refit the mean and sample deviation on the
30 best of 300 candidates, repeat for 30 iterations, and roll out the final
mean. [Arithmetic and search](rfcs/RFC-0006-integer-planner.md#search)
specify rounding, saturation and tie handling. The planner draws no new
randomness from the host.

One action coordinate represents 1/8192 of a training standard deviation.
The file supplies mean and deviation in Q16. The solver returns integer
actions, 25 environment pairs, goal, six latent states and final cost.
Only the 100 little-endian action bytes enter the plan hash. The reference,
native library and browser compare every output independently.

## Two simulation paths

The [evaluation protocol](rfcs/RFC-0008-evaluation.md#protocol) reconstructs
pinned states and goals in the upstream Python simulator. It executes up to
25 actions before replanning and scores within a 50-step budget. A run must
retain ordered outcome bits and companion task and demonstration lists.

The [paired study](rfcs/RFC-0013-motion-student.md#cohorts-and-estimands)
runs both graphs on the same 950 additional episodes using three seeds.
It resamples the 19 source demonstrations as whole units. A separate
set of 190 simulated pushes probes different contacts. The [model card](../models/z96_motion.md)
gives the exact denominators, interventions and limitations.

The [local demo](rfcs/RFC-0010-browser-demo.md#simulation) uses a separate
floating-point physics and rendering port. A worker owns the simulator and
model handles. A generation counter invalidates late replies after reset.
The UI shows the predicted latent distances and executed poses. Editing a
goal creates a custom task. Neither these trajectories nor the six-task page
test supply evaluation scores. Integer agreement begins with identical RGB
bytes, graph, seed and budget.

## Numerical boundaries

The student scaler uses a two-pass population standard deviation on
1,965,258 nonterminal training transitions, independent of the shard prefix.
The upstream teacher adapter uses the nonterminal transitions of all
demonstrations for comparison. Changing the student population requires
new training and export. Replacing two header fields cannot adapt the
learned predictor and proposal to a different action unit.

Fit covariance in f64 with divisor `F−1`. The projection preserves unwhitened
teacher coordinates in a learned subspace. The ratio of selected eigenvalue
sum to full eigenvalue sum measures explained variance. Save the actual
f32 mean and columns. A repeated eigensolver call can rotate a tied subspace.
During training fold running means and variances into convolution weights
and biases before simulating quantized weights. Keep f32 masters. Grid
selection, bias export and Q16 conversion round ties to even. Deployed
division rounds ties away from zero.

Only the first two verified shards supply calibration. Take the first
2,048 elements of `starts[::4]` among 9,884 eligible training starts.
Run expert actions, one seed-0 noise tensor and twice that same tensor.
Reroot each rollout at the initial encoding. Preserve the circular proposal
pairing across batches. Measure affine outputs before ReLU. Initial and
rolled latents, goals and predictor residuals share the same scale. Apply
1.25 headroom and the [action-domain floor](rfcs/RFC-0004-integer-export.md#calibration).

For a 65,536-term row, `65536 × 32768 × 127 + 2³¹ = 2³⁸` bounds the
accumulator magnitude. `2³⁸ × (2²⁴−1) + 2⁶¹ < 2⁶³` even including the
largest rounding offset. Widen after at most 256 products in an i32 partial
sum. Clamp activations to [−32768,32767] and actions to [−32767,32767].
Saturate the predicted delta and the widened residual addition separately.

## Ordering and state ownership

For a zero seed initialize the stream to `0x9E3779B97F4A7C15`. Apply xor
shifts right 12, left 25, right 27, keeping 64 bits. Multiply by
`0x2545F4914F6CDD1D` modulo 2⁶⁴ only for output. Draw in candidate then
coordinate order. Compute elite variance around the rounded mean with
divisor `K−1`, then floor the square root and enforce the stored minimum.

Each active task owns a queue and an independent replan counter. Use
`(seed << 40) XOR ((1000 × episode + start) << 8) XOR counter`.
Increment only after successful planning. Discard the queue at reset or
completion. Gather worker results by task index, regardless of completion
order. Stop successful slots and score the final allowed step before timeout.

In the browser a request carries `{id,generation,type,args}`, and a reply
echoes both identifiers plus either `result` or `error`. Stop, navigation,
goal changes and new runs advance the generation before reset and settle
pending calls. Stale replies cannot update the new task. Predictions use a
separate scratch simulator. Copied results survive buffer reuse, linear
memory growth and model close. The [worker contract](rfcs/RFC-0010-browser-demo.md#worker-protocol)
defines the five message types and timeout recovery.

The contact regression requires at least four of twelve trials to move the
block more than one pixel. Maximum coordinate error must stay below 0.05
pixels. Each comparison frame must have mean absolute RGB error below 0.4
byte levels. These bounds cover specific reset and contact fixtures. They
give no uniform error guarantee for longer trajectories.
