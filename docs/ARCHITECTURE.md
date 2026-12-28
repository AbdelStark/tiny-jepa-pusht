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

The [local demo](rfcs/RFC-0010-browser-demo.md#simulation) uses a separate
floating-point physics and rendering port. A worker owns the simulator and
model handles. A generation counter invalidates late replies after reset.
The UI shows the predicted latent distances and executed poses. Editing a
goal creates a custom task. Neither these trajectories nor the six-task page
test supply evaluation scores. Integer agreement begins with identical RGB
bytes, graph, seed and budget.
