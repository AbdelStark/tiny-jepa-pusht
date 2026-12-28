# RFC-0010: Offline simulation and interactive replay

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v1.0

## Summary

Ship a static bundle with one verified model and a fixed sample of 50
test tasks. Run the planner and local simulator in a dedicated worker.
Expose the input frames, prediction error, plan hash and solver timing while
keeping demonstration outcomes separate from release measurements.

## Motivation

A visitor following [the scope](../spec/00-overview.md#source-of-intent)
can compare the imagined and observed trajectory only if they belong to the
same episode. A slow reply after a goal drag must not advance a reset world.
The current unflagged placeholder also shows why the page needs positive
evidence of promotion.

## Goals

- Verify the local bundle before enabling interaction or making a training claim.
- Make stop, reset, task navigation and keyboard goal movement safe during planning.
- Reproduce local batch outcomes in the page and the headless runtime.

## Non-Goals

- No remote calls after local asset acquisition, control of real hardware, online learning or use of browser scores as release results.

## Proposed Design

### Bundle

`demo NAME [--n N]` selects the first N indices of
`default_rng(0).permutation(500)` for the frozen test pairs, preserving that
order. Use the original first and goal state values cast to f64.
`id=1000·episode+start` must be unique. For a distributable bundle, N=50
and the selected model must pass [promotion](RFC-0011-release-evidence.md#promotion).

```text
Task = {id:u32,start:f64[7],goal:f64[7]}
Tasks = {schema:1,kind:"demo_tasks",pairs_sha256:Hash,selection_seed:0,rows:Task[]}
Bundle = {schema:1,kind:"bundle",model:Ref,module:Ref,tasks:Ref,
          status:"fixture"|"candidate"|"released",registry_sha256:Hash?,
          gate_sha256:Hash?,runtime_commit:Commit}
```

Write `web/model.jepa`, `web/jepa_pusht.wasm`, `web/tasks.json` and
`web/bundle.json`. Validate relative names, sizes, digests and response
status before instantiation. Limit manifest and tasks to 64 KiB each.
Reject non-finite states and angles outside [0,2π). Do not clamp recorded
positions to canvas bounds. Only a verified non-smoke graph with both
evidence digests may use `released`. Build and CI check those digests
against trusted records. Local bundle consistency cannot authenticate
a compromised origin. Mark a smoke fixture as untuned, a candidate as
unverified, and a missing manifest as a loading error. The initial text
makes no performance claim. Serve same-origin assets with correct module
MIME and the [browser policy](../spec/06-security.md#local-boundaries).

### Worker protocol

```text
Request = {id:u32,generation:u32,type:"load"|"reset"|"plan"|"step"|"runTask",args:Args}
Reply   = {id:u32,generation:u32,result:Value} | {id:u32,generation:u32,error:Failure}
load    {} -> {bytes:u32,latent:u16,samples:u16,iters:u16,smoke:bool,status:string}
reset   {start:f64[7]} -> {state:f64[7]}
plan    {task:u32,replan:u8,goal:f64[7],state:f64[7]?}
        -> {obs:RGB,target:RGB,env:f64[25,2],path:f64[25,7],hash:Hash,
            imagined:f64[6],ms:f64}
step    {action:f64[2],goal:f64[7],measure:bool}
        -> {state:f64[7],success:bool,distance:f64?}
runTask {task:Task} -> {success:bool,steps:u8,hashes:Hash[]}
```

Use one worker, one model, a live simulator and a separate scratch simulator.
Serialise state-changing calls. Allow only the listed messages and payloads.
A new run, stop, navigation, custom goal or benchmark advances the generation
**before** awaiting reset. Snapshot tasks. Cancel outstanding promises once,
ignore stale replies and check generation after each await and before dispatch.
Permit one active episode or benchmark. A synchronous in-flight call may
finish but it must not affect the new world. A 30 s unanswered request,
worker error or failed load settles all pending promises, terminates the
instance and offers a local retry. Free simulator handles and model on
shutdown. No looping background retries.

### Simulation

Keep [the current contact model](../../rust/src/sim.rs) as the port.
State uses block origin, not centre of mass. Reset clears cached contacts,
sets centre to origin plus rotated `(0,45)` and takes one 0.01 s settling
step. Each action sets `target=agent+100·action`. For ten substeps of
0.01 s update velocity by `dt·(100·(target−agent)−20·velocity)`, integrate
and resolve disc/wall contact against the two rectangles. Retain the
existing ten impulse iterations, cache persistence three and zero block
velocity retention. Render the 512-square scene with its static floor
marker, bilinear to 224 then area downsample to 64. Use unmodified recorded
start pixels on the first plan and the settled live state for execution.
Replan after 25 actions with [the same seed rule](RFC-0008-evaluation.md#policies).
Stop on first success or step 50. Custom trajectories are illustrative.

### Interaction

Expose Run, Stop, Run again, Next task, benchmark and cancel. Allow
pointer translation of the goal and focused keyboard arrows by 5 px,
with Shift for 20 px. Clamp edited block origin to [80,430] per axis.
Translate the goal agent by the same delta, clamping it to [22,490].
Mark custom goals and exclude them from benchmark counts. Never give
preview state to the planner.

On each plan show actual file bytes, candidate count `S·I`, duration,
digest, original inputs and preview pusher path. Chart unsquared Euclidean
latent distance to the encoded goal for blocks 0..5 and actual encodings
every five steps. Use initial distance as denominator for percentages.
For zero initial distance show raw distances with units. At a replan
keep both predictions with separate plan indices, and one actual value.
Show missing values as unavailable. Provide a text table, distinct line
styles, focus indicators, live status and a reduced-motion mode with no
artificial delays. Clear stale frames, chart and diagnostics on reset.
Retain the test hook `window.jepaDemo.benchmark(count) -> Promise<Outcome[]>`,
`Outcome={id:u32,success:bool,hashes:Hash[]}`. Count only completed tasks.

## Alternatives Considered

- Main-thread planning removes message plumbing but delays Stop and keyboard input for the entire call.
- Recorded video avoids simulator drift but prevents changes of goal and inspection of a fresh plan.
- Showing results from the local port as official scores hides differences in collisions and rasterisation.

## Drawbacks

An extra simulator uses memory. Matching a finite replay suite cannot prove
identical contact behaviour. The public task sample limits blindness.

## Migration / Rollout

Version task data and add a receipt first. Keep the existing page usable
with explicitly marked development bundles. Switch the producer and consumer
together, then promote, rebuild and verify the whole static directory.

## Testing Strategy

- Keep 12 simulated 25-step contact trials, at least four moving the block >1 px, maximum absolute position error <0.05 px, and mean RGB absolute difference <0.4 per tested frame. Check wraparound and equality at thresholds.
- Test first-plan hash, six local tasks including every replan hash, navigation during the planning delay, repeated Stop, drag and keyboard goal edits, a zero-distance chart and reduced motion.
- Fail a missing asset, swapped digest, duplicate task, wrong state size, worker timeout and crash. Require no stale hash, no unresolved request and usable recovery.

## Open Questions

None. The simulator remains a demonstration surface.

## References

- [Page](../../web/index.html), [worker](../../web/worker.js) and [browser test](../../tests/e2e.cjs)
- [ABI](RFC-0007-runtime-interfaces.md#abi)
