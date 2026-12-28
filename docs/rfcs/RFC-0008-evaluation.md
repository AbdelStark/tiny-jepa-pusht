# RFC-0008: Closed-loop evaluation and paired outcomes

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v1.0

## Summary

Evaluate the native student inside the pinned simulator, retain each binary
outcome in sampling order and compare policies only on identical tasks.
Distinguish the comparison selection, development and held-out demonstrations
and report the effect of clustering.

## Motivation

The [control criterion](../spec/00-overview.md#release-criteria) can be
satisfied spuriously by switching task order, using browser physics,
counting an initial pose or comparing to a published number. The measured
unit is a system on a versioned set of tasks.

## Goals

- Recreate start/goal frames, decision budget and strict success rule for every task.
- Make student plans independent of worker scheduling and batch membership.
- Recompute every summary from persisted outcomes, including ties and empty-discordance cases.

## Non-Goals

- No equivalence to compressed upstream pixels, independent teacher training data or online scoring from the browser.

## Proposed Design

### Protocol

`evaluate(policy, data: ExpertData, episodes: Episodes) -> ResultRecord`
implements `pusht-rendered-v1`. Use `stable-worldmodel==0.1.1`,
`World("swm/PushT-v1",num_envs=n,image_shape=(224,224),max_episode_steps=100)`.
Create one environment per ordered pair. Pin renderer settings and reset
seeds. Record the input sampling seed separately. Use the wrapper's dataset
evaluation in wait mode. Require `_set_state` and `_set_goal_state` methods.
Pass their state and goal-state bindings, `goal_offset=25` and `eval_budget=50`.

`RenderedDataset.load_chunk(episodes,starts,ends) -> list[Chunk]` receives
exclusive ends `start+26`. Supply `pixels:u8[2,3,224,224]` from the first
and last stored states before settling, `state:f64[26,7]`,
`action:f32[26,2]` and `proprio:f64[26,4]` from columns 0,1,5,6.
Leave the seed column out of the chunk. The pinned loader stacks it into
array scalars that the environment rejects. Use a local World subclass with
`reset(*, seed=None, options=None)` forwarding `[42] * num_envs` as a
list of built-in Python integers when the dataset passes no seed. Preserve
explicit seeds. Keep the upstream evaluation loop unchanged. The simulator sets its initial state and does its
settling step. The policy's first observation is still the rendered stored
start. Later observations come from the live simulator. Keep the goal fixed.
The input differs from JPEG replay. Use the name `official` for the
[selection](RFC-0001-inputs-and-tasks.md#task-order), never a claim of
pixel-identical upstream evaluation.

At each step 1..50 success requires the joint Euclidean error in the first
four state coordinates strictly below 20 px and the wrapped angular
error strictly below π/9 radians. Ignore velocities. Freeze successful
environments. Use the OR over post-step terminal successes, excluding
time-limit truncation. No step-zero credit. Require exactly n boolean
outcomes. On exception or missing data close the world, renderer, thread
pool and handles in finally blocks, suppress no actionable exception and
return `E_EVAL` without a partial result.

### Policies

`StudentPolicy(file, episodes, *, cem=None, execute_blocks=5, seed=42, workers=4)`
shares one immutable native model. For each live environment with an empty
queue, area-resize latest observation and goal, plan, and enqueue the first
`5·execute_blocks` action pairs. Consume one pair per environment step as
f32. Do not feed state or a simulated preview to the model. Skip dead slots
using the pinned wrapper's mask. Never apply a non-finite action to a live slot.

**TASK-SEED.** For `id=1000·episode+start` require `start<1000` and
`id<2³²`. Use unsigned
`(base_seed << 40) XOR (id << 8) XOR replan_index` with an independent
counter per task, starting at zero, incremented after each successful plan.
Require `base_seed<2²⁴` and `replan_index<256`. The 25-action release
queue implies at most two calls per task. Collect by task index, independent
of future completion. Diagnostic subsets retain original pair identities.

`teacher_policy(teacher_dir,data,seed=42)` uses the verified frozen teacher,
[preprocessing](RFC-0002-teacher-labels.md#teacher-boundary), all-demo
comparison scaler and upstream solver. Use CPU bf16 autocast on model cost
with f32 results, batch size 1 inside the solver, 300 samples, top 30,
30 iterations, initial deviation 1, horizon and receding horizon 5,
action block 5, no warm start. Keep one seeded solver for the whole ordered
set. The teacher RNG depends on task order. Do not claim subset invariance.
`ConstantPolicy` emits two zero environment coordinates per step. It tests
the effect of tolerance and settling, without assuming a stationary block.

### Result record

```text
ResultRecord = {schema:1,kind:"result",protocol:"pusht-rendered-v1",
  system:string,tasks:"official"|"dev"|"test",pairs_sha256:Hash,
  split_sha256:Hash,model_sha256:Hash?,runtime_sha256:Hash?,policy:Policy,
  n:u32,successes:u32,success_rate:f64,wilson_95:f64[2],outcomes:string,
  by_demo:DemoCount[],wall_seconds:f64,plans:TimingSummary?,manifest:Manifest}
Policy = {kind:"student"|"teacher"|"no-op",seed:u32?,cem:CemConfig?,
  execute_blocks:u8?,scaler:"train"|"teacher"|null,workers:u16,
  teacher_settings:TeacherSettings?}
TeacherSettings = {samples:300,elites:30,iters:30,init_std:1,batch:1,
  horizon:5,block:5,precision:"bf16"}
DemoCount = {demo:i64,n:u32,successes:u32}
TimingSummary = {unit:"plan"|"batch",count:u32,p50_ms:f64,p95_ms:f64,
                 sizes:u32[],durations_ms:f64[]}
```

Write one ASCII 0 or 1 per task in `outcomes`. Use a student model and
native library hash, teacher checkpoint hash with null runtime hash or
both null for no-op. Only students carry integer CEM. Only teachers carry
teacher settings. No-op uses null seed, scaler, blocks and timing. Use one
worker for serial controls. Record actual student plan durations or whole
teacher solve-batch durations and sizes in call order. For concurrent calls
order by step then task index. Each student size is 1. Use conventional
median and nearest-rank p95. No padding with repeated batch averages.
Mirror the verified task set to `results/SET/tasks.json` and include the
ordered source demo IDs as `results/SET/demos.json` with
`{schema:1,kind:"demos",pairs_sha256:Hash,ids:i64[n]}`. Bind both in
the manifest. `by_demo` groups by ascending ID. Keep failures in the denominator.

### Statistics

For n>0 and integer `0≤k≤n` recompute `p=k/n` from the bit string.
Use `z=1.959964`, `q=1+z²/n`, centre `(p+z²/(2n))/q` and half width
`z·sqrt(p(1−p)/n+z²/(4n²))/q`. Clamp endpoints to [0,1].
Compare stored fractions with absolute tolerance 1e−12. Never gate on
display rounding. Intervals describe task counts. Correlated replays
from 19 test demos preclude treating them as independent trials.

`paired(a:ResultRecord,b:ResultRecord) -> {only_a:u32,only_b:u32,p_exact:f64}`
requires matching protocol, n, pair and split digests and actual ordered
pairs. Count both discordance directions. For `m=only_a+only_b` use
`min(1,2·sum(comb(m,j),j=0..min(only_a,only_b))/2^m)`. Return 1 when
m=0. Report discordances and the exact McNemar calculation as descriptive
only. No superiority or population-level inference from clustered tasks.

## Alternatives Considered

- Browser-only scoring would simplify distribution but changes contact dynamics and pixels.
- Per-batch reseeding is easy to parallelise. It makes a student failure depend on its neighbours.
- Treating all 500 tasks as independent yields narrower-looking uncertainty. Keep the existing Wilson gate explicit and expose per-demo counts.

## Drawbacks

The fixed teacher order can be slow. The official sample overlaps training
sources. Test states are partly public. The paired statistic does not
correct for within-demo dependence.

## Migration / Rollout

Introduce ordered task and demo records, per-task counters and policy
metadata before producing canonical measurements. Recompute unversioned
results. Keep experimental labels outside the canonical result directory.

## Testing Strategy

- Check reset with a list of Python integers, replay success, strict 20 px and π/9 boundaries, angular wrap, success on step 50, zero credit for step 51 and an already-close start.
- Force one task to terminate early. Compare every remaining plan under shuffled completions, one versus four workers and a singleton subset. Check closure on an exception.
- Check zero/all successes, 48/50, 28/500, 29/500, eight one-sided discordances (2/256), no discordance and rejected reordered or duplicate tasks. Verify that upstream percentage fields never enter fraction calculations.

## Open Questions

None. The comparison and held-out protocols have separate interpretations.

## References

- [Existing evaluator](../../python/jepa_pusht/evaluate.py)
- [Existing interval code](../../python/jepa_pusht/metrics.py)
- [Promotion](RFC-0011-release-evidence.md#promotion)
