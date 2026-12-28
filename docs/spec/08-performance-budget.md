# 08. Performance budget

## Workload

One call includes two `64×64×3` encodes, a proposal, 30 rounds of 300
candidates, 30 elites and a final five-block rollout. That is 9,000 candidate
scores and 45,005 predictor steps. For the release shapes, a predictor step
uses `106·192 + 192² + 192·96 = 75,648` weight products. Most work occurs
in those dense layers. A smaller CEM budget changes the algorithm being timed.

**ACCOUNTING.** Sum uncompressed file bytes once. The launch model has
`128 + 2688 + 172976 + 3272 + 3320 = 182384` bytes, including all metadata.
The teacher comparison is a checkpoint file of 72,290,721 bytes. Record
format differences and avoid treating this ratio as parameter, memory or
speed improvement. Report module bytes, task JSON and other web assets
separately. Record transfer compression only as an additional measurement.

## Measurement

```text
Timing = {schema:1,kind:"timing",host:Host,runtime:"native"|"wasm",
          toolchain:string,build:Commit,model_sha256:Hash,runtime_sha256:Hash,
          obs_sha256:Hash,goal_sha256:Hash,seed:string,cem:CemConfig,
          warmups:3,samples_ms:f64[20],p50_ms:f64,p95_ms:f64,
          plans_per_second:f64,peak_bytes:u64,memory_scope:"rss"|"linear",
          module_bytes:u64,plan_sha256:Hash}
```

Use one warmed model and one caller. Time the entire synchronous native
binding or `Runtime.plan` with monotonic time, including copies and
environment conversion. Exclude loading, rendering, UI, compilation and
logging. Use [fixed black and white images](11-baseline.md#integer-vector),
seed 0, release optimisation, SIMD-enabled module, identical solver fields
and a quiet, plugged-in host. Run three warmups and 20 consecutive timed
plans. Verify outputs after each call. Report median as mean of sorted
positions 10 and 11 (one-based), p95 as position 19, throughput as
`20000 / sum(samples_ms)`. Never remove slow samples. Measure fresh process
peak RSS for native including the host interpreter and module memory high
water in bytes for web. Record exact CPU, core count, OS, compiler, host
runtime, flags and thread counts with both records.

Do not mix this microbenchmark with `plan_ms` measured inside a live
evaluation. That timing includes host scheduling effects and excludes
preprocessing. A teacher batch has a duration and size, not a population
of identical individual latencies.

## Qualification

These are derived release budgets, not universal hardware guarantees.
Use the same 64-bit arm64, 16-logical-CPU, 48 GiB reference class as
[the initial probe](11-baseline.md#timing-probe). First run the pinned
control on the candidate host. Its p95 must be at most 180 ms native and
550 ms in the module to qualify the host. Record an unqualified machine
as diagnostic only. Never buy a pass by changing the model or budget.

| Budget | Required for candidate | Basis |
| --- | --- | --- |
| Native planning | p95 ≤ 250 ms and ≥ 4 plans/s | two calls in a 50-step episode leave time for simulation |
| Browser module planning | p95 ≤ 750 ms and ≥ 1.33 plans/s | replan only after 2.5 s of simulated actions, allow interaction headroom |
| Native memory | peak RSS ≤ 512 MiB in isolated planner process | exclude training framework imports from the inference path |
| Browser memory and code | peak linear memory ≤ 8 MiB and uncompressed module ≤ 160 KiB | multiple of the observed high water and space for checked bindings |
| Research preflight | check ≥ 8 GiB free scratch and ≥ 16 GiB addressable RAM for the standard 36-shard run | 230,545 RGB frames alone occupy about 2.64 GiB. Keep shard processing and validation batched. |

For a miss, repeat the complete control/candidate pair once, retaining both.
A confirmed miss blocks release pending a fix or amended budget with evidence.
Profile encode, per-step dot products, top-k selection and copy/allocation
time separately. Compare against scalar reference vectors after any change.
Do not gate routine shared CI on wall time. **RISK: host variance.** The
release maintainer archives control and candidate distributions together.
If no host qualifies, resolve [the timing question](../rfcs/RFC-0012-delivery.md#open-questions)
before tagging.
