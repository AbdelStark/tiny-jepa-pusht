# 05. Observability

## Streams

**ONE-RESULT.** A successful pipeline command writes one JSON line to stdout
`{schema:1,kind:"complete",stage:Stage,run_id:Hash,outputs:Ref[],elapsed_ms:f64}`.
Read-only checks may return an empty output list. The [native command](02-public-api.md#commands)
has its own result type. Help is plain text. On failure stdout stays empty.
Route third-party progress away from stdout without buffering unbounded output.
No network metrics sink, hidden telemetry, cookies or external trace service.

```text
Event = {schema:1,kind:"event",run_id:Hash,stage:Stage,seq:u64,at:Time,
         elapsed_ms:f64,event:"start"|"progress"|"warning"|"finish",
         index:u32?,count:u32?,unit:"shard"|"update"|"task"|"check"|null,
         code:Code?,message:string}
Metric = {schema:1,kind:"metric",run_id:Hash,phase:"float"|"qat",step:u32,
          sec:f64,count:u32,enc:f64,dyn:f64,prop:f64?,grad_norm:f64,
          lr:f64,dev:Validation?}
Validation = {windows:u32,enc:f64,dyn_1:f64,dyn_3:f64,dyn_5:f64,
              copy_5:f64,prop:f64?}
```

Emit events on stderr. The parent assigns strictly increasing `seq` numbers
starting at 0. Start once after validation. Report a completed shard, training
log interval, completed evaluation batch or individual gate predicate.
Finish once on success. A [Failure](04-error-model.md#interfaces) replaces
finish on error. Preflight failures may have no run ID. Keep training metrics
as `metrics.jsonl` in the run directory with increasing step numbers per
phase. An absent proposal or unscheduled validation is null, never a zero
measurement. Flush each complete row. A truncated row invalidates completion.

## Interpretation

- **TRACE.** Join by `run_id` and parent file digests. Wall timestamps use
  UTC. Durations use one process-local monotonic clock, never subtraction
  across machines. Emit nonnegative milliseconds except explicit `sec` and
  `wall_seconds`. Record thread count, workers, dtype, device and library
  versions once in the run manifest.
- **TRAIN.** Report means over the actual `count` since the last log,
  the pre-clip gradient norm mean and last applied learning rate. Keep
  validation metrics separate. Record explained variance, per-layer peaks,
  scale and saturation counts with their denominators in the projection or
  [scale record](../rfcs/RFC-0004-integer-export.md#scale-record).
- **EVAL.** Count solved and completed tasks, distinct demonstrations,
  individual student plans and teacher batches. Report [timing scopes](08-performance-budget.md#measurement)
  separately. Zero-action has no planning latency. The UI shows local
  latency and plan digest and never sends them off-device.
- **VERIFY.** A parity failure records model and image hashes, seed, budget,
  field, first mismatching index and expected/observed scalar. A gate emits
  the predicate ID, pass/fail and observed value or missing field. Exit
  status carries failure even when logs are discarded.

## Redaction

**ALLOWLIST.** Serialise only the declared fields. Construct messages from
static text plus safe stage, field or relative artifact names. Limit messages
to 512 UTF-8 bytes at code point boundaries and escape controls. Drop home
paths, host names, credentials, query strings, environment dumps, raw tensor
or frame contents, arbitrary exception text and stack traces. Use synthetic
markers in tests across Python, native stderr, worker messages and the DOM.
Task indices, fixture scalars, aggregate counts and public hashes are
sufficient to localise a mismatch. Store research records locally until
[publication review](06-security.md#distribution).
