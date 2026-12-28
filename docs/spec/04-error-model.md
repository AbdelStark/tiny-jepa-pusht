# 04. Errors and recovery

## Interfaces

```text
Failure = {schema:1,kind:"error",code:Code,stage:Stage|"plan"|"load"|"build",
           field:string?,message:string,retryable:bool,run_id:Hash?}
```

**NO-PARTIAL-SUCCESS.** Emit one terminal failure for the outer operation,
including its stage and stable code. Discard pending outputs. Keep the last
verified result readable. A failed gate, partial episode set or interrupted
run never yields success. Do not retry a task to improve a result.

- Python validation errors subclass `ValueError`, acquisition and local I/O
  errors subclass `OSError`, remaining failures subclass `RuntimeError`.
  Each exposes `.code: str` and `.field: str | None`. Keep the original cause
  locally. Do not print an unfiltered exception chain by default.
- Native `Result::Err(String)` starts with `CODE `. An ABI open failure gives
  null, a fallible operation returns −1, and `jepa_last_error` reports the
  same code on the calling thread. Output buffers remain unchanged on a
  recoverable failure. Invalid raw pointers violate the caller contract.
- Both command lines use exit 0 for success or help, 2 for usage, 1 for
  operational failure or rejected evidence, 130 for handled interruption.
  Emit the failure as JSON on stderr. A usage hint can follow in `message`.
- A browser call throws or rejects `Error & {code:string}`. The worker
  serialises the code and safe message. A cancelled request settles once and
  cannot update a newer episode. The page shows the recovery action in text.

## Failure catalogue

`Code` is exactly one of the following. Only `E_FETCH` marked transient
may set `retryable=true`. The stage and field disambiguate related failures.

| Code | Trigger | Required action |
| --- | --- | --- |
| `E_USAGE` | unknown, duplicate or conflicting arguments, invalid count or seed | reject before any file or library access, name the option |
| `E_CONFIG` | invalid TOML, dimensions, device, unsafe path or wrong workspace | reject before reserving an output, show the key |
| `E_DEPENDENCY` | absent or incompatible runtime, import, native symbol, simulator method or precision | stop and name the required component and setup target |
| `E_FETCH` | timeout, unavailable source, redirect policy or HTTP error | discard temporary file and apply the [bounded retry rule](06-security.md#acquisition) |
| `E_INTEGRITY` | digest, source length, bundle or parent mismatch | refuse consumption, re-fetch pinned inputs or regenerate from the changed parent |
| `E_SCHEMA` | bad version, duplicate key, wrong field type, unknown core field | refuse implicit conversion and name the record |
| `E_DATA` | invalid offsets, split collision, non-finite rows, sparse shard prefix, misaligned block | reject the input set, identify index without logging pixels |
| `E_CHECKPOINT` | unexpected parameter, unsafe payload, incompatible fusion, projection or shapes | reject before applying state, load the matching run |
| `E_NUMERIC` | invalid variance, non-finite loss, gradient, scale or parameter, overflow at conversion | abort before publishing the affected step or graph, record phase and layer |
| `E_FORMAT` | invalid v2 layout, header, directory, tensor range, graph or packing | reject before creating a model or planning |
| `E_LIMIT` | resource limit, allocation refusal, excessive graph or solver work | refuse before growth where possible, reduce the request |
| `E_INPUT` | image, action, state, CEM or buffer contract violation at call time | make no call with invalid buffers, correct inputs |
| `E_CLOSED` | closed model, invalidated simulator or worker generation | use a new instance and reset |
| `E_BUSY` | another writer, existing different completed run, active promotion | preserve both identities, wait for the owner or choose a new work root |
| `E_IO` | missing local file, permission, disk, flush or rename failure | preserve committed outputs, repair storage and retry the stage manually |
| `E_EVAL` | world failure, missing task, impossible outcome, mismatched paired tasks | close resources and discard the whole result |
| `E_PARITY` | any reference, native, rebuilt or committed disagreement | fail verification, retain first divergent fixture and field |
| `E_GATE` | absent required evidence, stale report, smoke model, threshold, provenance or rights failure | list all failed predicates and block promotion |
| `E_WORKER` | worker crash, rejected message, timeout or module trap | reject pending calls, terminate the worker and offer local reload |
| `E_CANCELLED` | stop, superseded request or handled interrupt | close pools and temporary outputs, retain committed shards |
| `E_INTERNAL` | unexpected invariant failure | fail closed, record a redacted diagnostic, investigate before reuse |

## Precedence and cleanup

Validate syntax and containment, then resource ceilings, identity, structure,
cross-record invariants and domain checks in that order. For a v2 envelope,
check fixed header availability, magic, version and declared lengths before
the embedded digest. Digest failures use `E_INTEGRITY`. A valid digest with a
bad tensor is `E_FORMAT`. Map failed release predicates to `E_GATE` and
retain subordinate codes in the check list. On simultaneous worker failures
report the lowest failing input index among dispatched tasks after draining.
The original failure outranks a secondary cleanup error. Report cleanup as
a separate warning. Never claim recovery from process termination or an
unrecoverable allocator abort. [Receipts](../rfcs/RFC-0009-pipeline-records.md#commit-protocol)
define restart after a crash.
