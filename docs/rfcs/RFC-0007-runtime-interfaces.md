# RFC-0007: Native and browser planner interfaces

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.3

## Summary

Use one native planner implementation behind a C-compatible ABI compiled
for native and browser targets. Keep the existing symbol layout, validate
host inputs before borrowing buffers and expose deterministic lifetimes.
The reference remains independent.

## Motivation

The [public contracts](../spec/02-public-api.md#python) span arrays, files,
raw pointers and growable linear memory. A short Python start vector and
an oversized browser view both invalidate a size assumption in a native call.
These faults must be stopped before crossing the boundary.

## Goals

- Preserve seed bits, configuration and all outputs across bindings.
- Reject invalid shapes and sizes before any unchecked access.
- Release every handle and temporary allocation on every exit path.

## Non-Goals

- No foreign-pointer sandbox, remote inference, shared mutable simulator or stable UI framework API.

## Proposed Design

### ABI

The source of the symbol names is [ffi.rs](../../rust/src/ffi.rs).
`M` and `S` are opaque model and simulator handles. `size` means `size_t`
on native and u32 in the browser module. The signatures use element counts,
not byte counts except for raw bytes and allocators.

```text
jepa_alloc(len:size) -> u8*
jepa_dealloc(ptr:u8*, len:size) -> void
jepa_last_error(out:u8*, cap:size) -> size
jepa_open(raw:const u8*, len:size) -> M*
jepa_close(m:M*) -> void
jepa_info(m:const M*, field:u32) -> u32
jepa_encode(m:const M*, image:const u8*, z:i16*) -> i32
jepa_rollout(m:const M*, start:const i16*, actions:const i16*, blocks:size, out:i16*) -> void
jepa_plan(m:const M*, obs:const u8*, goal:const u8*, seed:u64,
          samples:u32, elites:u32, iters:u32, init_std:u32,
          actions:i16*, env_q16:i32*, imagined:i16*, goal_z:i16*,
          hash:u8*, cost:i64*) -> i32
sim_new() -> S*
sim_free(s:S*) -> void
sim_set_state(s:S*, state:const f64*) -> void
sim_get_state(s:const S*, state:f64*) -> void
sim_step(s:S*, ax:f64, ay:f64) -> void
sim_render(state:const f64*, side:size, rgb:u8*) -> void
sim_success(state:const f64*, goal:const f64*) -> i32
```

| Input or output | Required capacity |
| --- | --- |
| image, obs, goal | each 12,288 u8 |
| encode result, rollout start, goal_z | each d i16 |
| rollout actions, out | 10B and (B+1)d i16 for B in 1..5 |
| plan actions, env_q16, imagined | 50 i16, 50 i32, 6d i16 |
| hash, cost | 64 ASCII bytes without NUL and one i64 |
| simulator state, goal, render output | seven f64 each and `3·side²` u8, side 64 or 224 |

`jepa_info` fields 0..11 return image side, d, span, horizon, samples,
elites, iterations, initial std, minimum std, smoke, proposal and raw byte
length respectively. Unknown field returns `0xffffffff`. `sim_success`
returns 0 or 1. Caller provides live aligned pointers, initialised inputs,
non-overlapping writable outputs and sufficient capacities. No borrow
outlives a call. One owner frees each resource. Allocations align to 8 bytes,
use at least one byte, fail with null on unsupported layout and must be
freed with the original length. Null close/free is a no-op.

`jepa_open` owns the decoded data. Reject null and invalid length before
forming a slice. Copy results only after complete validation and success.
`jepa_encode` and `jepa_plan` return 0 or −1. `jepa_last_error` returns
full UTF-8 byte length, copying at most cap bytes without a terminator.
Allow null output only for cap zero. Bindings read on the failing thread
before other calls and decode a code-point-safe prefix. Void operations
require validated arguments and cannot communicate recoverable errors.
No panic crosses the boundary. An unrecoverable module trap invalidates
the instance.

### Budget and ownership

The all-zero ABI tuple selects header defaults. Otherwise require a complete
valid override and inherit the header minimum deviation. Reject `samples=0`
with other fields set, `init_std>65535` and mismatched Python `min_std`.
A high-level zero-iteration call supplies positive sample and elite counts.
Validate the seed range before passing an unsigned value or a `bigint`.

`NativeModel` and `Runtime` implement [the public API](../spec/02-public-api.md#native-and-browser).
Use model-derived capacities after successful open. Check the header against
`jepa_info` before first use. Protect a native handle with an active-call
count and a closing flag. Concurrent immutable model reads can proceed.
Close prevents new calls and waits for prior calls. Native context exit
and explicit close are idempotent. Validate simulator state as seven finite
numbers, actions as two finite numbers, and render side before dispatch.
Each simulator belongs to one worker and is freed independently.

The browser wrapper stores pointer/length pairs, frees partial allocations
on failure, and releases simulators before the model. Create typed views
**after** a potential memory growth and copy results into caller-owned
arrays. Accept only the specified constructors and exact lengths. One
runtime instance has one active call. An instance after close returns
`E_CLOSED`. Reject dynamic method selection outside the [worker protocol](RFC-0010-browser-demo.md#worker-protocol).

### Native command

`jepa-plan` implements [the command grammar](../spec/02-public-api.md#commands).
Validate duplicates, trailing arguments, output aliasing, decimal seed and
exact frame lengths. Read bounded files, use header solver settings, atomically
publish raw little-endian actions when requested and print one result.
Preserve the [exit and error contract](../spec/04-error-model.md#interfaces)
even for a failed output write.

### Conformance

Run [golden cases](../spec/07-testing-strategy.md#golden-cases) across the
reference, native library, native command where fields exist and both module
builds. Verify the raw output by independent little-endian encoding and
hashing. Run committed parity before overwriting a module for fresh parity.

## Alternatives Considered

- Independent implementations for each app would eliminate binding code but let evaluation and the demo drift.
- Length arguments on every existing symbol would help catch caller errors inside the ABI. Changing the ABI breaks deployed hosts. Enforce lengths at the checked wrappers and keep raw calls explicitly unsafe.
- Zero-copy output views save copies but become invalid on memory growth and subsequent calls.

## Drawbacks

Raw callers remain responsible for pointer provenance and capacity.
Closure bookkeeping and owned output copies add latency. Static module
compatibility depends on the selected SIMD feature.

## Migration / Rollout

Keep existing names and widths. Align C declarations with checked symbol
tests and document the tuple sentinel. Ship wrapper validation before
exposing untrusted inputs. Rebuild the module and rerun old vectors.

## Testing Strategy

- Cover short and long RGB buffers, wrong typed arrays, a strided valid image, a short start vector, partial block, unsafe seed, changed header and wrong minimum std.
- Force allocation failure during construction, memory growth between writes and reads, duplicate close and concurrent close during a plan. Check no partial writes or stale view.
- Verify thread-local independent errors, lengths 0/1/512, invalid CLI options, output alias and unwritable output. Compare the native file to the smoke actions byte for byte.

## Open Questions

None. A future length-bearing ABI must use distinct symbols.

## References

- [Native wrapper](../../python/jepa_pusht/native.py)
- [Browser wrapper](../../web/runtime.js)
- [Call failure model](../spec/04-error-model.md#interfaces)
