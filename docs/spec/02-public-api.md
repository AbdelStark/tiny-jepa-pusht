# 02. Public API

## Stability boundary

From 1.0, support the commands, import paths, result fields and native symbols
listed here and in [RFC-0007](../rfcs/RFC-0007-runtime-interfaces.md#abi).
Helpers, training internals, scratch layouts and page DOM IDs remain internal.
See [compatibility](09-release-and-versioning.md#compatibility) for change rules.
These are target signatures. The [baseline](11-baseline.md#starting-point)
records gaps. Type notation follows [the schema conventions](03-data-model.md#notation).

## Python

```python
# jepa_pusht.format
CemConfig(samples: int, elites: int, iters: int,
          init_std: int = 8192, min_std: int = 1)
parse(raw: bytes) -> JepaFile
load(path: str | Path) -> JepaFile
serialize(header: Header, tensors: Mapping[str, Tensor]) -> bytes
JepaFile.with_cem(cem: CemConfig) -> JepaFile
JepaFile.byte_accounting() -> ByteCounts

# jepa_pusht.integer
plan_hash(actions: NDArray[np.int16]) -> str
IntegerModel(file: JepaFile)
IntegerModel.encode(image: RGB) -> Latent
IntegerModel.rollout(start: Latent, plans: Plans) -> Trajectories
IntegerModel.plan(observation: RGB, goal: RGB, seed: int,
                  cem: CemConfig | None = None) -> Plan
IntegerModel.to_env_action(plan: Actions) -> NDArray[np.float64]

# jepa_pusht.native
NativeModel(file: JepaFile)
NativeModel.encode(image: RGB) -> Latent
NativeModel.rollout(start: Latent, plan: Actions) -> Trajectory
NativeModel.plan(observation: RGB, goal: RGB, seed: int,
                 cem: CemConfig | None = None) -> tuple[Plan, NDArray[np.float64]]
NativeModel.close() -> None
```

`RGB=u8[64,64,3]` row-major RGB. `Latent=i16[d]`, `Actions=i16[50]`,
`Plans=i16[n,50]`, `Trajectory=i16[6,d]`, `Trajectories=i16[n,6,d]` with
`1 ≤ n ≤ 1024`. The first state is the encoded observation. Accept a
non-contiguous array only by making a contiguous copy of matching shape and
dtype. Public arrays have the specified dtype even if intermediates widen.
`to_env_action` also accepts a nonempty prefix of whole pairs up to 50
coordinates and returns `f64[pairs,2]`. The native plan always returns 25 pairs.
Never silently narrow user data. Internal reference operations may take widened
validated integers. Re-read `file.raw` or require an immutable validated instance
so a replaced header cannot determine an output allocation.

**PURE-CALL.** Plans use the supplied unsigned 64-bit seed, including zero.
`None` for the budget selects all five header fields. An override must preserve
the stored minimum standard deviation across all bindings. To change it, make
a new file with `with_cem`. Calls neither mutate inputs nor share outputs.
Close is idempotent and waits for active calls. A context manager closes
the native handle on exit. Invalid calls raise [typed errors](04-error-model.md#interfaces).

## Native and browser

```rust
Model::from_bytes(raw: &[u8]) -> Result<Model, String>
Model::encode(&self, image: &[u8]) -> Result<Vec<i16>, String>
plan(model: &Model, observation: &[u8], goal: &[u8],
     seed: u64, cem: CemConfig) -> Result<Plan, String>
```

`Plan { actions: Vec<i16>, cost: i64, hash: String, imagined: Vec<i16>,
goal: Vec<i16> }` uses a flattened trajectory in time-major order.
`CemConfig { samples: usize, elites: usize, iters: usize, init_std: u16,
min_std: u16 }` validates before allocation. Reject invalid inputs with a
stable code prefix. Restrict unchecked graph methods to internal use.

```ts
Runtime.load(wasm: BufferSource, model: BufferSource): Promise<Runtime>
Runtime.encode(image: Uint8Array): Int16Array
Runtime.plan(obs: Uint8Array, goal: Uint8Array, seed: bigint,
             cem?: [number, number, number, number]): PlanView
Runtime.close(): void
type PlanView = {actions: Int16Array, env: [number, number][],
  imagined: Int16Array, goalZ: Int16Array, cost: number, hash: string}
```

The tuple orders samples, elites, iterations and initial deviation. Omitting
it selects the file. Use `bigint` even for small seeds to preserve high bits.
Caller-owned copies survive a later call or linear memory growth. See the [ABI
size table](../rfcs/RFC-0007-runtime-interfaces.md#abi) for exact lengths.

## Commands

```text
jepa-pusht [--work DIR] data
jepa-pusht [--work DIR] label [--shards N]
jepa-pusht [--work DIR] train CONFIG.toml [--shards N]
jepa-pusht [--work DIR] export NAME [--cem S K I]
jepa-pusht [--work DIR] eval SYSTEM [--tasks official|dev|test] [--n N]
  [--cem S K I [STD]] [--execute-blocks B] [--seed SEED] [--workers W] [--label NAME]
jepa-pusht [--work DIR] demo NAME [--n N]
jepa-pusht [--work DIR] fixture
jepa-pusht [--work DIR] gate
jepa-pusht [--work DIR] report [--check]
jepa-plan --model M.jepa --obs OBS.rgb --goal GOAL.rgb [--seed N] [--out PLAN.i16]
```

**ARGUMENTS.** Resolve the checkout by walking up from the working directory
to the nearest root with `Makefile`, `python/pyproject.toml` and `rust/Cargo.toml`.
Use `root/work` by default. Resolve explicit paths against the working directory.
Outside a checkout the installed package supports imports, help and direct
planner calls with an explicitly located library. Pipeline stages require
a checkout and must never write into the installation directory.

`NAME` matches `[a-z][a-z0-9_]{0,47}` in full, excluding `teacher` and
`gate`. System also accepts `teacher` and `no-op`. Reject repeated switches,
unknown keys, booleans as integers and inapplicable overrides. Shards select
a contiguous prefix, default all planned for label and all verified consecutive
shards for train. The release Make targets pass 36 explicitly to both.
`S K I [STD]` follow [the planner bounds](03-data-model.md#graph-and-plan),
default `300 30 30 8192` on export. Eval defaults to the model header,
`official`, count 50/200/500 by set, `B=5` in 1..5, `SEED=42` in 0..2²⁴−1
and `W=4` in 1..32. The sampling seed stays 42. Solver, block and worker
overrides apply only to students. No-op takes no solver seed. `N` is positive
and at most the canonical count for eval, 50 for demo, or the planned shard
count for label/train. Noncanonical evaluation settings require a label.
Labels route to diagnostic outputs only. Demo defaults to 50.

`jepa-plan` consumes exactly 12,288 bytes per image. Decimal `N` in this command
is a u64, defaulting to the file seed. Optional output contains 100 little-endian
bytes. On success stdout is one JSON object
`{plan_sha256:Hash,cost:u64,plan_ms:f64,model_bytes:u32,actions:i16[50]}`.
Use [the CLI protocol](05-observability.md#streams) for remaining commands.
Never emit a success object after a failed write.

In v1.1, `make demo` selects `z96_motion`. `make demo MODEL=z96_int8`
selects the earlier graph. The name argument to the CLI remains mandatory.
Training, export and historical evaluation retain their original defaults.
Use the [checkout targets](../REPRODUCE.md#motion-student) `make adapt`,
`make screen-motion` and `make replay-motion` for the new protocol.
They take no arguments and exit nonzero on any comparison failure.
Both graphs use the same v2 readers and planning calls.

## Minimal replay

From an installed development checkout after `make native`, run in `python/`.

```python
import numpy as np
from jepa_pusht.format import load
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel

file = load("../fixtures/random.jepa")
obs = np.zeros((64, 64, 3), dtype=np.uint8)
goal = np.full_like(obs, 255)
a = IntegerModel(file).plan(obs, goal, 0)
b, env = NativeModel(file).plan(obs, goal, 0)
assert a.actions.tobytes() == b.actions.tobytes()
assert a.hash == b.hash == "6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717"
assert env.shape == (25, 2) and a.cost == b.cost == 117440352
```
