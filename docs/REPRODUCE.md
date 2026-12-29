# Reproduction and release checks

The [specification](../SPEC.md) distinguishes offline software verification
from an independently measured controller. A source build with no registry
can pass routine review. Its demo and test graphs carry no scientific claim.

## Provisioning

Read the [dependency advisory and isolation guidance](../SECURITY.md#research-dependencies)
before installing the measured environment. The local browser demonstration
only needs Python 3 to serve the files in `web/`.

Use a full source clone with history. Source and freeze records refer to
commits. A shallow clone or a flattened history can invalidate evidence.
Use a POSIX host with a C11 compiler, jq 1.6 or later and the [pinned tools and builds](spec/09-release-and-versioning.md#dependency-contract).
The reference interpreter is Python 3.12.16 with uv 0.14.0. Use the root
toolchain file, Node 22.24.0 from `.nvmrc` and npm 10. Run commands from the root unless shown
otherwise. These setup commands need network access on an empty machine.

```sh
make help
make setup native
cd rust && cargo fetch --locked && cd ..
npx playwright install chromium
```

Setup installs the browser driver from the root lock and the JavaScript
checker from the separate `tools/` lock. The latter stays outside the three
measurement locks. For Python and native work alone, `make setup-core native`
omits both JavaScript installations.

On Linux, use `npx playwright install --with-deps chromium` on a provisioned
runner with access to system packages. Install the matching browser before
the offline phase. Default tests neither download weights nor require a GPU.
To test another supported interpreter, select `UV_PYTHON=3.11` or
`UV_PYTHON=3.13` and an empty `UV_PROJECT_ENVIRONMENT` before setup.

## Offline review

```sh
export UV_OFFLINE=1 CARGO_NET_OFFLINE=true HF_HUB_OFFLINE=1
make review
git diff --exit-code
```

Use `make check` for routine edits. The complete `make review` runs those
checks, rebuilds the module, rejects a web diff, repeats parity, drives both
pages and verifies the archives. The hosted jobs split the same targets by
language and add the interpreter matrix and repository metadata checks.

Review first checks the committed module. A rebuild uses the pinned
toolchain, release profile, SIMD and stripped symbols. A changed local compiler output must
pass the same vectors. Review the byte diff and its runtime source commit
before updating the receipt. The [smoke example](spec/02-public-api.md#minimal-replay)
uses a 24,248-byte fixture. A native replay from the root is

```sh
rust/target/release/jepa-plan --model fixtures/random.jepa --obs fixtures/black.rgb --goal fixtures/white.rgb --seed 0
(cd python && uv run --frozen jepa-pusht --help)
```

Expect cost `117440352` and hash
`6a266c3fa366316777b353c8d5dc45de2d500535c065c5f1aa72a6f2b093d717`.
Parity also compares goal, trajectory, environment coordinates and raw
action bytes. Reproduce a disagreement with the named graph, frame hashes,
solver and full unsigned seed before inspecting the first divergent value.

`make docs` copies source documents and builds an escaped local index at
`build/docs/index.html`. It checks paths, fragments, headings, RFC numbering,
supporting metadata, CLI help and current examples. Only the pinned
[historical probes](spec/11-baseline.md#starting-point) and the original
issue snapshot are exempt from the current command check.

`make check` runs unit, training, ABI and cross-host tests, including
[synthetic gate tests](../python/tests/test_gate.py) in private temporary
directories. `make evidence` checks every available real record, even on a
partial candidate. Missing evidence cannot satisfy `make gate`. `make e2e`
drives the served page over loopback and compares all plans and outcomes
on six tasks, tests the results page and checks the full paired replay
against both native and browser simulations. It also exercises interruption, keyboard input, asset errors,
a crashed worker and a timeout. For manual replay run `make serve` and
open [the page](http://localhost:8080/). Use reload after a failed startup.
Check MIME types, byte counts and the bundle receipt before retrying.

## Motion student

The [v1.1 model card](../models/z96_motion.md) reports results under
[the paired protocol](rfcs/RFC-0013-motion-student.md#cohorts-and-estimands).
Start with `make evidence` and `make gate`. They check the deployed graph
and recompute the decision, ordered comparisons, movement subsets and
demonstration bootstrap from [the study](../results/motion/benchmark.json).
This offline check uses the published outcomes. To rerun the simulator,
provision a fresh full checkout with the native library and the default
`work/` directory. Allow network access for `make data` only.

```sh
make data
(cd python && uv run --frozen python checks/research_inputs.py --work ../work)
make replay-motion
```

The replay compares seed-specific hits and observation counts in order.
It verifies the generated-goal construction and visual forecasts, including
the command interventions. Expect 657, 649 and 656 successes out of 950 for
v1.1 and 396, 410 and 401 for v1.0. The stress cohort uses one seed, with
50/190 and 27/190 respectively. Two supplemental mixed-predictor rows use
an unreleased research graph. The public verifier checks their recorded
outcomes and descriptors. The simulator replay excludes those rows.

To repeat exclusion screening and rebuild the graph, continue in the same
checkout. Use the [CPU environment](#recorded-cpu-run). Budget several
hours for all shards and repeated planning. Keep the archived graph and
registry in place. Do not start a second training run in an occupied run
directory. Skip `make labels` when reusing all 36 verified shards with
their [original label receipt](#independent-training-replay).

```sh
make labels SHARDS=36
(cd python && uv run --frozen python checks/research_inputs.py --work ../work --shards)
make screen-motion
make train MODEL=z96_int8 SHARDS=36
(cd python && uv run --frozen python checks/replay_training.py --work ../work)
make adapt
cmp build/motion/z96_motion.jepa models/z96_motion.jepa
make demo
make report
make gate
make parity e2e
git diff --exit-code
```

`make adapt` verifies the source checkpoints, fits 94 visual and two motion
coordinates and retrains the transition and proposal under [the fixed schedule](rfcs/RFC-0013-motion-student.md#representation-and-export).
It writes `build/motion/z96_motion.jepa` and `build/motion/z96_motion.scales.json`.
Compare the latter with `scales` in [the motion record](../models/z96_motion.json).
A different checkpoint, calibration or model hash requires investigation.
Floating training and rendering can depend on the host. Keep private data,
untrusted serialized checkpoints and intermediate paths out of publications.

## Measurement order

The following procedure documents the original v1.0 study at its
[producing revisions](#frozen-run-of-2026-12-28). Use an empty evidence
tree at the corresponding stage. For v1.1 use [the motion commands](#motion-student).

Use clean source and an empty private work directory. Budget at least 8 GiB
of free scratch **after** installing dependencies and 16 GiB addressable RAM.
Allow hours on CPU. The pinned research inputs total about 160 MB. Only
`make data` fetches them. Verified labels alone hold 230,545 paired frames
and targets. Large files remain under the ignored `work/` tree. To share
that tree between clean checkouts use a trusted absolute directory with
the CLI's global `--work` before the stage name.

```sh
make data
make labels SHARDS=36
(cd python && uv run --frozen python checks/research_inputs.py --work ../work --shards)
make train MODEL=z96_int8 SHARDS=36
(cd python && uv run --frozen python checks/replay_training.py --work ../work)
make export MODEL=z96_int8
(cd python && uv run --frozen python checks/replay_training.py --work ../work --export)
(cd python && uv run --frozen jepa-pusht fixture)
make parity evidence
```

Label re-entry verifies the completed prefix and all receipts. For a busy
writer, verify ownership and liveness before recovering abandoned work.
For a mismatched pin, stale shard or interrupted train, preserve the
failed directory and start with fresh storage. Never edit a receipt to
fit local bytes. Training runs 16,000 float and 1,500 quantization-aware
updates. Replay loads the saved projection and final checkpoint and checks
the last recorded metrics on 1,505 evenly strided starts from 12,037 dev windows. Seeds do not guarantee identical
float results across different backends or hosts.

Review the new model, calibration, references, metrics and golden diff.
Commit `models/`, `results/` and `fixtures/` locally. Do not upload unapproved
assets. Run each next command from clean source and commit each newly
produced canonical record before continuing. Preserve the same built
native library throughout all student measurements.

```sh
make eval MODEL=z96_int8 TASKS=dev
# Review the 200 ordered outcomes and commit the dev result and receipts.
make freeze
# Commit models/gate.json. Record this revision before scoring any test tasks.
make eval MODEL=teacher TASKS=official
# Review and commit each result, selection and receipt before the next command.
make eval MODEL=no-op TASKS=official
make eval MODEL=z96_int8 TASKS=official
make eval MODEL=no-op TASKS=test
make eval MODEL=z96_int8 TASKS=test
```

The `pusht-rendered-v1` protocol generates pixels from reconstructed states.
It can differ from compressed upstream videos. For split construction,
permute sorted demonstration IDs with PCG64 seed 20260313. Assign 19 to
test, nine to dev and 157 to train. `make data` records the disjoint split
with logical SHA-256
`d8ba86923ee32b8b89592b7170b4014084c0088594f2aa5e970d73a3d9abfeba`.
The official sample excludes the last eligible global pair for compatibility.
Dev and test draw from their own full lists and sort selected indices.
Check the [ordered task digests](spec/11-baseline.md#input-fingerprints).

The defaults are 50 official tasks, 200 dev tasks or 500 test tasks, seed
42, header solver, five action blocks and four student workers. For a short
diagnostic use a new label such as `uv run --frozen jepa-pusht eval no-op --tasks dev --n 3 --label trial`
in `python/`. Diagnostics stay in `work/diagnostics/`. Do not use test
diagnostics for model selection. An existing canonical result is immutable.
Use a separate local branch or worktree to reproduce a new experiment.
Read [protocol and overlap](spec/11-baseline.md#input-fingerprints) before
interpreting the intervals.

## Logs and recovery

Commands exit 0 on success, 2 on invalid usage, 1 on operation failure or
130 on handled interruption. Only a successful pipeline operation writes
a completion record to stdout. Capture the CLI directly to separate machine
output from the build commands. A real one-shard cache hit emitted these
two lines on stderr and stdout respectively. Other events are omitted.

```jsonl
{"schema":1,"kind":"event","run_id":"ccb6b4a0fce5825d55ea581bada7f01d3d64de5da237fed00a5d6fb6e77aa7ad","stage":"label","seq":1,"at":"2026-12-28T09:52:24Z","elapsed_ms":1573.635165579617,"event":"progress","unit":"shard","index":1,"count":1,"code":null,"message":"reused 6691 rows"}
{"schema":1,"kind":"complete","stage":"label","run_id":"ccb6b4a0fce5825d55ea581bada7f01d3d64de5da237fed00a5d6fb6e77aa7ad","outputs":[{"path":"work/labels/shard-000.json","size":1609,"sha256":"291c3ebfcf3bc5b7843827331f4a3c9de57b4cd9776f89979ec01f0cb42f47cf"}],"elapsed_ms":1574.3071660399437}
```

Join by `run_id` and increasing `seq`. Monotonic durations are in milliseconds
except `sec` and `wall_seconds`. The run ID hashes compact sorted-key JSON
without a final LF over stage, revision, dirty flag, package and Python
versions, dependency versions, host, lock references, settings reference
and sorted input references. File digests include every byte. Verify the
source commit and lock digests, then settings and parent sizes and hashes,
then the run ID, completion marker and recorded outputs. See the
[lineage contract](spec/03-data-model.md#lineage).

A lock such as `work/.labels.lock` contains the writer PID. Check it on the
originating host with `ps -p PID`, including the command and start time.
If the writer is alive, wait. After confirming abandonment, preserve the
directory, move the stale lock aside and validate the contiguous receipt
prefix before resuming on the same revision. A missing receipt gives no
completion guarantee. Never import legacy filename-only shards. If the
prefix is damaged, use a fresh `--work` path. Only `data` may replace a
missing or corrupt cached input, after verifying the new bytes. Labeling
uses one render process by default and a single ordered teacher consumer.

For a diagnostic warm start, `init_from` names a verified unfused
`runs/<parent>/float.pt` under private storage. Match the configuration,
labels, scaler and projection and use a new run name. Load restricted CPU
tensors only. Unsupported checkpoints need a fresh run. The two-phase
release recipe always initializes from seed zero.

## Recorded CPU run

The first verified run used Python 3.12.16 on 64-bit arm64 with 16 logical
CPUs and 48 GiB of RAM. Both stages used 12 intra-op threads. Run the
[measurement sequence](#measurement-order) with these source revisions
and a common private work directory. The numbers below are observations
on this host, including concurrent development work. They are unsuitable
for judging inference latency.

| Stage | Source and receipt | Elapsed seconds | Peak resident bytes |
| --- | --- | ---: | ---: |
| Label first shard | [d0369cc](https://github.com/AbdelStark/tiny-jepa-pusht/commit/d0369cceca6b43a786724461128082e13df73ea6), [shard zero](../results/runs/5ca7b093a51ff1411cb054f1764382b18371520c963193e5c7890c7cd9adc139/shard-000.json) | 195.28 | 1,149,222,912 |
| Resume through shard 36 | [Label manifest](../results/runs/5ca7b093a51ff1411cb054f1764382b18371520c963193e5c7890c7cd9adc139/manifest.json) | 5,205.46 | 1,262,190,592 |
| Verify the complete prefix again | [Label settings](../results/runs/5ca7b093a51ff1411cb054f1764382b18371520c963193e5c7890c7cd9adc139/settings.json) | 3.32 | 574,406,656 |
| Train and quantize | [c6ed428](https://github.com/AbdelStark/tiny-jepa-pusht/commit/c6ed4289c4e9426f4e4a3e9bd6ac3c5f1a572f00), [training manifest](../results/runs/8b81df9f3e9bc03dab036d9e4b77bb959afd313a9d20d6b2246711ff27ace3ca/manifest.json) | 658.55 | 4,693,131,264 |
| Repeat from seed zero | Same clean training revision and 36 verified shards in another work directory | 679.41 | 4,548,837,376 |

Times and peak RSS come from `/usr/bin/time -l` around each frozen CLI
invocation. Run `make labels SHARDS=1` twice before `make labels SHARDS=36`
to reproduce the restart. The 36 uncompressed archives used 2,925,190,744
bytes. One renderer and one teacher consumer produced 216,028 training
frames and 14,517 development frames, yielding 172,428 and 12,037 windows.
The split excluded all test demonstrations. Flipping one byte in a copy
of shard zero failed integrity verification. The restored archive passed.

The [resolved recipe](../results/runs/8b81df9f3e9bc03dab036d9e4b77bb959afd313a9d20d6b2246711ff27ace3ca/settings.json)
has seed 0. Its [35 intervals](../results/runs/8b81df9f3e9bc03dab036d9e4b77bb959afd313a9d20d6b2246711ff27ace3ca/metrics.jsonl)
end at float update 16,000 and quantization-aware update 1,500. The saved
96-axis projection explained 0.9920303646203928 of the training variance.
Replaying the final checkpoint on the 1,505 development starts with that
projection produced the following normalized losses.

| Encoder | Dynamics 1 | Dynamics 3 | Dynamics 5 | Copy 5 | Proposal |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.173674 | 0.219426 | 0.359882 | 0.516289 | 1.343871 | 0.704290 |

For all six metrics and the window count, the unrounded replay difference
was zero. Substituting the float checkpoint for the quantized one failed
integrity validation. `make evidence` checks these receipts and the
per-shard identities offline. To repeat checkpoint replay, supply the
private arrays, projection and model files from a matching run. A loss
on development windows does not measure success at controlling the block.

### Independent training replay

A second process on the same host started from the same seed and verified
inputs in a fresh work directory. It recomputed the projection and all
17,500 updates. The projection archive and both serialized checkpoints
matched the first run byte for byte. All 40 float and 20 fused state tensors
matched exactly, as did the 35 metric rows after removing only `sec`.
Exporting the second final checkpoint produced the same 182,384 bytes and
identical scale records. This is a repeatability check on one host. It
provides no additional test observations.

To repeat, use the same clean source revision for both runs. In a fresh
work directory, copy the verified `expert/`, `tasks/` and `labels/` trees.
Include the matching `stages/label/<run_id>/manifest.json` and adjacent
`settings.json`. Training checks the producer commit and the ordered shard
receipts against this manifest. Missing it gives `E_INTEGRITY` on
`label_parent` before training starts.

For the released shards, the [label manifest](../results/runs/5ca7b093a51ff1411cb054f1764382b18371520c963193e5c7890c7cd9adc139/manifest.json)
and [settings](../results/runs/5ca7b093a51ff1411cb054f1764382b18371520c963193e5c7890c7cd9adc139/settings.json)
are public. For a new label run, use its own receipt. For a later export,
also copy the same settings to `settings/<digest>.json` in the new work
directory, using the manifest's `settings.sha256`. Leave `runs/` empty.

Set the global `--work` option for the second training command.
Run `checks/replay_training.py` with each work directory and compare
`projection.npz`, `float.pt` and `final.pt` under `runs/z96_int8/` with
`cmp`. Compare parsed metric rows in order. A changed input, source or
dependency lock requires a new run identity.

### Export replay

After export, `checks/replay_training.py --export` also validates the
registry against the private training receipt. It rebuilds the graph from
the saved final checkpoint and 2,048 calibration starts in the first two
shards. It requires the same whole-file digest and complete scale record.
It reads development data only for the following comparison.

For each of 1,505 development starts, encode both endpoint images with
the integer reference and native library. Require exact agreement on
each vector and all six trajectory states. Round standardized expert
actions to the nearest 1/8192, ties to even, saturate to ±32,767 units
and give both graphs the same actions. Compare the integers in latent
or action units against the fused, fake-quantized student. Clip the float
proposal to ±4. Report `sqrt(sum(squared_error) / sum(squared_reference))`
over each population. Zero reference energy requires exact agreement.
These are descriptive errors. The [seeded tolerances](spec/07-testing-strategy.md#invariants-under-test)
apply to controlled fixtures.

On the repeated CPU export, all 3,010 endpoint encodings and 1,505
five-block trajectories matched between integer implementations. Relative
RMS errors against the saved fused student were 0.000395 for the encoder,
0.000617 for all predicted steps together, 0.000776 at step five and
0.000460 for the proposal. These errors measure conversion fidelity and
do not assess closed-loop task performance.

## Reading measurements

Training logs every 500 steps and validates every 2,000 and at phase ends.
The interval denominator is `count`. Development MSEs for the encoder,
steps 1, 3, 5 and the copy baseline divide by common centred target
variance over the selected six-frame windows. Proposal MSE uses standardized
actions. Unscheduled validation or a missing proposal is null. Inspect
`scales.layers` in the model registry. Divide `clipped` by `values` for
each layer, including `pred.act` and `pred.add`. Investigate unexpected
clipping against stored peaks and units using training windows. Retain the
original model and results.

A student duration covers an individual planning call. A teacher duration
covers a solver batch and has a matching batch size. The zero-action policy
emits environment zeros and has no solve time. Each set stores `tasks.json`
and `demos.json` alongside `results/<set>/<system>.json`. From the root,
check the test numerator against the ordered rows after evaluation.

```python
from pathlib import Path
import json

root = Path("results/test")
row = json.loads((root / "z96_int8.json").read_text())
pairs = json.loads((root / "tasks.json").read_text())["pairs"]
assert set(row["outcomes"]) <= {"0", "1"}
assert len(pairs) == row["n"] == len(row["outcomes"]) == 500
assert row["successes"] == row["outcomes"].count("1")
```

Wilson endpoints are fractions on disk and percentages in the generated
table. Paired discordances count tasks solved by just one system. The
500 tasks cluster within 19 demos. Intervals and the exact paired test
describe the recorded tasks and cannot establish independence.

## Decision and browser bundle

```sh
make gate
make report
(cd python && uv run --frozen jepa-pusht report --check)
make demo
make wasm
make parity e2e evidence
git diff --check
```

The gate checks both the historical decision and the v1.1 study.
A passing v1.0 student solves at least 29/500 **and** more tasks than no-op.
If usefulness alone fails, retain the negative result with `make report`.
A failed candidate stays ineligible for promotion. Never change the budget,
threshold or recipe after access to test outcomes. The report writes the
historical table, figure, decision and `models/z96_int8.md`. It also checks
the paired table in the README and `models/z96_motion.md` against the
ordered study. Review them together.

To review golden changes, first run `make parity` on the old corpus.
Generate in `python/` with `uv run --frozen jepa-pusht fixture` only after
the source changes are understood. Compare old and new graph, frame and
action hashes, preserve legacy vectors, regenerate again and require
identical bytes. Obtain review of any changed expectation.

The comparison page checks `comparison.json` and `replays.json` against the
size and digest values in [the asset list](../web/assets.js). The planner
loads `model.jepa`, `jepa_pusht.wasm` and `tasks.json` beside its
receipt. A fixture is synthetic. A candidate is unverified for release.
A released model has a complete reviewed chain. After regeneration check
the page before copying any directory. [The bundle receipt](../web/bundle.json) identifies the actual model,
runtime and task hashes. A full task file hashes to
`7ce070af74c2664f6e0af5208a756c188ca630c4de97cd4652fe711376361886`.
Only a successful scientific gate, full selection and recorded rights permit
a released status. The previous directory remains in `build/previous-web`
after a successful replacement. Keep the entire prior verified archive for
deployment rollback. Planning is exact for equal input bytes. Local contact
physics and interactive success are diagnostics.

## Timing

Run `make native parity bench` on an idle plugged-in reference host with
no compiler, training process, other timing job or thermal restriction.
Do not override the shared library or compiler flags. The two processes
run sequentially. The control is the preserved graph with full digest
`4984bbdf4b42c5907dd1e89ccfc99d3ebdbf761e24b6cab594e180da06aedf31`.
A registered candidate adds two more processes. Each warms three calls
and retains 20 complete samples using seed zero, black and white images
and the stored budget. Verify outputs after the clock stops.

Inspect `build/bench/<UTC>/summary.json` and the per-attempt records in
`1/` and, on a budget miss, `2/`. The [budgets](spec/08-performance-budget.md#qualification)
require a qualified control on the same host. Keep both attempts. Profile
encoding, per-step dot products, top-k ordering and buffer copies separately
before proposing changes. Recheck all raw vectors after any optimization.

For a reviewed run, copy the complete timestamped directory as
`docs/timings/`. The maintainer records a schema-1 `timing_review` in
`docs/timing-review.json` with `reviewed_by` and a `summary` file reference
including path, byte count and hash. Release validation recomputes the
distributions, host and binary identities. A diagnostic control without a
paired candidate and review does not satisfy this step.

### Motion release verification

A clean [rebuild at 77cb4bc](https://github.com/AbdelStark/tiny-jepa-pusht/tree/77cb4bcfbbd424bbe4c0a7247cb34a725741a0a3)
started with the verified 36 archived label shards and their receipts.
It repeated the base 17,500 updates, validated the projections and
checkpoints and ran the 18,400 adaptation updates. The exported graph
and calibration file matched byte for byte. This check reused the labels.
The screening pass matched all 950 starts after 20 substitutions. The
private-input replay matched all 22 non-mixed policy and seed combinations
on those episodes and ten on the generated pushes. The construction replay
reached all 190 goals. Both graphs matched the recorded forecasts at all
six boundaries on both cohorts.

The [timing distributions](timings/summary.json) come from [clean source b2d7227](https://github.com/AbdelStark/tiny-jepa-pusht/tree/b2d7227ef0ed42b2e7e0622c9fa3a22142dc0ec9)
and runtime [8531f6e](https://github.com/AbdelStark/tiny-jepa-pusht/tree/8531f6e6c3f2eaa7c7871fb2e1079e72bc2bde03).
Each row includes 20 plans after three warmups. The [review](timing-review.json)
covers a 16-core M4 Max, 48 GiB on AC power, Darwin 25.6.0, Python 3.12.16
and Node 22.24.0. The browser module ran in a local script engine.
These measurements exclude UI rendering, downloads and simulation.

| Workload | Median ms | p95 ms | Plans/s | Peak bytes | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| [Control native](timings/1/control-native.json) | 133.73 | 137.10 | 7.46 | 42,319,872 | Process RSS |
| [Control module](timings/1/control-wasm.json) | 397.11 | 404.41 | 2.52 | 2,359,296 | Linear memory |
| [Motion native](timings/1/model-native.json) | 132.56 | 136.97 | 7.53 | 43,401,216 | Process RSS |
| [Motion module](timings/1/model-wasm.json) | 406.09 | 414.62 | 2.47 | 2,359,296 | Linear memory |

For black and white frames and seed 0, the motion graph gave action digest
`c0a6efff02d92c5b464095000442e148c57d87238252d1963d3e1f664ccfa14e`
on both hosts. Check the [model digest](../models/z96_motion.json) and
the host-specific runtime hashes before comparing new measurements.

## Installation and packaging

`make package` stages local verification archives under `build/package/`.
It builds the pure Python wheel and source distribution, packaged crate,
native archive named for the compiler host triple, static site and
documentation archive. Check the accompanying inventory and `SHA256SUMS`.
Keep the native library, `jepa-plan`, `jepa_pusht.h`, notices and test
vector together. Each archive contains the applicable licence texts.
The installer uses a disposable environment outside the checkout, the
locked dependencies, an absolute `JEPA_NATIVE_LIB` path and the public replay.

For manual installation resolve the exact host with `rustc -Vv`. Verify all
digests before extraction. Set `WHEEL` to the absolute wheel path and `LIB`
to the corresponding absolute library path in the unpacked native archive.
Use a provisioned environment with the locked runtime dependencies.

```sh
uv pip install --offline --no-deps "$WHEEL"
export JEPA_NATIVE_LIB="$LIB"
jepa-pusht --help
```

On macOS the [target configuration](../rust/.cargo/config.toml) sets the
library install name to `@rpath/libjepa_pusht.dylib`. Link C clients with
a search path for the unpacked library. Use `make native` to apply the
configuration. On macOS it omits CLI debug paths at link time so they
cannot affect the executable UUID and signature. The shared library
uses the measured release flags. To check reproducibility on one host,
run `make package` from two separate clean checkouts of the same commit
and compare `build/package/SHA256SUMS` with `cmp`. Verify the digest
of the distributed archive separately.

Run the [minimal replay](spec/02-public-api.md#minimal-replay) with the
unpacked smoke graph path. The Python archive provides no shared library.
An install supports planner imports and help. Run the research CLI in a
checkout with the recorded history and locks.

## Release verification

Run `make release-check` on a clean reviewed revision. It repeats software
checks, rebuilds the module, exercises the served page and installation,
then requires the complete scientific decision, current generated report,
approved paired timing samples, reviewed assets, matching versions and
a released bundle. A local package or synthetic record alone cannot pass.
The [delivery decision](rfcs/RFC-0012-delivery.md#distribution) defines the
release manifest. The checksum list covers it and every listed archive.

The maintainer must review [all asset decisions](distribution.json),
including the derived model and task states. Record the approval against
the exact version or digest. Do not ship the input weights, raw data or
private checkpoints. Q1 and Q2 in [the delivery RFC](rfcs/RFC-0012-delivery.md#open-questions)
record the two original approvals. For v1.1.0, verify the current
[timing receipt](timing-review.json) and distribution review again. Recheck
both on any change to the covered assets or host.

### Release checklist

1. Confirm the full [measurement sequence](#measurement-order), gate, table,
   figure and card in a clean clone with no private data. Preserve producer
   history and record the freeze commit. Never select a new candidate from
   a test result. Complete review of changed evidence and vectors.
2. In a clean build directory update the version in `python/pyproject.toml`,
   `python/jepa_pusht/__init__.py`, `rust/Cargo.toml`, `CITATION.cff` and both
   package locks. Add the matching version heading and release notes to
   `CHANGELOG.md`. Review a lock diff restricted to the two local package
   entries. Commit this revision before rebuilding the runtime receipt.
3. Rebuild with `make setup native wasm`. Check the original and new
   vectors, update the inventory for the exact distributed bytes including
   the crate lock, and record Q2. Regenerate the bundle from the same
   measured graph. Withhold distribution if any required review is missing.
   Commit the checked module and bundle together.
4. Collect [paired timings](#timing) on the final build and submit the
   complete records for Q1. In a local version-only rehearsal the native
   library hash changed while all tested plan fields and the module bytes
   stayed equal. Do not copy timing approval across a version change.
5. Restrict tag creation to the maintainer and forbid changes and deletion.
   Keep the timing host off the public job queue. Protect the verification,
   publication and deployment environments separately. Limit each to the
   release tag, plus main for withdrawal in the deployment environment.
   Require maintainer authorization for verification, publication and deployment.
   Record who authorized the release. Distinguish an owner-operated release
   from review by a second person.
6. Follow the [archive handoff](#archive-handoff) to transfer and rehearse
   the exact files. Compare the two verification results and select `publish`
   only after review. The [workflow](../.github/workflows/release.yml) grants
   write access only to the final job. Never move or reuse a tag.
7. Download to an empty directory. Verify the separately recorded digest,
   check each listed file, replay the installed smoke vector and check the
   model, module and task hashes. Retain the whole site and its checksum
   reference. Record the release URL and rollback location before closure.
8. The [site workflow](../.github/workflows/pages.yml) runs separately.
   Select `deploy` with the reviewed tag and its checksum digest. To roll
   back, select `restore` on the previous verified tag with its own digest.
   Confirm the full directory and six-task replay. Without a verified prior
   release select `withdraw` on main and confirm a noninteractive page.
   Preserve the affected tag and evidence and follow [private reporting](../SECURITY.md#private-reporting).

### Archive handoff

The reference host and the read-only verification job have different roles.
The former runs the built native library and compares it with its own
timing records. The latter rebuilds and tests the source independently,
then checks the archived library against those records without executing
foreign code. A check on another platform cannot qualify a timing host.

1. In two clean checkouts of the same reviewed main commit on the authorized
   machine, run `make release-check`. Run `shasum -a 256 -c SHA256SUMS` in
   each `build/release` and compare the entire directories. On any failure
   discard the staging attempt. Verify the nine files against `release.json`
   and record the digest of `SHA256SUMS` outside the directory.
2. Transfer only those nine **already approved public files** through a
   temporary orphan branch `release-inventory/v1.1.0`. Start from an empty
   directory, copy the nine files, create a root commit without workflows,
   and push the new branch. No source merge, private input or signing secret
   crosses this boundary. Treat this branch as untrusted transport.
3. On the exact source commit create a protected annotated tag with subject
   `SHA256SUMS <64 lowercase hex digits>`. Use the independently recorded
   digest. Push only this tag. Re-run `make release-check` from that tag on
   the reference host and compare the output to the sealed inventory.
   The tag push also triggers a nonpublishing verification run. Its source
   job rejects a lightweight tag, incorrect version, unprotected ref,
   malformed digest or commit outside main history.
4. The read-only job runs the test suite, rebuilds the module and checks
   parity, installation and the served page before downloading the transfer.
   It verifies the tag digest, exact filenames, source references, archive
   members, notices, controller, module, approved timing series and native
   library hash. The native CLI is bound by the reviewed archive digest.
   Rehearse locally by copying the files to an empty `build/transfer` and
   running `uv run --offline --frozen python -m checks.release audit` in
   `python/` with `CHECKSUMS_SHA256` set to the independent digest.
5. For publication dispatch the workflow on that tag with `publish` enabled.
   It repeats verification and passes only the verified files to the write
   job. After download and comparison remove the temporary branch if its
   tip is still the reviewed transfer commit. The protected tag, archived
   package set and checksums remain available. A later audit uses a fresh
   download. Changes require a new version.

### Rechecking a sealed tag

Always check out the full `refs/tags/<version>` name explicitly. An implicit
checkout can overwrite the runner's local annotated tag with the triggering
commit. Its signature and checksum subject then disappear from that copy.

For a tag whose original workflow cannot complete, keep the tag intact.
The maintainer can dispatch the reviewed workflow from main with
`existing_tag=v1.1.0` and `publish=false`. Authorize main in the two
release environments only for this recovery. The source job checks the
remote signature and active creation, deletion and update rules scoped
to exactly that tag. It verifies main ancestry, extracts the original
tag digest and passes the exact source commit to the read-only rebuild.
This job still needs the transfer inventory and the same approvals.
For publication repeat the dispatch with `publish=true`. The final job
compares the remote tag object with the verified one immediately before
publishing. Remove temporary environment authorizations after the run.
Deploy the site from the original tag.

## Frozen run of 2026-12-28

The [model card](../models/z96_int8.md) covers the frozen controller. Its [registry](../models/z96_int8.json) has SHA-256
`8b986ef472d0a8c7abed0d839ef2bc413356ee19b342279bbc883585fe936745`.
The [export settings](../results/runs/9ea045f53ac95a3b8727b79055b3335e257b60188240da3eca411fbe3f6e8775/settings.json)
used clean revision `1655bc9c3eaad1b2e64191d403fc0127a9271632` following
the [recorded training run](#recorded-cpu-run). All 12 layers reported
zero clipped values across 76,103,680 calibration scalars. The largest
absolute peak was 35.979916 at `pred.fc1`. Calibration covered a fixed
prefix of training windows. A new observation can still saturate.

Follow the [measurement order](#measurement-order) with the recorded
source for each command. Commit the graph, registry and 18-vector replay
set before dev. The 13 previous vectors stayed unchanged. Replaying dev
serially and with four workers in reversed submission order agreed on
all outcomes and 356 plan hashes. After dev, `make freeze` bound the
graph `bed90a3f5b499cc278138cc8852e937cd0043f68ed504d3ffbb28c7168cf8772`
to [one policy](../models/gate.json) at
`8458ec1ec5616ee199ac19a191de869d12f58be6`. The policy preceded all
five official and test runs below. No new test outcome informed selection
or a change to the solver. Each SHA-256 below covers the complete file
including its embedded manifest and timings. A replay will have new
timestamps and timings.

| Record | Solved | Clean source | Record SHA-256 |
| --- | ---: | --- | --- |
| [dev/z96_int8](../results/dev/z96_int8.json) | 61/200 | `ba942106290b7fcb499c48b28d509201fe5000d2` | `ea6ed65949a3b95a5433978e35bc12bb7b50f4028fc7f4e8a0bd5ef797d6c5fb` |
| [official/teacher](../results/official/teacher.json) | 46/50 | `32ca69e9291c60a58b726c70b294b0d6c2d036aa` | `870eb4109a7c897eb9068efda19e00a28219f97fb7c5af5ba9ced0821cd7d2bb` |
| [official/no-op](../results/official/no-op.json) | 0/50 | `d03656709143be3f4f25333cba537f23753ec8b4` | `dd4ecd925fb103ce88efdbd194cce75c99a10b7d64317d567685e898e8773e33` |
| [official/z96_int8](../results/official/z96_int8.json) | 27/50 | `d6a33e2f4789bc88b94c4ab9705cc28d30fc0fc8` | `e19c67e3d32b0c6fd5f5c058e8a25fed035bbc16e4c2f9e4b457bea488e0367e` |
| [test/no-op](../results/test/no-op.json) | 0/500 | `8a59fb55983e1a8f1ee2523d2ce2f7b0a95c36c1` | `f2150c3f315fc71fc6afc1a2e30946a1aefe1ea60a5c85dc4dad93e55c99d29c` |
| [test/z96_int8](../results/test/z96_int8.json) | 211/500 | `9b2126d09b3a2482764a4ce4f9d5f4926cc0940f` | `d00ffcc26bd2353066c2a5be8a12a6f83c3007ad58f0d436c8c887c7636b5b6f` |

The three official runs share [50 ordered tasks](../results/official/tasks.json).
Forty-four share a demonstration with training. The two test records use
the same [500 ordered tasks](../results/test/tasks.json) from 19 demonstrations
excluded from training. The original demonstration page already exposed 50 of
these states. This limits the meaning of a held-out result. See the
[measured table](../README.md#measurements) for uncertainty and the
[decision](results/decision.json) for the frozen thresholds.

### Local replay and timing record

The v1.0 [bundle](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/web/bundle.json) has SHA-256
`457ed546fa79ddef34a38acb2837aaff322910792f9f72a588d40d37003e7efc`.
The 115,716-byte module has SHA-256
`e879024a839092891d885ab0a73372ee11f07d0fa118196e63f8c565caa2d36b`.
It uses the frozen graph. Its status is `released`.
After `make serve`, run `await window.jepaDemo.benchmark(50)` in the
local page console when ready. The 50 task IDs, 82 plan hashes in order
and 19 local successes agreed with a separate native replay. For that
comparison, load the same rows into `NativeSim`, render the goal once
and the current state at each replan, and pass the frames to `NativeModel`
with seed `(42 << 40) ^ (id << 8) ^ replan`. Apply up to 25 actions per
plan, checking success after each step. Stop on success or after two
plans. These local rollouts use a different simulator from the scorecard.

### Release timing and identity

[Final timings](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/summary.json) come from `make bench` on clean
revision `7d9d6f39678d9eb311ec51a781b1dc287d162a58`. The 16-core
arm64 host with 48 GiB of RAM used AC power and reported no thermal
warning. Each of four independent processes used three warmups and
20 measured plans. All four passed on the first attempt. The table
rounds after the comparisons in the [budget](spec/08-performance-budget.md#qualification).

| Model and runtime | Median ms | p95 ms | Plans/s | Peak bytes | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| [Control native](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/1/control-native.json) | 126.17 | 129.39 | 7.92 | 40,157,184 | Process RSS |
| [Control module](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/1/control-wasm.json) | 367.46 | 373.84 | 2.72 | 2,359,296 | Linear memory |
| [Student native](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/1/model-native.json) | 127.82 | 128.86 | 7.81 | 40,894,464 | Process RSS |
| [Student module](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timings/1/model-wasm.json) | 374.48 | 377.28 | 2.67 | 2,359,296 | Linear memory |

The [review](https://github.com/AbdelStark/tiny-jepa-pusht/blob/v1.0.0/docs/timing-review.json) covers the release runtime from
`7da5bf80aab6e5a17765054ad801a0696d7b1762`. The native library SHA-256 is
`a0097db52d0e7f6fd41e1014fd806cda68e963933212c59cc1ff4ca77ba7f397`.
The [earlier measurements](timings-candidate/summary.json) used runtime
`df964746c5ec9d73fd3e6891c7e8ad18bb9b9056`, also used to score the
student. The package version changed the native digest. The module
bytes and all 18 golden plans stayed equal. The [release checklist](#release-checklist)
requires a fresh paired run on any change to the runtime or measurement host.
