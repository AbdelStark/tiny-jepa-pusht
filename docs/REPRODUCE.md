# Reproduction and release checks

The [specification](../SPEC.md) distinguishes offline software verification
from an independently measured controller. A source build with no registry
can pass routine review. Its demo and test graphs carry no scientific claim.

## Provisioning

Use a full source clone with history. Source and freeze records refer to
commits. A shallow clone or a flattened history can invalidate evidence.
Use a POSIX host with a C11 compiler and the [pinned tools and builds](spec/09-release-and-versioning.md#dependency-contract).
The reference interpreter is Python 3.12.16 with uv 0.14.0. Use the root
toolchain file, Node 22 and npm 10. Run commands from the root unless shown
otherwise. These setup commands need network access on an empty machine.

```sh
make help
make setup native
cd rust && cargo fetch --locked && cd ..
npm ci
npx playwright install chromium
```

On Linux, use `npx playwright install --with-deps chromium` on a provisioned
runner with access to system packages. Install the matching browser before
the offline phase. Default tests neither download weights nor require a GPU.
To test another supported interpreter, select `UV_PYTHON=3.11` or
`UV_PYTHON=3.13` and an empty `UV_PROJECT_ENVIRONMENT` before setup.

## Offline review

```sh
export UV_OFFLINE=1 CARGO_NET_OFFLINE=true HF_HUB_OFFLINE=1
make check
make wasm
make parity e2e
make docs
git diff --exit-code
```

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
on six tasks. It also exercises interruption, keyboard input, asset errors,
a crashed worker and a timeout. For manual replay run `make serve` and
open [the page](http://localhost:8080/). Use reload after a failed startup.
Check MIME types, byte counts and the bundle receipt before retrying.

## Measurement order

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

To repeat, use the same clean source revision for both runs. Copy only
the verified `expert/`, `tasks/` and `labels/` trees to a fresh work
directory. Set the global `--work` option for the second training command.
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
make demo MODEL=z96_int8
make wasm
make parity e2e evidence
git diff --check
```

The gate checks identity, size, protocol, coverage, statistics and usefulness.
A passing student solves at least 29/500 **and** more tasks than no-op.
If usefulness alone fails, retain the negative result with `make report`.
A failed candidate stays ineligible for promotion. Never change the budget,
threshold or recipe after access to test outcomes. The report writes the
table, figure, decision and `models/z96_int8.md`. Review them together.

To review golden changes, first run `make parity` on the old corpus.
Generate in `python/` with `uv run --frozen jepa-pusht fixture` only after
the source changes are understood. Compare old and new graph, frame and
action hashes, preserve legacy vectors, regenerate again and require
identical bytes. Obtain review of any changed expectation.

The site loads `model.jepa`, `jepa_pusht.wasm` and `tasks.json` beside its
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
remain release conditions until reviewed.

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
5. Provision a trusted, isolated release runner matching the timing host.
   Restrict creation, deletion and updates of `v1.*` tags. Require independent
   approval for the verification, publication and deployment environments.
   Check the [verification workflow](../.github/workflows/release.yml) has
   read-only source access and grants publication only to its final job.
6. Run `make release-check` on the reviewed release commit. With a protected
   tag pointing to that commit on main history, rehearse verification with
   `publish` disabled. Compare the manifest against the review and keep the
   digest of `SHA256SUMS` separately. For manual publication verify the new
   job's digest before approving its write step. Never move or reuse a tag.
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
