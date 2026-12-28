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
(cd python && uv run --frozen jepa-pusht fixture)
make parity evidence
```

Label re-entry verifies the completed prefix and all receipts. For a busy
writer, verify ownership and liveness before recovering abandoned work.
For a mismatched pin, stale shard or interrupted train, preserve the
failed directory and start with fresh storage. Never edit a receipt to
fit local bytes. Training runs 16,000 float and 1,500 quantization-aware
updates. Replay loads the saved projection and final checkpoint and checks
all last dev metrics on 12,037 windows. Seeds do not guarantee identical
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

The defaults are 50 official tasks, 200 dev tasks or 500 test tasks, seed
42, header solver, five action blocks and four student workers. For a short
diagnostic use a new label such as `uv run --frozen jepa-pusht eval no-op --tasks dev --n 3 --label trial`
in `python/`. Diagnostics stay in `work/diagnostics/`. Do not use test
diagnostics for model selection. An existing canonical result is immutable.
Use a separate local branch or worktree to reproduce a new experiment.
Read [protocol and overlap](spec/11-baseline.md#input-fingerprints) before
interpreting the intervals.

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

[The bundle receipt](../web/bundle.json) identifies the actual model,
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

Use a protected, immutable version tag only after review. Rehearse the
read-only workflow before manual publication. Download the final archives
into an empty directory, verify the checksums and replay the installed
fixture before approving the separate static deployment. Publish only verified
archive contents. If rollback is necessary restore the complete previous
verified site. When no earlier release exists, withdraw the page and post a
redacted advisory. Keep the affected tag and evidence for investigation.
