# Working on Tiny JEPA for Push-T

The controller plans pushes between two rendered RGB images. The Python,
native and browser planners must agree on identical inputs. Simulation,
training and physical safety have separate limits.

## Sources of truth

Start with [SPEC.md](SPEC.md). Chapters define contracts and accepted RFCs
fix the algorithms. Update both before changing a contract. Use the
[verification matrix](docs/roadmap/VALIDATION.md) to find relevant tests.
Resolve a discrepancy in a published number against the ordered outcomes,
model digest and protocol in the [model card](models/z96_motion.md).

## Commands

Use a full clone. Evidence checks read producer commits. Review the
[isolation guidance](SECURITY.md#research-dependencies) and
[prerequisites](docs/REPRODUCE.md#provisioning) first. From the root,
provision the CPU tools and browser while connected.

```sh
make setup native
(cd rust && cargo fetch --locked)
npx playwright install chromium
```

Run the routine checks offline, then a single parser test when working on
the wire format.

```sh
export UV_OFFLINE=1 CARGO_NET_OFFLINE=true HF_HUB_OFFLINE=1
make check
(cd python && uv run --frozen pytest -q tests/test_format.py::test_any_flipped_byte_is_detected)
git diff --check
```

Use `make review` for the slower browser rebuild, replay and package checks
on a clean tree. It runs the routine checks first and rejects unexpected
changes in `web/`. For a runtime change, follow the
[receipt sequence](CONTRIBUTING.md#before-review) before this comparison.
The [research workflow](docs/REPRODUCE.md#motion-student) needs separate
inputs. Routine review requires neither a teacher download nor training.

## Protect the evidence

- Keep credentials, private paths, raw data, labels and checkpoints out of
  tracked files. Use `work/` for local research inputs.
- Preserve producer history, signed tags and the three measurement locks.
  Changing a parent requires fresh evidence. Never edit a receipt to pass.
- The label recipe hashes `labels.py`, `render.py` and `teacher.py`. Keep
  adjacent type stubs in sync. A source change invalidates cached shards.
- Keep held-out observations out of fitting and selection. Report the task
  count, denominator, seeds, simulator and source for each comparison.
- Preserve integer rounding, saturation, random draw order and plan bytes.
  Compare the full records before accepting new golden vectors.
- Regenerate result tables from records. Keep browser replays separate from
  research measurements. The paired study reused demonstrations.

## Review practice

Link the issue and decision, add a focused regression and update the
affected documentation. Use an imperative commit subject. Report commands,
skips, compatibility and byte changes. Use plain British English in new
prose and keep public identifiers unchanged. Send security reports through
the [private route](SECURITY.md#private-reporting).

## Layout

| Path | Responsibility |
| --- | --- |
| `python/jepa_pusht/` | Data, fitting, export, reference planner and evidence readers |
| `python/checks/`, `python/tests/` | Replay, release checks and regression tests |
| `rust/` | Native library, C interface, simulator and browser module |
| `web/`, `tests/` | Static demo, browser worker and cross-host checks |
| `models/`, `fixtures/`, `results/` | Released graphs, test inputs and ordered evidence |
| `docs/`, `tools/` | Contracts, reproduction guide and isolated source checker |
