# RFC-0001: Verified inputs and demonstration splits

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.3

## Summary

Use immutable state/action arrays, group replays by their original demonstration
and persist the exact ordered evaluation pairs. Fit student action statistics
only on training transitions. Preserve the comparison selection, including its
last-row sampling quirk, as an explicitly named protocol.

## Motivation

The [held-out requirement](../spec/00-overview.md#release-criteria) fails if
one replay teaches the model how to normalise another replay from the test set.
The [input audit](../spec/11-baseline.md#input-fingerprints) also found train
demonstrations among comparison tasks. One global success number hides both facts.

## Goals

- Recreate the split and task fingerprints from seven verified files.
- Recover from an interrupted acquisition without trusting a partial download.
- Prove that changing a test action leaves student statistics unchanged.

## Non-Goals

- No pixel archive, live data discovery or per-episode random split.
- No assertion that the teacher was trained on disjoint data.

## Proposed Design

### Pins

`data.download(root: Path) -> Path` and `teacher.download_teacher(root: Path) -> Path`
share `fetch_verified(url: str, dest: Path, sha256: str, size: int) -> Path`.
Use the fixed paths in [data.py](../../python/jepa_pusht/data.py) and
[teacher.py](../../python/jepa_pusht/teacher.py). The first five paths
are relative to `JU9999/lewm_pusht_64px` revision
`038d29b9b493319e094b16a65bda0340f8032201` under `tensordict/`. The last
two use `quentinll/lewm-pusht` revision `22b330c28c27ead4bfd1888615af1340e3fe9052`.

| Path | Bytes | SHA-256 |
| --- | ---: | --- |
| `frames/action.memmap` | 18693888 | `db62c4b5317b53e1e256140146b512419a79f27f805f411637a18be8bcc18011` |
| `frames/state/observation.memmap` | 65428608 | `8a111cc5a53925c99a0b9ca813eb932a47664fa2c0c7309e7b84935afa3f2047` |
| `episodes/ep_len.memmap` | 149480 | `b3ae3f91caaff47ed4066e80738f01ccb849b49855187b253360cd076daa8ef4` |
| `episodes/ep_offset.memmap` | 149480 | `786c0dbea2cd84ad557372d3c7c19d217246c7cee3df25f9a140c803fe9b4ec7` |
| `episodes/source_demo_id.memmap` | 149480 | `a6e81b9e2457f7d887b61fc28bd45e8e06b317b1093ad98cb9c9d3dc9145acfe` |
| `weights.pt` | 72290721 | `48938400ae3464c9680731287f583a9cb516f55a8ec64ea13a91be47fb15b607` |
| `config.json` | 1313 | `2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09` |

One writer per destination. Stream and verify under the [acquisition policy](../spec/06-security.md#acquisition).
Cache hits require length and digest. A failed transfer cannot replace a valid
destination. Subsequent consumers verify local identities, fail offline on a
mismatch and never initiate downloads.

### Source validation

`ExpertData(root: str | Path)` loads [typed arrays](../spec/03-data-model.md#input-and-training-types)
without native-endian assumptions. Check lengths, offsets, nonnegative
demo IDs, file sizes, seven finite state columns and finite nonterminal
actions before returning. Exclude terminal actions structurally. There is
no following transition even if the stored row is finite. Reject short,
gapped or overlapping data with `E_DATA`. Require at least one train demo.

Apply `default_rng(20260313).permutation(unique_sorted_demo_ids)` using the
locked PCG64 implementation. Sort the first 19 for test, next nine for dev
and remainder for train. Store `{schema:1,kind:"split",seed:20260313,
groups:Split,split_sha256:H(groups)}`. Select episodes by membership in
increasing episode order. Assert disjointness and complete coverage.

### Action statistics

`ExpertData.action_stats(scope: Literal["train","teacher"]) -> tuple[f64[2],f64[2]]`
uses a two-pass population mean and standard deviation (ddof 0) in row order.
For `train`, include all 1,965,258 nonterminal training transitions, independent
of label prefix. Expected rounded Q16 mean `[-490,466]` and standard deviation
`[13730,13601]`. For `teacher` keep the upstream comparison adapter's existing
all-demo nonterminal convention. Record scope with every model or teacher
result. Reject empty, non-finite, zero-variance or unrepresentable scales.
The teacher scaler must never enter a student run.

### Task order

`official_episodes(n=50, seed=42) -> Episodes` enumerates all pairs in
episode-major then start-major order with `start+25 < length`. Let `L`
be the count. Sample `n` indices without replacement from `range(L−1)`
using a fresh `default_rng(seed).choice(L-1, size=n, replace=False)`.
The deliberate last-candidate exclusion preserves the current comparison set.
`split_episodes(split: str, n: int, seed: int=42) -> Episodes` instead passes
the **array** of eligible original indices for that split to `choice`,
including its last element. Sort sampled indices before gathering pairs.
Persist [TaskSet](../spec/03-data-model.md#input-and-training-types) with
`name="<set>-seed42"`. Require exact default hashes before promotion.
A smaller diagnostic sample is a new selection, not necessarily a prefix.
Reject duplicates, an impossible count or a changed fingerprint.
Use the [permutation-prefix vectors](../spec/11-baseline.md#protocol-compatibility)
as regression cases for equal-count, different-task draws.

## Alternatives Considered

- Splitting episodes retains more nominal tasks, but lets augmented siblings cross partitions.
- Reusing the whole-dataset scale preserves previous predictions after retraining. It also lets held-out actions influence the student, so keep it only for the existing teacher comparison.
- Including every eligible row for the official draw is statistically cleaner. It changes the comparison vector and requires a separately named protocol.

## Drawbacks

- The comparison set is unsuitable for a held-out claim. The training-only scaler invalidates older training records.
- Rehashing approximately 157 MB adds local I/O to acquisition and first use.

## Migration / Rollout

Add pins and validation first, persist the split and pairs, then switch the
label, training, export and teacher callers together to explicit scopes.
Old graphs still use their embedded scalers. Refit before promotion.

## Testing Strategy

- Serve short, long, corrupted and interrupted synthetic downloads to the fetch adapter. Assert retry counts, cleanup and identical verified cache reuse.
- Perturb test transitions by a finite constant. Only the teacher statistics may move. Check terminal finite values and missing terminal markers.
- Verify 157/9/19 demo counts, all four [digests](../spec/11-baseline.md#input-fingerprints), the last legal start and a 25-row episode with no valid task.

## Open Questions

None. A revision or sampler change needs a new protocol and fresh fingerprints.

## References

- [Input integrity](../spec/06-security.md#acquisition)
- [Task consumer](RFC-0008-evaluation.md#protocol)
- [Original split implementation](../../python/jepa_pusht/data.py)
