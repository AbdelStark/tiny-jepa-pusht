# RFC-0002: Teacher inference and resumable label shards

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.4

## Summary

Render the pinned states once at full resolution, downsample the same images
for the student and save paired teacher latents with an identity receipt per
shard. Resume only from a contiguous, verified prefix.

## Motivation

The [training pipeline](../spec/01-architecture.md#stage-graph) can spend much
longer producing labels than checking their identity. Reusing an old file
named `shard-000.npz` after changing the renderer would silently attach the
wrong target to every student frame.

## Goals

- Produce aligned image, latent, episode and step arrays without test demos.
- Recreate the same row order across renderer worker counts and restarts.
- Detect a wrong teacher, corrupt archive or incompatible precision before training.

## Non-Goals

- No full-resolution pixel cache, accelerator fallback or distillation of teacher predictions.

## Proposed Design

### Teacher boundary

`load_teacher(root: Path) -> nn.Module` consumes only [verified files](RFC-0001-inputs-and-tasks.md#pins).
Match the pinned config to an allowlist of numeric fields. Build the encoder
with width 192, 12 layers, three heads, intermediate width 768, image 224,
patch 14, no pooler or mask token. Use the existing six-layer predictor,
10-coordinate action embedder and two 192→2048→192 projection heads with
batch normalisation from the fixed constructors. Ignore declarative target
names. Never execute them. Require strict CPU state loading, evaluation mode,
disabled gradients and no changes to running buffers. Report incompatible
keys or shapes as `E_CHECKPOINT`.

`render_state(env, state:f32[7]) -> u8[224,224,3]` sets agent position,
block angle then origin and reindexes both bodies without stepping. Reset
each worker's environment with seed 0. Keep the simulator's background
goal marker. `to_student(frame) -> u8[64,64,3]` area-resizes the same RGB
frame. Preserve RGB order. Reject a wrong shape, channel order declaration
or dtype rather than casting the wrong range.

`encode_frames(model, frames:u8[B,224,224,3]) -> f32[B,192]` permutes to
NCHW, divides by 255 in f32, subtracts `[0.485,0.456,0.406]` and divides
by `[0.229,0.224,0.225]` channelwise. Add the singleton time axis, run
`model.encode({"pixels": pixels})["emb"][:,0]` in inference mode with CPU
bf16 autocast, then convert to f32. Store f16 only after testing finiteness
both before and after the cast. Batch size is 64 including a final short
batch. Record precision and library identity. A failed capability probe
stops the run. No unrecorded fallback.

### Row plan

`plan_shards(data: ExpertData) -> list[tuple[i64[],i64[]]]` concatenates
train then dev episode indices. With one PCG64 generator at seed 7,
permute the vector, then draw one integer phase in `[0,5)` per permuted
episode. Chunk into groups of 256, retaining the tail. For each episode
use `range(phase,length−1,5)`. Preserve that order through ordered worker
results. A parent process alone performs inference, preserving batching
across episode boundaries within a shard. Bound the outstanding render
queue to twice the worker count. Close workers and simulator instances
on success, interruption and error. The standard prefix is 36 of 66
shards, 216,028 train and 14,517 dev frames. No test row enters the queue.

### Shard commit

`build_labels(data, teacher_dir, out_dir, *, max_shards=None, render_workers=1, batch=64) -> None`
writes [Shard](../spec/03-data-model.md#input-and-training-types) as an
uncompressed NPZ. Next to it write the following receipt last.

```text
Receipt = {schema:1,kind:"shard",index:u16,rows:u32,archive:Ref,
           split_sha256:Hash,plan_sha256:Hash,sources:Ref[],teacher:Ref[],
           renderer:string,precision:"bf16",storage:"f16",batch:64,
           producer:Commit,settings_sha256:Hash}
```

`plan_sha256=H([[episode,step],...])` for this shard. Include pin, renderer
package versions and preprocessing revision in the settings. Verify archive
size, hash, member set, exact shapes, row plan, finite arrays and identity
on resume. A missing receipt marks an unfinished archive. Rebuild under
the writer lock. Reject an incompatible completed prefix with `E_INTEGRITY`
and require a fresh work root. A failed worker cannot advance the prefix.
Report completed rows and elapsed time per shard.

## Alternatives Considered

- Reading compressed dataset images would match a different input pipeline and require a large extra download. Rendering gives the student the evaluation preprocessing path.
- Keeping f32 latents avoids a conversion but doubles target storage. Store f16 with explicit comparison to the f32 batch and do statistics at higher precision.
- Trusting filenames makes restart cheap. It cannot catch a stale producer or a changed episode permutation.

## Drawbacks

Floating inference depends on the CPU implementation. Even identical row IDs
do not establish bitwise equality of latents across machines. The teacher and
renderer are required again when a receipt becomes invalid.

## Migration / Rollout

Keep numeric filenames. Treat legacy unreceipted shards as unverified, move
the old work root aside or rebuild explicitly in an empty one. Add receipt
validation to `LabelSet` before making the standard 36-shard run.

## Testing Strategy

- Compare worker counts 1 and 2, the final partial batch and a stop after archive rename. Assert exact row order, no duplicate episodes and no teacher call for verified shards.
- On a two-frame teacher smoke, check finite shape, disabled gradients, unchanged buffers and correct preprocessing of all-black and all-white images. Check f16 round-trip error ≤ `0.0005·abs(x)+3e−8` per finite element.
- Change one phase, source hash, renderer identity, archive member or storage dtype and require a failed resume. Check the first 36 counts against the pinned files.

## Open Questions

None. Other precision modes need separate cache identities and acceptance evidence.

## References

- [Teacher constructor](../../python/jepa_pusht/teacher.py)
- [Renderer](../../python/jepa_pusht/render.py)
- [Student windows](RFC-0003-student-training.md#windows-and-projection)
