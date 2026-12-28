# RFC-0005: The bounded .jepa v2 container

- Status: Accepted
- Authors: @AbdelStark
- Created: 2026-12-28
- Target milestone: v0.3

## Summary

Keep the little-endian v2 layout and define a single accepted graph profile.
Require both readers to validate the full directory, semantic tensor shapes,
numeric ranges and resource limits before publishing an immutable model.

## Motivation

A [byte-counted controller](../spec/00-overview.md#release-criteria) must
carry everything needed by the planner. A digest can be recomputed for
nonsensical shapes. Two matrices with equal element counts can mean different
computations. An unchecked dimension also controls host buffer sizes.

## Goals

- Read both baseline files unchanged and reproduce their accounting.
- Reject structurally invalid inputs consistently on 32- and 64-bit targets.
- Write one canonical encoding per header and tensor map.

## Non-Goals

- No v1 wire reader, extension tensors, compression, authentication scheme or general graph interpreter.

## Proposed Design

### Wire layout

`parse(raw: bytes) -> JepaFile`, `serialize(header, tensors) -> bytes` and
`Model::from_bytes(&[u8]) -> Result<Model,String>` implement the same profile.
File layout in order is the following header, `n` fixed 64-byte directory
entries and `P` contiguous payload bytes. Byte offsets are zero-based.

| Start | Stored type | Value |
| ---: | --- | --- |
| 0 | u8[4] | ASCII `JEPA` |
| 4 | u16 | 2 |
| 6 | u16 | bit 0 int4, bit 1 proposal, bit 2 smoke, other bits zero |
| 8 | u32 | 128 |
| 12 | u32 | P, payload bytes only |
| 16 | u8[32] | SHA-256 of `raw[0:16] || raw[48:]` in that order |
| 48 | u16[5] | 64, latent d, 2, 5, 5 |
| 58 | u16[3] | samples, elites, iterations |
| 64 | u64 | default seed |
| 72 | u16 | n, 42 with proposal or 34 without |
| 74 | u16[2] | initial and minimum std |
| 78 | u8[2] | zeros |
| 80 | i32[2] | x,y action means in Q16 |
| 88 | i32[2] | x,y action deviations in Q16 |
| 96 | u8[32] | zeros |

Each directory entry stores a NUL-terminated ASCII name of 1..23 bytes at
0, with zeros through byte 23. Byte 24 is rank 1..4. Byte 25 is dtype
0=i8, 1=packed i4, 2=i32. Bytes 26..33 store four u16 dimensions padded
with ones. Bytes 34..41 are u32 offset relative to payload start and u32
size. Bytes 42..63 must be zero. All tensor extents are positive.
For `m=product(shape)` expect `m`, `(m+1)//2` or `4m` bytes respectively.
Weights are row-major signed two's complement. The first i4 occupies the
low nibble. Sign-extend each separately. For odd lengths the unused high
nibble is zero. For example `[-7,7,-1]` packs to hex `79 0f`.

### Tensor inventory

Infer `c0..c3`, `h` and optional `p` from weight leading axes, then check
[dimension limits](../spec/03-data-model.md#graph-and-plan). In canonical
order each layer L contributes `L.w` with shape below, then `L.b:i32[O]`,
`L.mult:i32[O]` and `L.shift:i32[1]`, where O is the first weight axis.
The int4 flag selects dtype 1 for **every** weight, otherwise dtype 0.

| Layer in order | Weight shape |
| --- | --- |
| `enc.conv0` | `[c0,3,3,3]` |
| `enc.conv1` | `[c1,c0,3,3]` |
| `enc.conv2` | `[c2,c1,3,3]` |
| `enc.conv3` | `[c3,c2,3,3]` |
| `enc.fc` | `[d,16·c3]` |
| `pred.fc0` | `[h,d+10]` |
| `pred.fc1` | `[h,h]` |
| `pred.fc2` | `[d,h]` |
| `prop.fc0` if enabled | `[p,2d]` |
| `prop.fc1` if enabled | `[50,p]` |

Append `pred.act.mult:i32[1]` and `pred.act.shift:i32[1]` last. Writers
order payloads as entries, independent of mapping insertion order. Readers
may accept a permutation when names, offsets and sizes still form an exact
partition. Serialising such a file canonicalises its order and changes the
full digest. Never replace measured input bytes during verification.

### Validation

1. Limit a read to 2 MiB plus one sentinel byte. Reject excess with `E_LIMIT`.
   Check the 128-byte envelope, flags, count, exact `128+64n+P` and digest.
2. Check CEM fields, dimensions and action deviations >0. At each axis
   verify `mean_q16 + round_div(q·std_q16,8192)` fits signed i32 at
   `q=±32767` using i64. Monotonicity then covers the whole domain.
3. Validate all names, ranks, padded dimensions, dtypes, exact expected
   shapes and lengths, including scalar shapes. Use checked integer products,
   sums and slices. Sort spans by offset and require first start 0, each
   next start equal to prior end, final end P. No missing, duplicate,
   unreferenced or overlapping entries.
4. Only then decode weights and constants. Require weights in `[−7,7]`
   or `[−127,127]`, positive multipliers below 2²⁴ and shifts 0..62.
   Bias covers all i32. Reject unequal hidden widths. Never use a narrow
   absolute value to validate a minimum signed value.
5. Freeze validated header and tensors with owned byte storage. Host APIs
   must not depend on mutation by a caller. Any failure discards partial
   state. Use [the failure order](../spec/04-error-model.md#precedence-and-cleanup).

### Byte accounting

`byte_accounting() -> ByteCounts` counts raw header, directory, weight,
bias, and multiplier plus shift bytes. `with_cem` preserves all tensors,
validates the new budget, reserialises and recomputes both identities.
The release has 42 records, 172,976 weight bytes, 3,272 bias bytes and
3,320 conversion bytes. Do not count decoded memory as deployed bytes.

## Alternatives Considered

- An existing tensor archive would reduce custom format code but still needs a portable integer graph, normalisation and planner metadata. The two v2 readers already exist.
- Requiring only matching element counts eases reshaping. It accepts a transposed matrix with a valid digest and a different meaning.
- A new version could encode more shapes explicitly. The current directory already supplies them, so an incompatible change buys no required capability.

## Drawbacks

The profile excludes arbitrary graphs and zero multipliers. Stricter
readers may reject hand-written v2 files that once slipped through.
Validation needs a complete directory pass before inference.

## Migration / Rollout

Keep the on-disk version. Add shared positive and negative fixtures, then
update both parsers, serializer and format notes in lockstep. Document
re-export from the original trusted checkpoint for rejected legacy data.

## Testing Strategy

- Parse the two baseline files, check exact byte counts and round-trip their canonical bytes. Permute the input map and check identical writer output.
- Recompute the digest after mutating a reserved byte, name terminator, range overlap, axis order, dtype tag, missing proposal flag, zero scale, unused nibble or action endpoint. Require the same error class on both readers.
- Exercise 34 and 42 tensors, int4 odd tails, truncation at each boundary, trailing bytes, 32-bit shape overflow and over-budget CEM. Assert no panic, runaway allocation or partially exposed handle.

## Open Questions

None. A new interpretation must use a new version.

## References

- [Original format](../FORMAT.md)
- [Byte accounting](../spec/08-performance-budget.md#workload)
- [Integer units](RFC-0006-integer-planner.md#arithmetic)
