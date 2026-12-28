# 03. Data model

## Notation

`uN` and `iN` are unsigned and signed integers of width N. `f16/f32/f64`
are finite binary floats. Arrays are C-order, little-endian on disk.
`T[n,m]` fixes every axis, `T[]` is a list and `T?` is nullable. `A | B` is
a closed union. All record fields are required unless specified. `Hash` is
64 lowercase hexadecimal SHA-256 digits. `Commit` is a full 40-digit lowercase
revision. `Id` follows [NAME](02-public-api.md#commands). `Time` is UTC
RFC 3339 to whole seconds. A `Path` in a record is a portable relative path
with slash separators and no empty, dot or parent component.

**SCHEMA.** Top-level durable JSON records and JSONL rows have `schema:1` and a
discriminating `kind`. Read UTF-8 without a BOM. Reject duplicate keys,
wrong types, non-finite numbers, missing fields, unknown versions and
unrecognised core fields. Allow an optional `extensions:{string:scalar}`
for ignorable metadata only. Write sorted keys, compact separators, UTF-8,
one trailing LF. Byte hashes include the LF. A logical digest `H(x)` uses
the same compact JSON without that LF, on integers, strings, bools, null,
lists and objects only. Never recompute another runtime's JSON float spelling
to identify a file. Encode u64 seeds as unsigned decimal strings without
leading zeros except `"0"`. Schema rules do not change the v2 binary or
upstream files. A manifest records the schema and hash of binary companions.

## Input and training types

```text
State      = f32[7]   # agent x,y, block origin x,y, radians, agent vx,vy
ExpertData = {length:i64[E],offset:i64[E],demo:i64[E],
              state:f32[R,7],action:f32[R,2]}
Split      = {train:i64[],dev:i64[],test:i64[]}
Episodes   = {name:string,episode:i64[n],start:i64[n]}
TaskSet    = {schema:1,kind:"tasks",name:string,split_sha256:Hash,
              sample_seed:42,goal_offset:25,pairs:i64[n,2],pairs_sha256:Hash}
Shard      = {image:u8[F,64,64,3],latent:f16[F,192],episode:i64[F],step:i64[F]}
Student    = {latent_dim:u16,channels:u16[4],pred_hidden:u16,prop_hidden:u16}
Projection = {mean:f32[192],basis:f32[192,d],explained:f64}
Checkpoint = {schema:1,kind:"checkpoint",config:Student,fused:bool,bits:0|4|8,
              state:map[string,TensorF32],projection_sha256:Hash,run_id:Hash}
```

**INDEX.** Offsets are exclusive prefix sums of positive lengths. `R=sum(length)`.
Each demo occurs in exactly one split. No window crosses episodes. Record
`H(Split)` and `H(pairs)`, preserving ordered integer pairs. A valid task has
`0 ≤ start < length[episode]−25`. A shard index determines exact ordered
episode and step vectors. A [shard receipt](../rfcs/RFC-0002-teacher-labels.md#shard-commit)
precedes reuse. [Training](../rfcs/RFC-0003-student-training.md#recipe) defines
the typed TOML and internal checkpoint restrictions. Only a teacher-target
checkpoint may enter the release path.

## Graph and plan

```text
CemConfig  = {samples:u16,elites:u16,iters:u16,init_std:u16,min_std:u16}
Header     = {flags:u16,img_size:64,latent_dim:u16,action_dim:2,action_block:5,
              horizon:5,cem:CemConfig,cem_seed:u64,action_mean_q16:i32[2],
              action_std_q16:i32[2]}
Tensor     = {dtype:0|1|2,data:i8[...]|i32[...]}
JepaFile   = {header:Header,tensors:map[string,Tensor],raw:bytes}
ByteCounts = {total:u32,header:128,directory:u32,weights:u32,
              biases:u32,requantization:u32}
Plan       = {actions:i16[50],cost:i64,hash:Hash,imagined:i16[6,d],goal:i16[d]}
```

**BOUNDED-GRAPH.** `1 ≤ d ≤ 192`, four channel widths in 1..128, predictor
hidden width 1..512, proposal hidden width 0..256. Zero disables the proposal.
Each fan-in ≤ 65,536. `2 ≤ elites ≤ samples ≤ 1024`, `0 ≤ iters ≤ 64`,
`samples × iters ≤ 16384` and `1 ≤ min_std ≤ init_std ≤ 65535`.
These derived ceilings include every committed configuration and bound
scratch and CPU work for local execution. A file is at most 2 MiB.
[Wire layout and shape equations](../rfcs/RFC-0005-jepa-v2.md#wire-layout)
are normative. `total` equals the sum of the other five byte counts.

**HASH-DOMAINS.** The embedded digest excludes bytes 16..47 of the file.
The registry digest covers every byte, including the embedded digest. The
plan hash covers 50 signed little-endian coordinates, never the seed, file,
cost, JSON or environment actions. Equal plan hashes do not identify a model.

## Lineage

```text
Ref       = {path:Path,sha256:Hash,size:u64}
Manifest  = {schema:1,kind:"run",run_id:Hash,stage:Stage,created:Time,
             commit:Commit,dirty:bool,package:string,python:string,
             packages:map[string,string],locks:Ref[],host:Host,
             inputs:Ref[],settings:Ref,outputs:Ref[]}
Host      = {os:string,arch:string,cpu:string,threads:u16,workers:u16,
             device:"cpu",precision:"f32"|"bf16"|"integer",deterministic:bool}
Stage     = "data"|"label"|"train"|"export"|"eval"|"fixture"|"demo"|"gate"|"report"
```

**PARENTAGE.** A logical path starts at the checkout root. Prefix external
work files with `work/` and remap through `--work`. A receipt never hashes
itself. Record settings after defaults, including seeds and dtype. The
[commit protocol](../rfcs/RFC-0009-pipeline-records.md#identity) defines
`run_id` and storage. Gate, report and fixture verification may run read-only.
Release records embed the pertinent manifest or reference its committed
bytes. Raw work may remain external with sizes, hashes and regeneration steps.

## Motion evidence

The [v1.1 schemas](../rfcs/RFC-0013-motion-student.md#release-records) add
`motion_student`, `motion_study` and `motion_gate`, each with `schema:1`.
Dispatch on kind before version. Preserve the earlier model, task digests
and promotion receipt. Each cohort orders all policies by the same episode
and starting index. Never join cohorts by row number. Derived tables use
the validated study. Round fractions only for presentation.

## Durable outputs

| Record and path | Owner and validation |
| --- | --- |
| `work/expert/split.json`, `work/tasks/{official,dev,test}.json` | [split and ordered tasks](../rfcs/RFC-0001-inputs-and-tasks.md#task-order) |
| `work/labels/shard-NNN.{npz,json}` | [label pairs and receipt](../rfcs/RFC-0002-teacher-labels.md#shard-commit) |
| `work/runs/NAME/{projection.npz,float.pt,final.pt,metrics.jsonl,manifest.json}` | [training lifecycle](../rfcs/RFC-0003-student-training.md#lifecycle) |
| `models/NAME.{jepa,json}` | [calibration record](../rfcs/RFC-0004-integer-export.md#scale-record) and [registry](../rfcs/RFC-0011-release-evidence.md#registry) |
| `results/SET/SYSTEM.json`, `results/SET/{tasks,demos}.json` | [result and metric schema](../rfcs/RFC-0008-evaluation.md#result-record) |
| `models/gate.json` | [promotion policy](../rfcs/RFC-0011-release-evidence.md#promotion) |
| `web/{tasks,bundle}.json` | [demo identity](../rfcs/RFC-0010-browser-demo.md#bundle) |
| `fixtures/golden.json` | [golden cases](07-testing-strategy.md#golden-cases) |

Legacy unversioned results, checkpoints and shards cannot be promoted by
adding a schema key. Regenerate from verified parents. Preserve published
v2 fixtures as compatibility inputs. [Version policy](09-release-and-versioning.md#compatibility)
governs breaking changes.
