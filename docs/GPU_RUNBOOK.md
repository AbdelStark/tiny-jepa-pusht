# GPU runbook

This machine image used to build the repository has no GPU. The commands below are the exact Phase 1 and Phase 2 jobs to run on a single CUDA GPU. Do not fill the README success-rate slots until these jobs write measured numbers.

Set a workspace and keep artifacts out of git until you choose to publish them:

```bash
export REPO_ROOT="$(pwd)"
export STABLEWM_HOME="${STABLEWM_HOME:-$HOME/.stable-wm}"
mkdir -p "$STABLEWM_HOME" "$REPO_ROOT/artifacts" "$REPO_ROOT/checkpoints"
```

## Environment

```bash
cd "$REPO_ROOT/python"
uv venv --python=3.10
source .venv/bin/activate
uv pip install -e ".[dev,train,eval]"
uv pip install "transformers==4.57.6" hdf5plugin
```

`transformers` 5.x renames ViT keys and will not load `quentinll/lewm-pusht` without a remap. Pin 4.57.6 for the teacher baseline.

## Phase 1 — teacher baseline

Download the public checkpoint and confirm the honest byte count:

```bash
cd "$REPO_ROOT"
python python/scripts/eval_teacher.py --download --cache-dir checkpoints/lewm-pusht --out artifacts/teacher_bytes.json
```

Expected: `weights.pt` is **72,290,721** bytes. The script records that size and the published 96% figure. It leaves `measured_success_rate` null.

Convert and evaluate with the official LeWM / stable-worldmodel path:

```bash
hf download quentinll/lewm-pusht --local-dir "$STABLEWM_HOME/hf_pusht"
# Follow https://github.com/lucas-maes/le-wm to write
# $STABLEWM_HOME/pusht/lewm_object.ckpt from weights.pt + config.json

# Dataset used by the official eval
# place pusht_expert_train.h5 under $STABLEWM_HOME

cd /path/to/le-wm
python eval.py --config-name=pusht.yaml policy=pusht/lewm
```

Official protocol:

- env `swm/PushT-v1`
- seed 42
- 50 evaluation episodes in the default config; increase if you want a tighter interval
- goal offset 25 steps
- eval budget 50
- CEM 300 samples, 30 elites, 30 iterations
- horizon 5, action block 5

Record successes, Wilson and bootstrap intervals, planning latency, and the 72,290,721-byte checkpoint size. Write them to `artifacts/teacher_measured.json`. Only then replace the teacher row's measured fields.

## Phase 2 — distillation, QAT, Pareto sweep

One command trains the latent/bit/proposal sweep, exports `.jepa` files, and writes a Pareto table. Official success stays null until you run the integer planner inside `stable-worldmodel`.

```bash
cd "$REPO_ROOT"
python python/scripts/pareto_sweep.py \
  --dataset "$STABLEWM_HOME/pusht_expert_train.h5" \
  --teacher-dir checkpoints/lewm-pusht \
  --out-dir artifacts/pareto \
  --epochs 8 \
  --qat-epochs 3 \
  --device cuda
```

Sweep rows:

| latent | bits | proposal |
| ---: | ---: | --- |
| 16 | 8 | yes |
| 32 | 8 | yes |
| 64 | 8 | yes |
| 32 | 4 | yes |
| 32 | 8 | no |

Single-model path if you want one artifact first:

```bash
python python/scripts/distill.py \
  --dataset "$STABLEWM_HOME/pusht_expert_train.h5" \
  --teacher-dir checkpoints/lewm-pusht \
  --latent-dim 32 \
  --epochs 8 \
  --device cuda \
  --out artifacts/student_z32.pt

python python/scripts/qat_export.py \
  --student artifacts/student_z32.pt \
  --dataset "$STABLEWM_HOME/pusht_expert_train.h5" \
  --bits 8 \
  --epochs 3 \
  --device cuda \
  --out artifacts/student_z32_int8.jepa
```

CPU smoke of the same scripts, without teacher weights:

```bash
python python/scripts/distill.py --synthetic --device cpu --epochs 1 --out /tmp/student.pt
python python/scripts/qat_export.py --student /tmp/student.pt --synthetic --device cpu --epochs 1 --out /tmp/student.jepa
```

## Drop trained weights into the demo

After a real export, rebuild WASM if needed and replace the smoke fixture:

```bash
cp artifacts/student_z32_int8.jepa web/model.jepa
```

Then point `web/app.js` at `model.jepa` and remove the smoke banner only after the file header no longer has the smoke flag. Keep the banner if the file is still the untuned fixture.

## Integer eval of an exported student

Diagnostic only, not the official score:

```bash
python -m jepa_pusht.cli eval-integer --model artifacts/student_z32_int8.jepa --episodes 8 --out artifacts/student_diag.json
```

Official student score: wrap `IntegerPlanner` as the Push-T policy, use the same 50-step protocol as Phase 1, and report Wilson/bootstrap intervals over the fixed seeds.

## Parity after export

```bash
python python/scripts/export_smoke.py
bash scripts/build.sh
```

A trained `.jepa` can be substituted for `fixtures/smoke.jepa` in the parity check. The hash must still match across Python, native Rust, and WASM.
