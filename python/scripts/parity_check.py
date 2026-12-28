#!/usr/bin/env python3
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
sys.path.insert(0, str(ROOT))

from jepa_pusht.format import load_jepa
from jepa_pusht.integer import IntegerPlanner, plan_hash
from jepa_pusht.smoke import export_smoke


def deterministic_frame(seed: int, img_size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(img_size, img_size, 3), dtype=np.uint8)


def main() -> None:
    model_path = REPO / "fixtures" / "smoke.jepa"
    if not model_path.exists():
        export_smoke(str(model_path))
    model = load_jepa(str(model_path))
    obs = deterministic_frame(1, model.header.img_size)
    goal = deterministic_frame(2, model.header.img_size)
    seed = 42
    py = IntegerPlanner(model).plan(obs, goal, seed=seed)

    native = REPO / "rust" / "target" / "release" / "jepa-plan"
    if not native.exists():
        raise SystemExit("native jepa-plan binary missing; build rust first")
    obs_path = REPO / "artifacts" / "parity_obs.bin"
    goal_path = REPO / "artifacts" / "parity_goal.bin"
    out_path = REPO / "artifacts" / "parity_native.bin"
    obs_path.parent.mkdir(parents=True, exist_ok=True)
    obs_path.write_bytes(obs.tobytes())
    goal_path.write_bytes(goal.tobytes())
    native_json = subprocess.check_output(
        [
            str(native),
            "--model",
            str(model_path),
            "--obs",
            str(obs_path),
            "--goal",
            str(goal_path),
            "--seed",
            str(seed),
            "--out",
            str(out_path),
        ],
        text=True,
    )
    native_report = json.loads(native_json)
    native_actions = np.frombuffer(out_path.read_bytes(), dtype="<i2").reshape(py.actions.shape)
    if not np.array_equal(native_actions, py.actions):
        raise SystemExit("native actions differ from Python integer reference")
    if native_report["plan_sha256"] != py.plan_sha256:
        raise SystemExit("native plan hash differs from Python integer reference")

    wasm_script = REPO / "scripts" / "run_wasm_plan.mjs"
    wasm_out = REPO / "artifacts" / "parity_wasm.bin"
    wasm_json = subprocess.check_output(
        [
            "node",
            str(wasm_script),
            str(REPO / "web" / "jepa_pusht.wasm"),
            str(model_path),
            str(obs_path),
            str(goal_path),
            str(seed),
            str(wasm_out),
        ],
        text=True,
    )
    wasm_report = json.loads(wasm_json)
    wasm_actions = np.frombuffer(wasm_out.read_bytes(), dtype="<i2").reshape(py.actions.shape)
    if not np.array_equal(wasm_actions, py.actions):
        raise SystemExit("WASM actions differ from Python integer reference")
    if wasm_report["plan_sha256"] != py.plan_sha256:
        raise SystemExit("WASM plan hash differs from Python integer reference")
    if plan_hash(wasm_actions) != py.plan_sha256:
        raise SystemExit("recomputed WASM hash mismatch")
    print(
        json.dumps(
            {
                "ok": True,
                "plan_sha256": py.plan_sha256,
                "best_cost": py.best_cost,
                "action_count": int(py.actions.size),
            }
        )
    )


if __name__ == "__main__":
    main()
