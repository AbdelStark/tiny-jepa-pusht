import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from jepa_pusht.format import load_jepa
from jepa_pusht.integer import IntegerPlanner
from jepa_pusht.smoke import export_smoke

REPO = Path(__file__).resolve().parents[2]


def _frame(seed: int, size: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(size, size, 3), dtype=np.uint8)


@pytest.mark.skipif(shutil.which("cargo") is None, reason="cargo not installed")
def test_python_rust_wasm_plan_hash_match(tmp_path: Path) -> None:
    model_path = REPO / "fixtures" / "smoke.jepa"
    if not model_path.exists():
        export_smoke(str(model_path))
    model = load_jepa(str(model_path))
    obs = _frame(1, model.header.img_size)
    goal = _frame(2, model.header.img_size)
    py = IntegerPlanner(model).plan(obs, goal, seed=42)

    native = REPO / "rust" / "target" / "release" / "jepa-plan"
    if not native.exists():
        subprocess.check_call(["cargo", "build", "--release"], cwd=REPO / "rust")
    obs_path = tmp_path / "obs.bin"
    goal_path = tmp_path / "goal.bin"
    out_path = tmp_path / "native.bin"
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
            "42",
            "--out",
            str(out_path),
        ],
        text=True,
    )
    native_report = json.loads(native_json)
    native_actions = np.frombuffer(out_path.read_bytes(), dtype="<i2")
    assert np.array_equal(native_actions, py.actions.reshape(-1))
    assert native_report["plan_sha256"] == py.plan_sha256

    wasm_path = REPO / "web" / "jepa_pusht.wasm"
    if not wasm_path.exists():
        pytest.skip("WASM binary not built")
    wasm_out = tmp_path / "wasm.bin"
    wasm_json = subprocess.check_output(
        [
            "node",
            str(REPO / "scripts" / "run_wasm_plan.mjs"),
            str(wasm_path),
            str(model_path),
            str(obs_path),
            str(goal_path),
            "42",
            str(wasm_out),
        ],
        text=True,
    )
    wasm_report = json.loads(wasm_json)
    wasm_actions = np.frombuffer(wasm_out.read_bytes(), dtype="<i2")
    assert np.array_equal(wasm_actions, py.actions.reshape(-1))
    assert wasm_report["plan_sha256"] == py.plan_sha256
