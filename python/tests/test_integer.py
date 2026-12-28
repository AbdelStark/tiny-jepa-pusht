from pathlib import Path

import numpy as np

from jepa_pusht.format import load_jepa
from jepa_pusht.integer import IntegerPlanner, IntegerWorldModel, plan_hash
from jepa_pusht.smoke import export_smoke


def _frame(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)


def test_encode_predict_deterministic(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jepa"
    export_smoke(str(path))
    world = IntegerWorldModel(load_jepa(str(path)))
    obs = _frame(1)
    z1 = world.encode(obs)
    z2 = world.encode(obs)
    assert np.array_equal(z1, z2)
    action = np.zeros(10, dtype=np.int32)
    nxt = world.predict(z1, action)
    assert nxt.shape == (32,)
    assert nxt.dtype == np.int32


def test_cem_plan_hash_stable(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jepa"
    export_smoke(str(path))
    planner = IntegerPlanner(load_jepa(str(path)))
    obs = _frame(3)
    goal = _frame(4)
    first = planner.plan(obs, goal, seed=42)
    second = planner.plan(obs, goal, seed=42)
    assert np.array_equal(first.actions, second.actions)
    assert first.plan_sha256 == second.plan_sha256
    assert first.plan_sha256 == plan_hash(first.actions)
    other = planner.plan(obs, goal, seed=43)
    assert other.plan_sha256 != first.plan_sha256


def test_proposal_changes_or_runs(tmp_path: Path) -> None:
    path = tmp_path / "smoke.jepa"
    export_smoke(str(path), with_proposal=True)
    model = load_jepa(str(path))
    assert model.header.has_proposal
    result = IntegerPlanner(model).plan(_frame(5), _frame(6), seed=7)
    assert result.actions.shape == (5, 10)
