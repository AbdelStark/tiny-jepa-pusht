"""Keep checks independent of fixture authorship and name the first divergent value."""

import copy
from pathlib import Path

import numpy as np
import pytest

from checks.parity import check_plan, reject
from jepa_pusht.fixtures import GOLDEN, SMOKE, frames
from jepa_pusht.format import load
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeSim
from jepa_pusht.provenance import read_json

ROOT = Path(__file__).resolve().parents[2]


def test_both_loaders_reject_all_cases():
    assert reject(ROOT) == 41


def test_mutations_name_the_disagreement():
    row = read_json(ROOT / GOLDEN)["models"][0]["cases"][1]
    with NativeSim() as sim:
        a, b = frames(ROOT, sim, row["input"])
    model = IntegerModel(load(ROOT / SMOKE))
    plan = model.plan(a, b, 0)
    env = model.to_env_action(plan.actions)
    check_plan(row, plan, env)
    for field in ("actions", "imagined", "goal", "env_q16", "cost", "hash"):
        bad = copy.deepcopy(row)
        if field == "env_q16":
            bad[field][1] += 1
        elif field == "imagined":
            bad["plan"][field][0][0] += 1
        elif field in ("actions", "goal"):
            bad["plan"][field][0] += 1
        else:
            bad["plan"][field] = "a" * 64 if field == "hash" else 0
        with pytest.raises(AssertionError, match=field):
            check_plan(bad, plan, env)


def test_preview_does_not_change_live_contact_state(simulated_data):
    with NativeSim() as live, NativeSim() as preview:
        pose = simulated_data.state[23].astype(np.float64)
        live.set_state(pose)
        initial = live.state
        preview.set_state(initial)
        for action in simulated_data.action[23:48].astype(np.float64):
            preview.step(action)
        np.testing.assert_array_equal(live.state, initial)
        assert not np.array_equal(preview.state, initial)
        preview.set_state(pose)
        np.testing.assert_array_equal(preview.state, initial)
