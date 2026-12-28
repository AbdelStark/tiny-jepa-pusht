"""Motion protocol changes cannot silently change the original controller or sample."""

from __future__ import annotations

import copy
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from checks.adapt import reserve, reweight
from checks.replay_motion import PixelControl, ablate, centroid
from jepa_pusht import motion, report
from jepa_pusht.bundle import validate_bundle
from jepa_pusht.errors import StageError
from jepa_pusht.format import load
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import sha256_bytes, write_json
from jepa_pusht.student import Student, StudentConfig

ROOT = Path(__file__).resolve().parents[2]


def test_gate_recomputes_ordered_primary_and_stress_results():
    entry = motion.verify(ROOT)
    assert entry["file"]["size"] == 182384
    result = motion.compare(ROOT)
    rates = result["reserve"]["results"]
    assert rates["primary"]["strata"]["all"]["success_by_seed"] == [657, 649, 656]
    assert rates["v1"]["strata"]["all"]["success_by_seed"] == [396, 410, 401]
    contrast = result["reserve"]["differences"]["primary vs v1"]
    assert contrast["all"]["better"] == 19
    assert contrast["all"]["interval"] == pytest.approx([0.22701754385964912, 0.30245614035087715])
    assert motion.passes(contrast)
    assert motion.passes({**contrast, "all": {**contrast["all"], "demo_effect": 0.05}})
    for k in ("demo_effect", "task_effect"):
        assert not motion.passes({**contrast, "move": {**contrast["move"], k: 0}})
    for update in ({"demo_effect": 0.049999}, {"interval": [0, 0.07]}):
        assert not motion.passes({**contrast, "all": {**contrast["all"], **update}})
    stress = result["stress"]["results"]
    assert [stress[k]["strata"]["all"]["success_by_seed"] for k in ("v1", "primary", "direct")] == [
        [27],
        [50],
        [75],
    ]


def test_comparison_tables_preserve_historical_evidence():
    for full, name in ((False, "README.md"), (True, motion.CARD)):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert report.insert_motion(ROOT, source, full=full) == source
        assert ("Mixed predictor + correction" in source) == full
        for marker in ("", report.MOTION_START * 2):
            with pytest.raises(StageError, match="motion_markers"):
                report.insert_motion(ROOT, source.replace(report.MOTION_START, marker), full=full)
    with pytest.raises(StageError, match="motion_markers"):
        report.insert_motion(
            ROOT, report.START + report.MOTION_START + report.MOTION_END, full=False
        )


def test_reject_changed_study_even_when_total_does_not_change(tmp_path):
    study = motion.study(ROOT)
    row = study["reserve"]["runs"]["primary"][0]
    row["outcomes"] = row["outcomes"][::-1]
    write_json(tmp_path / motion.BENCHMARK, study)
    with pytest.raises(StageError, match="ordered_outcomes"):
        motion.study(tmp_path)


def test_mixed_seed_or_corrupt_plan_counts_are_rejected():
    study = motion.study(ROOT)
    reserve = study["reserve"]
    policies = study["freeze"]["policies"]
    for field, value in (("seed", 43), ("plans", "1" * 950), ("outcomes", "0" * 949 + "x")):
        bad = copy.deepcopy(reserve)
        bad["runs"]["primary"][0][field] = value
        with pytest.raises(StageError):
            motion.summarize(bad, policies, stress=False)


def test_current_bundle_binds_new_graph_and_freeze(tmp_path):
    directory = tmp_path / "web"
    shutil.copytree(ROOT / "web", directory)
    bundle = validate_bundle(directory, root=ROOT, release=True)
    assert bundle["model"]["sha256"] == motion.read_registry(ROOT)["file"]["sha256"]
    bundle["gate_sha256"] = sha256_bytes((ROOT / "models/gate.json").read_bytes())
    write_json(directory / "bundle.json", bundle)
    with pytest.raises(StageError, match="gate_sha256"):
        validate_bundle(directory, root=ROOT, release=True)


@torch.no_grad()
def test_integrator_signs_and_gain_preserve_visual_predictions():
    torch.manual_seed(314)
    model = Student(StudentConfig()).eval()
    model.pred[2].weight.normal_(0, 0.02)
    mean, std = np.array([0.01, -0.05]), np.array([0.19, 0.21])
    reserve(model, mean, std)
    x = torch.randn(9, 96)
    u = torch.randn(9, 5, 10)
    path = model.rollout(x, u)
    expected = (u.numpy().reshape(9, 5, 5, 2) * std + mean).sum(2).cumsum(1)
    np.testing.assert_allclose((path[:, :, -2:] - x[:, None, -2:]).numpy(), expected, atol=2e-6)
    inverse = model.propose(x, path[:, -1])
    reweight(model, 6)
    x[:, -2:] *= 6
    adjusted = model.rollout(x, u)
    torch.testing.assert_close(adjusted[:, :, :94], path[:, :, :94])
    torch.testing.assert_close(adjusted[:, :, -2:], 6 * path[:, :, -2:])
    torch.testing.assert_close(model.propose(x, adjusted[:, -1]), inverse)


def test_integer_motor_ablation_only_freezes_visual_changes():
    graph = load(ROOT / motion.GRAPH)
    motor = ablate(graph, "motor")
    plain = ablate(graph, "noprior")
    frozen = motion.study(ROOT)["freeze"]["policies"]
    assert len(plain.raw) == 165464 and not plain.header.has_proposal
    assert sha256_bytes(plain.raw) == frozen["no-proposal"]["config"]["graph"]
    assert sha256_bytes(motor.raw) == frozen["motor"]["config"]["graph"]
    rng = np.random.default_rng(411)
    with NativeModel(graph) as a, NativeModel(motor) as b:
        for _ in range(10):
            z = rng.integers(-3600, 3601, 96, dtype=np.int16)
            q = rng.integers(-18000, 18001, 50, dtype=np.int16)
            y, x = a.rollout(z, q), b.rollout(z, q)
            np.testing.assert_array_equal(x[:, -2:], y[:, -2:])
            assert (x[:, :94] == z[None, :94]).all() and (y[1:, :94] != x[1:, :94]).any()


def test_pixel_control_handles_missing_color_and_linear_response():
    frame = np.zeros((64, 64, 3), np.uint8)
    assert centroid(frame) is None
    frame[5, 3] = [65, 105, 225]
    np.testing.assert_allclose(centroid(frame), [24, 40])
    assert PixelControl.kernel.sum() == pytest.approx(PixelControl.gain)
