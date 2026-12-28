from pathlib import Path

from jepa_pusht.env import TinyPushT
from jepa_pusht.eval import evaluate_integer_model, evaluate_teacher_baseline
from jepa_pusht.smoke import export_smoke


def test_tiny_pusht_reset_and_step() -> None:
    env = TinyPushT(seed=0)
    obs = env.reset(seed=1)
    assert obs["pixels"].shape == (64, 64, 3)
    nxt = env.step([0.2, -0.1])
    assert nxt["pixels"].shape == (64, 64, 3)


def test_integer_eval_marks_official_pending(tmp_path: Path) -> None:
    model = tmp_path / "smoke.jepa"
    export_smoke(str(model))
    report = evaluate_integer_model(str(model), episodes=1, budget=5)
    assert report["pending_official_eval"] is True
    assert report["metrics"]["n"] == 1.0
    assert "success_rate" in report["metrics"]


def test_teacher_baseline_does_not_invent_score(tmp_path: Path) -> None:
    out = tmp_path / "teacher.json"
    report = evaluate_teacher_baseline(None, str(out))
    assert report["measured_success_rate"] is None
    assert report["status"] == "pending_gpu_run"
    assert report["published_success_rate"] == 0.96
