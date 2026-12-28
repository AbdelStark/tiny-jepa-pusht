import pytest

torch = pytest.importorskip("torch")

from jepa_pusht.data import synthetic_windows
from jepa_pusht.distill import distill_student
from jepa_pusht.export import export_student
from jepa_pusht.format import load_jepa
from jepa_pusht.qat import qat_finetune
from jepa_pusht.student import StudentConfig, StudentWorldModel, count_parameters


def test_student_forward_shapes() -> None:
    student = StudentWorldModel(StudentConfig(latent_dim=16))
    image = torch.rand(2, 3, 64, 64)
    action = torch.zeros(2, 10)
    out = student(image, action, image)
    assert out["z"].shape == (2, 16)
    assert out["pred"].shape == (2, 16)
    assert out["teacher_hat"].shape == (2, 192)
    assert count_parameters(student) < 200_000


def test_synthetic_distill_qat_export(tmp_path) -> None:
    windows = synthetic_windows(n=16, seed=0)
    student = StudentWorldModel(StudentConfig(latent_dim=16, use_proposal=True))
    history = distill_student(student, windows, None, epochs=1, batch_size=8, device="cpu")
    assert history[0]["loss"] >= 0.0
    qat_finetune(student, windows, bits=8, epochs=1, batch_size=8, device="cpu")
    path = tmp_path / "student.jepa"
    blob = export_student(student, path, bits=8, images=windows["obs"][:4], smoke=True)
    model = load_jepa(str(path))
    assert len(blob) == path.stat().st_size
    assert model.header.latent_dim == 16
    assert "pred.fc2.w" in model.tensors
