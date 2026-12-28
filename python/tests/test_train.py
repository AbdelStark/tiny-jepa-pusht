import json

import numpy as np
import torch

from jepa_pusht.data import ExpertData
from jepa_pusht.export import export_student, latent_scale
from jepa_pusht.integer import IntegerModel
from jepa_pusht.quant import fake_quant, quantize_weight
from jepa_pusht.render import make_env, render_state, to_student
from jepa_pusht.student import load_checkpoint
from jepa_pusht.train import LabelSet, TrainConfig, train
from tests.conftest import TINY, random_images, random_student


def write_labels(data: ExpertData, path) -> None:
    env = make_env()
    episodes = np.concatenate([data.episodes_in("train"), data.episodes_in("dev")])
    steps = np.arange(0, 59, 5)
    rows = (data.offset[episodes][:, None] + steps).ravel()
    images = np.stack([to_student(render_state(env, s)) for s in data.state[rows]])
    mixing = np.random.default_rng(0).normal(size=(7, 192))
    latent = np.tanh((data.state[rows] / 256 - 1) @ mixing)
    np.savez(path / "expert-000.npz", image=images, latent=latent.astype(np.float16),
             episode=np.repeat(episodes, len(steps)), step=np.tile(steps, len(episodes)))  # fmt: skip


def test_batchnorm_fusion_preserves_the_function():
    student, images = random_student(), torch.from_numpy(random_images(4))
    before = student.encode(images)
    student.fuse_batchnorm()
    torch.testing.assert_close(student.encode(images), before, atol=1e-4, rtol=1e-4)


def test_training_and_export_quantize_identically():
    weight = torch.randn(6, 40)
    for bits in (4, 8):
        q, scale = quantize_weight(weight, bits)
        np.testing.assert_allclose(fake_quant(weight, bits), q * scale[:, None], atol=1e-5)


def test_pipeline_from_labels_to_integer_file(simulated_data, tmp_path):
    write_labels(simulated_data, tmp_path)
    labels = LabelSet(simulated_data, tmp_path)
    assert not np.intersect1d(labels.train_frames, labels.dev_frames).size
    config = TrainConfig("t", student=TINY, steps=30, qat_steps=6, batch_windows=8, extra_frames=8)
    student = train(config, labels, tmp_path / "run", log_every=10, eval_every=30)

    records = [json.loads(line) for line in open(tmp_path / "run/metrics.jsonl")]
    assert records[2]["enc"] < records[0]["enc"], "encoder loss should fall"
    assert "dev_dyn_5" in records[-1]

    loaded, extra = load_checkpoint(tmp_path / "run/final.pt")
    assert extra["bits"] == 8
    images = labels.image[labels.train_starts[:16]]
    torch.testing.assert_close(
        loaded.encode(torch.from_numpy(images)), student.eval().encode(torch.from_numpy(images)),
        atol=2e-2, rtol=2e-2,
    )  # fmt: skip
    file = export_student(
        loaded, bits=8, images=images, blocks=labels.blocks_for(labels.train_starts[:16]),
        action_mean=labels.action_mean, action_std=labels.action_std,
    )  # fmt: skip
    z = loaded.encode(torch.from_numpy(images[:1])).detach().numpy()[0]
    q = IntegerModel(file).encode(images[0]) * latent_scale(file)
    np.testing.assert_allclose(q, z, atol=0.02 * np.abs(z).max())


def test_self_supervised_target_trains(simulated_data, tmp_path):
    write_labels(simulated_data, tmp_path)
    labels = LabelSet(simulated_data, tmp_path)
    config = TrainConfig("s", student=TINY, target="self", steps=6, qat_steps=2, batch_windows=8)
    train(config, labels, tmp_path / "run", log_every=6, eval_every=6)
