import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from jepa_pusht.data import ExpertData
from jepa_pusht.errors import StageError
from jepa_pusht.export import export_student, latent_scale
from jepa_pusht.integer import IntegerModel
from jepa_pusht.labels import plan_shards, row_plan, write_shard
from jepa_pusht.provenance import read_json, ref
from jepa_pusht.quant import fake_quant, fixed_multipliers, quantize_weight, weight_scale
from jepa_pusht.render import make_env, render_state, to_student
from jepa_pusht.student import load_checkpoint
from jepa_pusht.train import LabelSet, Projection, TrainConfig, batch_loss, rate, train, validate
from tests.conftest import TINY, random_images, random_student


def write_labels(data: ExpertData, path) -> None:
    env = make_env()
    episodes, steps = row_plan(data, plan_shards(data)[0])
    rows = data.offset[episodes] + steps
    try:
        images = np.stack([to_student(render_state(env, s)) for s in data.state[rows]])
    finally:
        env.close()
    mixing = np.random.default_rng(0).normal(size=(7, 192))
    latent = np.tanh((data.state[rows] / 256 - 1) @ mixing)
    write_shard(data, path, 0, "0" * 40, images, latent, episodes, steps)


def test_batchnorm_fusion_preserves_the_function():
    student, images = random_student(), torch.from_numpy(random_images(4))
    before = student.encode(images)
    student.fuse_batchnorm()
    torch.testing.assert_close(student.encode(images), before, atol=1e-4, rtol=1e-4)


def test_training_and_export_quantize_identically():
    weight = torch.randn(6, 40)
    for bits in (4, 8):
        q, scale = quantize_weight(weight, bits)
        np.testing.assert_allclose(fake_quant(weight, bits), q * scale[:, None], atol=1e-5, rtol=0)


def test_pipeline_from_labels_to_integer_file(simulated_data, tmp_path):
    write_labels(simulated_data, tmp_path)
    labels = LabelSet(simulated_data, tmp_path)
    assert not np.intersect1d(labels.train_frames, labels.dev_frames).size
    config = TrainConfig("t", student=TINY, steps=30, qat_steps=6, batch_windows=8, extra_frames=8)
    student = train(config, labels, tmp_path / "run", log_every=10, eval_every=30)

    records = [json.loads(line) for line in open(tmp_path / "run/metrics.jsonl")]
    assert records[2]["enc"] < records[0]["enc"], "encoder loss should fall"
    assert records[-1]["dev"]["dyn_5"] >= 0

    loaded, extra = load_checkpoint(tmp_path / "run/final.pt")
    assert extra["bits"] == 8
    floating, metadata = load_checkpoint(tmp_path / "run/float.pt")
    assert not metadata["fused"] and metadata["bits"] == 0 and not floating.training
    projection = Projection.load(
        tmp_path / "run/projection.npz",
        ref(tmp_path / "run/projection.npz", "projection.npz"),
        TINY.latent_dim,
    )
    assert validate(loaded, labels, projection.targets(labels.latent)) == records[-1]["dev"]
    images = labels.image[labels.train_starts[:16]]
    torch.testing.assert_close(
        loaded.encode(torch.from_numpy(images)), student.eval().encode(torch.from_numpy(images)),
        atol=0, rtol=0,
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


@pytest.fixture
def labels(simulated_data, tmp_path):
    write_labels(simulated_data, tmp_path)
    return LabelSet(simulated_data, tmp_path)


def test_release_config_and_rejections(tmp_path):
    source = Path(__file__).parents[1] / "configs/z96_int8.toml"
    config = TrainConfig.load(source)
    assert config == TrainConfig("z96_int8", steps=16000, qat_steps=1500)
    assert TrainConfig.from_dict(config.to_dict()) == config
    edits = [
        "unexpected = 42",
        "bits = true",
        "seed = 1.0",
        "steps = 0",
        "target = 'other'",
        "lr = nan",
        "lr = 2",
        "qat_lr = inf",
        "sigreg_weight = 0.1",
        "batch_windows = 0",
        "init_from = '../float.pt'",
        "weight_decay = -1.0",
        "[student]\npred_hidden = 513",
        "[student]\nchannels = [16,8,8,0]",
        "[student]\nchannels = [1,2,3,true]",
    ]
    path = tmp_path / "t.toml"
    for edit in edits:
        path.write_text("name = 't'\n" + edit)
        with pytest.raises(StageError, match="E_CONFIG"):
            TrainConfig.load(path)


def test_windows_actions_and_split(simulated_data, labels):
    ep = labels.episode
    for indices in (labels.train_starts, labels.dev_starts):
        for start in indices:
            steps = labels.step[start : start + 6]
            assert np.all(ep[start : start + 6] == ep[start])
            np.testing.assert_array_equal(np.diff(steps), np.full(5, 5))
            row = simulated_data.offset[ep[start]] + steps[0]
            actions = simulated_data.action[row : row + 25]
            expected = ((actions - labels.action_mean) / labels.action_std).astype(np.float32)
            np.testing.assert_array_equal(
                labels.blocks_for(np.array([start])), expected.reshape(1, 5, 10)
            )
    for bad in (-1, len(ep) - 1, len(ep), np.flatnonzero(~labels.valid)[0]):
        with pytest.raises(StageError, match="E_DATA"):
            labels.blocks_for(np.array([bad]))


def test_projection_orientation_and_no_dev_influence(labels):
    normal = labels.fit_projection(4)
    labels.latent[labels.dev_frames] = 1e8
    for a, b in zip(normal, labels.fit_projection(4), strict=True):
        np.testing.assert_array_equal(a, b)
    labels.latent.fill(0)
    with pytest.raises(StageError, match="E_NUMERIC"):
        labels.fit_projection(4)
    labels.latent[labels.train_frames[:4], :2] = [[2, 0], [-2, 0], [0, 1], [0, -1]]
    diagonal = labels.fit_projection(2)
    np.testing.assert_array_equal(diagonal.basis[:2], np.eye(2))
    assert diagonal.explained == 1
    with pytest.raises(StageError, match="E_NUMERIC"):
        diagonal._replace(basis=-diagonal.basis).check(2)
    labels.latent[labels.train_frames[:2], 0] /= 2
    tied = labels.fit_projection(2)
    np.testing.assert_allclose(tied.basis.T @ tied.basis, np.eye(2), atol=1e-5)


def test_schedule_and_gradient_isolation(labels):
    assert rate(1.0, 0, 16000) == 1 / 500
    assert rate(1.0, 499, 16000) == pytest.approx(0.5 * (1 + np.cos(np.pi * 499 / 16000)))
    assert rate(1.0, 15999, 16000) == pytest.approx(0.5 * (1 + np.cos(np.pi * 15999 / 16000)))
    model = random_student().train()
    target = labels.fit_projection(24).targets(labels.latent)
    losses = batch_loss(
        model,
        TrainConfig("s", student=TINY, batch_windows=6, extra_frames=5),
        labels,
        target,
        np.random.default_rng(1),
    )
    losses["prop"].backward()
    assert model.fc.weight.grad is None and model.pred[0].weight.grad is None
    assert model.prop[0].weight.grad.abs().sum() > 0


def test_validation_is_global_and_mode_preserving(labels):
    model = random_student(config=replace(TINY, prop_hidden=0)).train()
    saved = [v.clone() for v in model.buffers()]
    target = labels.fit_projection(24).targets(labels.latent)
    labels.dev_starts = np.tile(labels.dev_starts, 4)
    result = validate(model, labels, target)
    assert result["prop"] is None and result["windows"] > 64 and model.training
    assert all(torch.equal(x, y) for x, y in zip(saved, model.buffers(), strict=True))
    y = target[labels.dev_starts[:, None] + np.arange(6)].astype(float)
    expected = np.mean((y[:, 0] - y[:, 5]) ** 2) / np.mean((y - y.mean((0, 1))) ** 2)
    assert result["copy_5"] == pytest.approx(expected, abs=1e-12)
    with pytest.raises(StageError, match="E_NUMERIC"):
        validate(model, labels, np.zeros_like(target))
    assert model.training


def test_intervals_warm_start_and_tamper(labels, tmp_path):
    cfg = TrainConfig(
        "normal", student=TINY, steps=17, qat_steps=2, batch_windows=3, extra_frames=2
    )
    out = tmp_path / cfg.name
    train(cfg, labels, out, log_every=10, eval_every=12)
    records = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert [(r["step"], r["count"], r["dev"] is not None) for r in records] == [
        (10, 10, False),
        (12, 2, True),
        (17, 5, True),
        (2, 2, True),
    ]
    cfg2 = replace(cfg, init_from="normal/float.pt", name="warm")
    train(cfg2, labels, tmp_path / "warm")
    assert not (tmp_path / "warm/float.pt").exists()
    with pytest.raises(StageError, match="E_CHECKPOINT"):
        train(replace(cfg2, seed=5), labels, tmp_path / "wrong")
    with pytest.raises(StageError, match="E_BUSY"):
        train(cfg, labels, out)
    run = read_json(out / "manifest.json")
    path = out / "final.pt"
    payload = torch.load(path, weights_only=True)
    for problem in ("shape", "key", "dtype", "nan", "bits", "basis"):
        data = payload | {"state": payload["state"].copy()}
        key = "fc.weight"
        if problem == "shape":
            data["state"][key] = data["state"][key][:-1]
        elif problem == "key":
            del data["state"][key]
        elif problem == "dtype":
            data["state"][key] = data["state"][key].half()
        elif problem == "nan":
            data["state"][key] = data["state"][key] * torch.nan
        elif problem == "bits":
            data["bits"] = 0
        else:
            data["projection_sha256"] = "0" * 64
        torch.save(data, path)
        with pytest.raises(StageError, match="E_INTEGRITY"):
            load_checkpoint(path)
        edited = [
            ref(path, r["path"]) if r["path"].endswith("final.pt") else r for r in run["outputs"]
        ]
        with pytest.raises(StageError, match="E_CHECKPOINT"):
            load_checkpoint(path, run=run | {"outputs": edited})


def test_bad_gradient_never_advances_optimizer(labels, tmp_path, monkeypatch):
    from jepa_pusht import train as module

    cfg = TrainConfig("fail", student=TINY, steps=1, qat_steps=0, batch_windows=2, extra_frames=0)

    def poison(*args):
        parts = batch_loss(*args)
        args[0].fc.weight.register_hook(lambda grad: grad * torch.nan)
        return parts

    monkeypatch.setattr(module, "batch_loss", poison)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: pytest.fail("optimizer advanced"))
    with pytest.raises(StageError, match="E_NUMERIC"):
        train(cfg, labels, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_quantization_edges_and_fusion():
    for bits, limit in ((4, 7), (8, 127)):
        # Repeated peaks make the unit scale optimal even on the int4 clipping grid.
        w = torch.tensor([[0.0] * 10, [0.5, -1.5] + [float(limit)] * 8], requires_grad=True)
        q, scale = quantize_weight(w, bits)
        assert np.all(q[0] == 0) and scale[0] == pytest.approx(
            (0.4 if bits == 4 else 1.0) * 1e-8 / limit, rel=1e-6
        )
        assert scale[1] == 1.0
        np.testing.assert_array_equal(q[1, :3], [0, -2, limit])
        fake_quant(w, bits).sum().backward()
        torch.testing.assert_close(w.grad, torch.ones_like(w))
    with pytest.raises(StageError, match="E_NUMERIC"):
        weight_scale(torch.full((2, 2), torch.nan), 8)
    for invalid in ([0.0], [1e-40], [1.0, 1e-40], [float(1 << 24)], [np.inf], [np.nan]):
        with pytest.raises(StageError, match="E_NUMERIC"):
            fixed_multipliers(np.array(invalid))
    m = random_student()
    m.fuse_batchnorm()
    weights = m.convs[0].weight.detach().clone()
    m.fuse_batchnorm()
    torch.testing.assert_close(m.convs[0].weight, weights, atol=0, rtol=0)
    m = random_student().train()
    with pytest.raises(StageError, match="E_CONFIG"):
        m.fuse_batchnorm()
    m.eval().norms[2].running_var.fill_(-1)
    with pytest.raises(StageError, match="E_NUMERIC"):
        m.fuse_batchnorm()
    assert isinstance(m.norms[0], torch.nn.BatchNorm2d)
