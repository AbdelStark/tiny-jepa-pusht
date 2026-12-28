import copy
from dataclasses import replace

import numpy as np
import pytest
import torch

from checks.replay_training import compare_graph
from jepa_pusht.errors import StageError
from jepa_pusht.export import _Observed, calibrate, export_measured, export_student
from jepa_pusht.format import CemConfig
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel
from jepa_pusht.provenance import read_json
from jepa_pusht.records import check_scales, read_metrics
from jepa_pusht.train import LabelSet, TrainConfig, train
from tests.conftest import TINY, random_images, random_student
from tests.test_train import write_labels


@pytest.fixture
def labels(simulated_data, tmp_path):
    write_labels(simulated_data, tmp_path)
    return LabelSet(simulated_data, tmp_path)


def test_calibration_global_pairing_and_floor():
    model = random_student().eval()
    model.fuse_batchnorm()
    model.set_bits(8)
    images = random_images(69)
    blocks = np.random.default_rng(42).standard_normal((69, 5, 10), dtype=np.float32)
    peaks = calibrate(model, images, blocks)
    other = calibrate(model, images, blocks, batch=11)
    assert peaks == pytest.approx(other, abs=1e-5, rel=1e-5)
    assert peaks["latent"] >= max(32767 / 8192 / 1.25, peaks["pred.fc2"], peaks["pred.add"])
    with torch.inference_mode():
        z = model.encode(torch.from_numpy(images))
        p = model.propose(z, z.roll(1, 0))
    assert peaks["prop.fc1"] == pytest.approx(float(p.abs().max()), abs=1e-5)
    for bad in (blocks[1:], blocks[:, :4], blocks.astype(float), blocks * np.nan):
        with pytest.raises(StageError, match="E_INPUT"):
            calibrate(model, images, bad)


@pytest.mark.parametrize("bits,proposal", [(4, 0), (8, 16)])
def test_integer_scale_evidence(labels, bits, proposal):
    student = random_student(config=replace(TINY, prop_hidden=proposal)).train()
    before = copy.deepcopy(student.state_dict())
    file, scales = export_measured(student, labels, bits, CemConfig(4, 4, 0), smoke=True)
    assert student.training and all(
        torch.equal(v, before[k]) for k, v in student.state_dict().items()
    )
    check_scales(scales, file, labels.archives, canonical=False)
    assert scales["windows"] == len(labels.train_starts)
    assert scales["layers"]["pred.add"]["values"] == len(labels.train_starts) * 5 * 3 * 24
    for field in ("values", "clipped", "weight", "input", "output"):
        edited = copy.deepcopy(scales)
        edited["layers"]["enc.conv0"][field] = [] if field == "weight" else -1
        with pytest.raises(StageError):
            check_scales(edited, file, labels.archives, canonical=False)
    if proposal:
        observed = _Observed(file, scales["layers"])
        values = np.array([-60000, -32768, -32767, 32767, 32768, 60000])
        for name, lo in (("pred.add", -32768), ("prop.fc1", -32767)):
            observed._saturate(name, values)
            assert scales["layers"][name]["clipped"] == sum(
                not lo <= int(v) <= 32767 for v in values
            )
    labels.image[labels.dev_frames] = 255
    assert export_measured(student, labels, bits, CemConfig(4, 4, 0), smoke=True)[0].raw == file.raw


def test_overflow_rejected_before_narrowing():
    student = random_student()
    kw = dict(
        bits=8,
        images=random_images(2),
        blocks=np.zeros((2, 5, 10), np.float32),
        action_mean=np.zeros(2),
        action_std=np.ones(2),
    )
    for std in (1e-12, 1e99, 8193.0, np.inf):
        with pytest.raises(StageError, match="E_NUMERIC"):
            export_student(student, **(kw | {"action_std": np.full(2, std)}))
    with torch.no_grad():
        student.convs[0].weight.fill_(0.0)
        student.convs[0].bias.fill_(10.0)
    with pytest.raises(StageError, match="E_NUMERIC"):
        export_student(student, **kw)


def test_miniature_receipt_replay_and_metric_rejection(labels, tmp_path):
    cfg = TrainConfig("small", student=TINY, steps=30, qat_steps=6, batch_windows=8, extra_frames=8)
    run = tmp_path / "small"
    student = train(cfg, labels, run, log_every=10, eval_every=30)
    receipt = read_json(run / "manifest.json")
    settings = read_json(run / "settings.json")["values"]
    path = run / "metrics.jsonl"
    result = read_metrics(path, receipt, settings)
    assert result["windows"] == len(labels.dev_starts)
    raw = path.read_bytes()
    for change in (
        raw[:-1],
        raw + raw,
        raw.replace(b'"count":10', b'"count":1', 1),
        raw.replace(b'"phase":"qat"', b'"phase":"float"'),
    ):
        path.write_bytes(change)
        with pytest.raises(StageError):
            read_metrics(path, receipt, settings)
    path.write_bytes(raw)
    file, scales = export_measured(student, labels, cfg.bits, CemConfig(12, 4, 2), smoke=True)
    check_scales(scales, file, labels.archives, canonical=False)
    errors = compare_graph(labels, student.eval(), file, scales["latent_scale"])
    assert set(errors) == {"encoder", "rollout", "last_step", "proposal"}
    assert all(0 <= value < 0.01 for value in errors.values())
    a, b = labels.image[labels.dev_starts[:2]]
    model = IntegerModel(file)
    expected = model.plan(a, b, 0)
    with NativeModel(file) as native:
        actual, env = native.plan(a, b, 0)
    for field in ("actions", "imagined", "goal"):
        np.testing.assert_array_equal(getattr(expected, field), getattr(actual, field))
    assert actual.cost == expected.cost and actual.hash == expected.hash
    np.testing.assert_array_equal(env, model.to_env_action(expected.actions))
