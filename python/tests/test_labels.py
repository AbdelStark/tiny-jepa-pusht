import copy
from concurrent.futures import Future
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from jepa_pusht import labels, provenance, teacher
from jepa_pusht.data import Episodes
from jepa_pusht.errors import StageError
from jepa_pusht.provenance import ref, write_json
from jepa_pusht.render import make_env, render_state, to_student
from tests.test_train import write_labels


def test_splits_and_scaler_exclude_holdout_and_terminals(simulated_data):
    data = copy.deepcopy(simulated_data)
    data.validate_rows()
    baseline = data.action_stats()
    all_actions = data.action_stats("teacher")
    data.action[data.offset + data.length - 1] = 100
    np.testing.assert_array_equal(all_actions, data.action_stats("teacher"))
    data.action[data.offset[-1]] += 25
    np.testing.assert_array_equal(baseline, data.action_stats("train"))
    assert not np.array_equal(all_actions, data.action_stats("teacher"))
    data.action[:, 0] = 1
    with pytest.raises(StageError, match="E_NUMERIC"):
        data.action_stats()
    split = data.split_record()
    data.demo = data.demo[::-1]
    assert data.split_record() == split
    data.train_demos[-1] = data.dev_demos[0]
    with pytest.raises(StageError, match="E_DATA"):
        data.split_record()


@pytest.mark.parametrize("op", ["short", "gap", "overlap", "demo", "action", "state"])
def test_invalid_data(simulated_data, op):
    data = copy.deepcopy(simulated_data)
    if op == "short":
        data.state = data.state[:-1]
    elif op in ("gap", "overlap"):
        data.offset[1] += 1 if op == "gap" else -1
    elif op == "demo":
        data.demo[3] = -1
    elif op == "action":
        data.action[1, 0] = np.inf
    else:
        data.state[1, 0] = np.nan
    with pytest.raises(StageError, match="E_DATA"):
        data.validate_rows()


def test_selection_bounds(simulated_data):
    data = simulated_data
    pairs = data.split_episodes("test", 4 * 35)
    assert pairs.pairs()[-1] == [23, 34]
    assert data.official_episodes(24 * 35 - 1).pairs()[-1] == [23, 33]
    with pytest.raises(StageError, match="E_DATA"):
        data.split_episodes("test", 141)
    with pytest.raises(StageError, match="E_DATA"):
        Episodes("duplicate", np.array([2, 2]), np.array([3, 3])).validate(data)


def test_geometry_and_rgb(simulated_data):
    env = make_env()
    try:
        state = simulated_data.state[0]
        a = render_state(env, state)
        b = render_state(env, state)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(env.agent.position, state[:2])
        np.testing.assert_allclose(env.block.position, state[2:4], atol=1e-4)
        assert env.block.angle == state[4]
        rgb = np.full((224, 224, 3), [255, 0, 17], np.uint8)
        np.testing.assert_array_equal(to_student(rgb), np.full((64, 64, 3), [255, 0, 17], np.uint8))
        for bad in (a[..., 0], a.astype(np.float32), a.transpose(2, 0, 1)):
            with pytest.raises(StageError, match="E_INPUT"):
                to_student(bad)
        with pytest.raises(StageError, match="E_INPUT"):
            render_state(env, state[:5])
    finally:
        env.close()


def test_teacher_guardrails(tmp_path):
    frames = torch.stack(
        [
            torch.zeros((3, 224, 224), dtype=torch.uint8),
            torch.full((3, 224, 224), 255, dtype=torch.uint8),
        ]
    )
    expected = (torch.arange(2)[:, None] - torch.tensor(teacher.IMAGENET_MEAN)) / torch.tensor(
        teacher.IMAGENET_STD
    )
    torch.testing.assert_close(teacher.normalize(frames)[:, :, 0, 0], expected)
    with pytest.raises(StageError, match="E_INTEGRITY"):
        teacher.load_teacher(tmp_path)
    with pytest.raises(StageError, match="E_INPUT"):
        teacher.encode_frames(torch.nn.Identity().eval(), np.zeros((2, 3, 224, 224), np.uint8))


def test_corrupt_storage(simulated_data, tmp_path):
    data = simulated_data
    plan = labels.plan_shards(data)[0]
    ep, step = labels.row_plan(data, plan)
    image = np.zeros((len(ep), 64, 64, 3), np.uint8)
    latent = np.full((len(ep), 192), 1e5, np.float32)
    with pytest.raises(StageError, match="E_NUMERIC"):
        labels.write_shard(data, tmp_path, 0, "0" * 40, image, latent, ep, step)
    assert not list(tmp_path.iterdir())
    write_labels(data, tmp_path)
    header, arrays = labels.read_shard(data, tmp_path, 0, plan)
    path = tmp_path / "shard-000.npz"
    for mutation in ("wrong", "object", "zip", "missing", "step", "infinite"):
        bad = {k: v.copy() for k, v in arrays.items()}
        if mutation == "wrong":
            bad["episode"] = ep.astype("<u8")
        elif mutation == "object":
            bad["latent"] = np.asarray([None])
        elif mutation == "missing":
            del bad["latent"]
        elif mutation == "step":
            bad["step"][1] += 1
        elif mutation == "infinite":
            bad["latent"][1, 1] = np.inf
        (np.savez_compressed if mutation == "zip" else np.savez)(path, **bad)
        header["archive"] = ref(path, header["archive"]["path"])
        write_json(path.with_suffix(".json"), header)
        with pytest.raises(StageError, match=r"E_(DATA|LIMIT)"):
            labels.read_shard(data, tmp_path, 0, plan)


def test_standard_run_requires_resources(tmp_path, monkeypatch):
    usage = Mock(free=8 << 30)
    monkeypatch.setattr(provenance.shutil, "disk_usage", lambda _: usage)
    memory = {"SC_PHYS_PAGES": 1 << 22, "SC_PAGE_SIZE": 4096}
    monkeypatch.setattr(provenance.os, "sysconf", memory.__getitem__)
    provenance.preflight(tmp_path)
    usage.free -= 1
    with pytest.raises(StageError, match=r"E_LIMIT.*scratch"):
        provenance.preflight(tmp_path)
    usage.free += 1
    memory["SC_PHYS_PAGES"] -= 1
    with pytest.raises(StageError, match=r"E_LIMIT.*ram"):
        provenance.preflight(tmp_path)


def test_failed_renderer_cancels_pending_work(simulated_data):
    first, second = Future(), Future()
    first.set_exception(RuntimeError("private render detail"))
    pool = Mock()
    pool.submit.side_effect = [first, second]
    plan = labels.plan_shards(simulated_data)[0]
    with pytest.raises(StageError, match="E_WORKER") as error:
        next(labels._batches(simulated_data, plan, pool, 1))
    assert "private" not in str(error.value)
    assert pool.submit.call_count == 2 and second.cancelled()


def test_mismatched_render_counts_are_rejected(simulated_data, monkeypatch):
    batch = (np.zeros((2, 224, 224, 3), np.uint8), np.zeros((1, 64, 64, 3), np.uint8))
    monkeypatch.setattr(labels, "_batches", lambda *_: iter([batch]))
    with pytest.raises(StageError, match=r"E_DATA.*frames"):
        labels._infer(simulated_data, None, None, None, 1)


def test_ordered_workers_and_resume(simulated_data, tmp_path, monkeypatch):
    data = simulated_data
    plan = labels.plan_shards(data)[0]
    calls = []

    def encode(model, frames):
        calls.append(len(frames))
        return frames[:, 0, :64].reshape(len(frames), 192).astype(np.float32)

    monkeypatch.setattr(teacher, "verify_teacher", lambda _: None)
    monkeypatch.setattr(teacher, "load_teacher", lambda _: object())
    monkeypatch.setattr(teacher, "encode_frames", encode)
    monkeypatch.setattr(labels, "git_state", lambda _: ("1" * 40, False))

    def run(out: Path, workers: int):
        labels.build_labels(data, tmp_path, out, render_workers=workers)
        return labels.read_shard(data, out, 0, plan)

    out = tmp_path / "labels"
    out.mkdir()
    (out / "shard-000.npz").write_bytes(b"partial")
    header, arrays = run(out, 1)
    assert 0 < calls[-1] < 64 and sum(calls) == header["rows"]
    calls.clear()
    assert run(out, 1)[0] == header and not calls
    assert run(out, 1)[0] == header and not calls
    other = run(tmp_path / "two", 2)[1]
    for key in arrays:
        np.testing.assert_array_equal(arrays[key], other[key])
    path = out / "shard-000.json"
    for key in ("renderer", "producer", "plan_sha256", "settings_sha256"):
        write_json(path, header | {key: "a" * len(header[key])})
        with pytest.raises(StageError, match="E_INTEGRITY"):
            run(out, 1)
    path.rename(out / "shard-001.json")
    with pytest.raises(StageError, match="E_DATA"):
        run(out, 1)
