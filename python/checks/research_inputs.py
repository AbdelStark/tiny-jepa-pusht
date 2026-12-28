"""Opt-in fingerprint and real teacher checks. Run after make data."""

import argparse
from pathlib import Path

import numpy as np
import torch

from jepa_pusht.data import TASK_DIGESTS, ExpertData
from jepa_pusht.labels import plan_shards, read_shard, row_plan
from jepa_pusht.provenance import digest
from jepa_pusht.render import make_env, render_state
from jepa_pusht.teacher import encode_frames, load_teacher


def check(work: Path, check_shards: bool) -> None:
    data = ExpertData(work / "expert")
    data.verify_records(work)
    assert [len(data.episodes_in(s)) for s in ("train", "dev", "test")] == [15857, 909, 1919]
    assert [len(g) for g in (data.train_demos, data.dev_demos, data.test_demos)] == [157, 9, 19]
    assert sum(data.length[data.episodes_in("train")] - 1) == 1965258
    np.testing.assert_array_equal(
        np.rint(np.array(data.action_stats()) * 65536), [[-490, 466], [13730, 13601]]
    )
    for group, fingerprint in TASK_DIGESTS.items():
        tasks, ordered, demos = data.selection(group)
        assert ordered["pairs_sha256"] == fingerprint
        if group == "official":
            assert np.isin(demos["ids"], data.train_demos).sum() == 44
        else:
            assert not np.isin(demos["ids"], data.train_demos).any()
            assert len(set(demos["ids"])) == (19 if group == "test" else 9)
            ep, steps = data._valid_rows()
            rows = np.flatnonzero(np.isin(ep, data.episodes_in(group)))
            other = np.random.default_rng(42).permutation(rows)[: len(tasks)]
            changed = digest(np.column_stack((ep[other], steps[other])).tolist())
            assert (
                changed
                == {
                    "dev": "b99c1248bb719437b455a581f2e8401abe3e90a5dc4e20793667c82b8f991e9f",
                    "test": "04a7a2f97c5ead558afa2e9b5123e17605156bba40b1112e9ee623d08a1c5c58",
                }[group]
            )
        print(group, fingerprint)
    plans = plan_shards(data)
    assert len(plans) == 66
    episodes = np.concatenate([plan[0] for plan in plans])
    assert len(episodes) == len(set(episodes)) == 15857 + 909
    assert not np.isin(data.demo[episodes], data.test_demos).any()
    prefix = np.concatenate([row_plan(data, plan)[0] for plan in plans[:36]])
    counts = np.unique(prefix, return_counts=True)[1]
    assert len(prefix) == 230545 and np.isin(data.demo[prefix], data.train_demos).sum() == 216028
    print(len(prefix), "frames", np.maximum(counts - 5, 0).sum(), "windows")
    if check_shards:
        producer = None
        for index, plan in enumerate(plans[:36]):
            header, _ = read_shard(data, work / "labels", index, plan, producer=producer)
            producer = header["producer"]
        print("verified 36 shards at", producer)
    env = make_env()
    try:
        frames = np.stack([render_state(env, state) for state in data.state[:2]])
    finally:
        env.close()
    model = load_teacher(work / "teacher")
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    buffers = [b.clone() for b in model.buffers()]
    result = encode_frames(model, frames)
    assert result.dtype == np.float32 and result.shape == (2, 192) and np.isfinite(result).all()
    assert all(torch.equal(a, b) for a, b in zip(buffers, model.buffers(), strict=True))
    print("verified teacher and unchanged buffers", result.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=Path("../work"))
    parser.add_argument("--shards", action="store_true")
    args = parser.parse_args()
    check(args.work, args.shards)
