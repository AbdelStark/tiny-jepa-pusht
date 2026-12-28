"""Exercise the pinned waiting loop, queue lifetime and paired task identity."""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from jepa_pusht import evaluate as ev
from jepa_pusht.data import Episodes
from jepa_pusht.errors import StageError
from jepa_pusht.metrics import (
    ResultRecord,
    bits,
    by_demo,
    paired,
    summarize,
    timings,
    wilson_interval,
)
from jepa_pusht.provenance import digest
from jepa_pusht.results import check_timings, policy_record, summary_check
from tests.conftest import export_random


@pytest.fixture
def one(simulated_data):
    return simulated_data.split_episodes("train", 1, seed=3)


def test_render_and_reset(simulated_data, one, monkeypatch):
    dataset = ev.RenderedDataset(simulated_data)
    try:
        row = dataset.load_chunk(one.episode, one.start, one.start + 26)[0]
        assert row["pixels"].numpy().shape == (2, 3, 224, 224)
        assert row["pixels"].numpy().dtype == np.uint8
        assert row["state"].shape == (26, 7) and row["state"].dtype == np.float64
        assert row["action"].shape == (26, 2) and row["action"].dtype == np.float32
        assert "seed" not in row
        np.testing.assert_array_equal(row["proprio"], row["state"][:, [0, 1, 5, 6]])
        with pytest.raises(StageError, match="E_EVAL"):
            dataset.load_chunk(one.episode, one.start, one.start + 25)
    finally:
        dataset.env.close()
    world = ev._world(2)
    seen = []
    reset = world.envs.reset

    def record(*, seed, options):
        seen.append(seed)
        return reset(seed=seed, options=options)

    monkeypatch.setattr(world.envs, "reset", record)
    try:
        world.reset()
        world.reset(seed=[34, 67])
    finally:
        world.close()
    assert seen == [[42, 42], [34, 67]]
    assert all(type(v) is int for v in seen[0])


def test_simulator_tolerances():
    from stable_worldmodel.envs.pusht.env import PushT

    goal = np.zeros(7)

    def succeeds(*pose):
        return bool(PushT.eval_state(None, goal, np.array([*pose, 100, -200]))[0])

    assert not succeeds(0, 0, 12, 16, 0)
    assert not succeeds(0, 0, 0, 0, np.pi / 9)
    assert succeeds(0, 0, 11.99, 16, 2 * np.pi - 0.01)


@pytest.mark.parametrize(
    "win,steps,outcomes", [(0, 50, "0"), (1, 1, "1"), (50, 50, "1"), (51, 50, "0")]
)
def test_wait_mode_counts_post_step_terminals(
    simulated_data, one, monkeypatch, win, steps, outcomes
):
    from stable_worldmodel.envs.pusht.env import PushT

    original = PushT.step
    calls = []

    def step(self, action):
        observation, reward, _, truncated, info = original(self, action)
        calls.append(action)
        return observation, reward, len(calls) == win, truncated, info

    monkeypatch.setattr(PushT, "step", step)

    class Inspect(ev.ConstantPolicy):
        goal = None

        def get_action(self, info, **kwargs):
            if self.goal is None:
                self.goal = info["goal"].copy()
            np.testing.assert_array_equal(self.goal, info["goal"])
            return super().get_action(info)

    row = ev.evaluate(Inspect(), simulated_data, one)
    assert row["outcomes"] == outcomes and len(calls) == steps


@pytest.mark.parametrize("error", ["hooks", "raise", "incomplete", "number", "nonfinite"])
def test_failed_world_drains_resources(simulated_data, one, monkeypatch, error):
    world = ev._world(1)
    monkeypatch.setattr(ev, "_world", lambda n: world)
    closed = []
    close = world.close

    def finish():
        close()
        closed.append("world")

    monkeypatch.setattr(world, "close", finish)

    class Bad(ev.ConstantPolicy):
        def close(self):
            closed.append("policy")

        def get_action(self, info, **kwargs):
            if error == "raise":
                raise ValueError("private")
            return np.array([[np.inf, 0]], np.float32)

    if error == "hooks":
        monkeypatch.setattr(world.envs.envs[0].unwrapped, "_set_goal_state", None)
    if error in ("number", "incomplete"):
        monkeypatch.setattr(
            world, "evaluate", lambda **kw: {"episode_successes": [1] if error == "number" else []}
        )
    with pytest.raises(StageError, match="E_EVAL") as caught:
        ev.evaluate(Bad(), simulated_data, one)
    assert "private" not in str(caught.value)
    assert closed == ["world", "policy"]


def test_cleanup_failure_cannot_mask_an_incomplete_evaluation(simulated_data, one, monkeypatch):
    world = ev._world(1)
    monkeypatch.setattr(ev, "_world", lambda _: world)
    monkeypatch.setattr(world, "evaluate", lambda **kw: {"episode_successes": []})

    class BrokenClose(ev.ConstantPolicy):
        def close(self):
            raise OSError("private")

    with pytest.raises(StageError, match="outcomes") as caught:
        ev.evaluate(BrokenClose(), simulated_data, one)
    assert caught.value.__notes__ == ["Cleanup also failed (E_IO)"]


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, -1, 0),
        (0, 0, 1000, 0),
        (0, 2**32, 0, 0),
        (0, 0, 0, 256),
        (2**24, 0, 0, 0),
        (False, 0, 0, 0),
    ],
)
def test_bad_seed(args):
    with pytest.raises(StageError, match="E_INPUT"):
        ev.task_seed(*args)


def test_unordered_futures_dead_slots_and_partial_queue(monkeypatch):
    _, file = export_random()
    episodes = Episodes("x", np.array([3, 5, 7]), np.array([4, 8, 2]))
    policy = ev.StudentPolicy(file, episodes, execute_blocks=1)
    policy.set_env(SimpleNamespace(num_envs=3))
    calls = []

    def plan(obs, goal, seed, cem):
        calls.append(seed)
        if seed == policy.seeds[0]:
            time.sleep(0.02)
        return None, np.ones((25, 2)) * ((seed >> 8) & 255)

    monkeypatch.setattr(policy.model, "plan", plan)
    frames = np.zeros((3, 1, 64, 64, 3), np.uint8)
    info = {"pixels": frames, "goal": frames, "terminated": np.array([False, True, False])}
    try:
        for i in range(6):
            if i == 1:
                info["terminated"][:] = [False, False, True]
            actions = policy.get_action(info)
            assert actions.dtype == np.float32
            assert actions[0, 0] == (3004 & 255)
            assert actions[1, 0] == ((5008 & 255) if i else 0)
        assert policy.replans == [2, 1, 1]
        assert sorted(calls) == sorted([*policy.seeds, ev.task_seed(42, 3, 4, 1)])
        assert policy.seeds[1] == (42 << 40) ^ (5008 << 8)
    finally:
        policy.close()
    with pytest.raises(StageError, match="E_CLOSED"):
        policy.model.encode(frames[0, 0])


def test_worker_failure_always_closes(simulated_data, one, monkeypatch):
    _, file = export_random()
    policy = ev.StudentPolicy(file, one)

    def fail(*args):
        raise RuntimeError("planning failed")

    monkeypatch.setattr(policy.model, "plan", fail)
    with pytest.raises(StageError, match="E_EVAL"):
        ev.evaluate(policy, simulated_data, one)
    with pytest.raises(RuntimeError, match="shutdown"):
        policy.pool.submit(lambda: None)
    with pytest.raises(StageError, match="E_CLOSED"):
        policy.model.encode(np.zeros((64, 64, 3), np.uint8))


def test_reorder_same_plan_sequence(simulated_data, monkeypatch):
    _, file = export_random()
    tasks = simulated_data.split_episodes("dev", 4)
    seen = {}

    def replay(episodes, workers):
        policy = ev.StudentPolicy(file, episodes, workers=workers)
        inner = policy.model.plan

        def record(a, b, seed, cem):
            plan, controls = inner(a, b, seed, cem)
            assert seen.setdefault(seed, plan.hash) == plan.hash
            return plan, controls

        monkeypatch.setattr(policy.model, "plan", record)
        return ev.evaluate(policy, simulated_data, episodes)

    a = replay(tasks, 1)
    before = seen.copy()
    b = replay(Episodes(tasks.name, tasks.episode[::-1], tasks.start[::-1]), 4)
    assert a["outcomes"] == b["outcomes"][::-1] and before == seen


def sample(text, pairs=None):
    n = len(text)
    if pairs is None:
        pairs = [[i, 0] for i in range(n)]
    outcomes = bits(text, n)
    ids = [i % 2 for i in range(n)]
    return ResultRecord(
        dict(
            protocol="pusht-rendered-v1",
            tasks="test",
            pairs_sha256=digest(pairs),
            split_sha256="b" * 64,
            outcomes=text,
            by_demo=by_demo(ids, outcomes),
            **summarize(outcomes),
        ),
        pairs,
    )


def test_descriptive_counts_and_boundaries():
    a = sample("11111111")
    b = sample("00000000")
    assert a["by_demo"] == [{"demo": i, "n": 4, "successes": 4} for i in (0, 1)]
    assert paired(a, b) == {"only_a": 8, "only_b": 0, "p_exact": 2 / 256}
    assert paired(a, a)["p_exact"] == 1
    assert wilson_interval(28, 500)[0] < 0.04 < wilson_interval(29, 500)[0]
    assert wilson_interval(0, 500)[0] == pytest.approx(0)
    assert wilson_interval(500, 500)[1] == pytest.approx(1)
    for args in ((1, 0), (True, 1), (-1, 500), (501, 500)):
        with pytest.raises(StageError):
            wilson_interval(*args)


def test_reject_unpaired_rows():
    a = sample("0100")
    for field, value in (
        ("outcomes", "0102"),
        ("protocol", "v2"),
        ("n", 3),
        ("split_sha256", "c" * 64),
        ("pairs_sha256", "04a7a2f97c5ead558afa2e9b5123e17605156bba40b1112e9ee623d08a1c5c58"),
    ):
        b = sample("0100")
        b[field] = value
        with pytest.raises(StageError, match="E_EVAL"):
            paired(a, b)
    for pairs in (a.pairs[::-1], [[1, 2]] * 4):
        b = sample("1001", pairs)
        with pytest.raises(StageError, match="E_EVAL"):
            paired(a, b)
        b["pairs_sha256"] = a["pairs_sha256"]
        with pytest.raises(StageError, match="E_EVAL"):
            paired(a, b)
    duplicate = sample("0000", [[0, 0]] * 4)
    with pytest.raises(StageError, match="E_EVAL"):
        paired(duplicate, duplicate)


@pytest.mark.parametrize(
    "field,value",
    [
        ("outcomes", "0102"),
        ("successes", 2),
        ("by_demo", []),
        ("success_rate", 25.0),
        ("wilson_95", [0.01, 0.68]),
    ],
)
def test_count_recomputation(field, value):
    a = sample("0100")
    summary_check(a, [0, 1, 0, 1])
    a[field] = value
    with pytest.raises(StageError):
        summary_check(a, [0, 1, 0, 1])


@pytest.mark.parametrize("system", ["teacher", "no-op", "student"])
def test_timing_units(system):
    a = sample("0111")
    a.update(policy=policy_record(system), wall_seconds=1.0, plans=None)
    if system == "teacher":
        a["plans"] = timings("batch", [4, 1], [9.0, 6.0])
        assert a["plans"]["p50_ms"] == 7.5 and a["plans"]["p95_ms"] == 9.0
    if system == "student":
        a["plans"] = timings("plan", [1] * 5, [0.0, 1.0, 2.0, 3.0, 5.0])
    check_timings(a)
    if system == "no-op":
        a["plans"] = timings("plan", [1], [1.0])
    else:
        a["plans"]["sizes"][0] = 2
    with pytest.raises(StageError):
        check_timings(a)
