"""Bit-exactness of the Rust planner against the NumPy reference, plus the simulator port."""

import numpy as np
import pytest

from jepa_pusht.format import CemConfig
from jepa_pusht.integer import IntegerModel
from jepa_pusht.native import NativeModel, NativeSim
from jepa_pusht.student import StudentConfig
from tests.conftest import export_random, random_images


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("prop_hidden", [0, 16])
@pytest.mark.parametrize("seed", [0, 1, 2**63 + 5])
def test_plans_are_bit_identical(bits, prop_hidden, seed):
    config = StudentConfig(24, (8, 12, 16, 8), 32, prop_hidden)
    _, file = export_random(bits, seed % 7, config)
    reference, native = IntegerModel(file), NativeModel(file)
    obs, goal = random_images(2, seed % 11)
    np.testing.assert_array_equal(native.encode(obs), reference.encode(obs))
    for cem in (None, CemConfig(33, 5, 2, init_std=30_000), CemConfig(8, 2, 0)):
        a = reference.plan(obs, goal, seed, cem)
        b, env = native.plan(obs, goal, seed, cem)
        assert (a.hash, a.cost) == (b.hash, b.cost)
        np.testing.assert_array_equal(a.imagined, b.imagined)
        np.testing.assert_array_equal(a.goal, b.goal)
        np.testing.assert_array_equal(reference.to_env_action(a.actions), env)


def test_corrupt_files_are_rejected_not_crashed_on():
    from dataclasses import replace

    _, file = export_random()
    rng = np.random.default_rng(0)
    for _ in range(200):
        raw = bytearray(file.raw)
        raw[rng.integers(len(raw))] ^= int(rng.integers(1, 256))
        with pytest.raises(ValueError):
            NativeModel(replace(file, raw=bytes(raw[: rng.integers(1, len(raw) + 1)])))


def test_simulator_matches_pymunk(simulated_data):
    from jepa_pusht.render import make_env

    env, sim, data = make_env(), NativeSim(), simulated_data
    errors, moved = [], 0
    for episode in range(12):
        at = data.offset[episode] + 5
        start = data.state[at].astype(np.float64)
        env.reset(seed=0)
        env._set_state(start)
        env._set_goal_state(start)
        sim.set_state(start)
        for t in range(25):
            action = data.action[at + t].astype(np.float64)
            env.step(action)
            sim.step(action)
        state = env._get_obs()
        errors.append(np.abs(state[:4] - sim.state[:4]).max())
        moved += np.abs(state[2:4] - start[2:4]).max() > 1
    assert moved >= 4, "the test must exercise contact"
    assert max(errors) < 0.05


def test_renderer_matches_pygame(simulated_data):
    from jepa_pusht.render import make_env, render_state, to_student

    env, sim = make_env(), NativeSim()
    for state in simulated_data.state[::97].astype(np.float64):
        expected = to_student(render_state(env, state)).astype(int)
        assert np.abs(expected - sim.render(state, 64)).mean() < 0.4


def test_public_native_boundary(monkeypatch):
    from dataclasses import replace

    from jepa_pusht.errors import StageError
    from jepa_pusht.native import library_path

    _, file = export_random()
    altered = replace(file, header=replace(file.header, latent_dim=1))
    with pytest.raises(StageError, match="E_INTEGRITY"):
        NativeModel(altered)
    image = random_images(1)[0][:, ::-1]
    with NativeModel(file) as model:
        z = model.encode(image)
        np.testing.assert_array_equal(z, IntegerModel(file).encode(image))
        actions = np.zeros(50, np.int16)
        for start, plan in (
            (z[:-1], actions),
            (z.astype(float), actions),
            (z, actions[:-1]),
            (z, actions.astype(int)),
            (z, np.full(50, -32768, np.int16)),
        ):
            with pytest.raises(StageError, match="E_INPUT"):
                model.rollout(start, plan)
        for seed in (-1, 2**64, 1.0, False):
            with pytest.raises(StageError, match="E_INPUT"):
                model.plan(image, image, seed)
        with pytest.raises(StageError, match="E_INPUT"):
            model.plan(image, image, 0, CemConfig(4, 4, 0, 50, 5))
        with pytest.raises(StageError, match="E_INPUT"):
            model.plan(image, image[1:], 0)
        high, _ = model.plan(image, image, 2**64 - 1, CemConfig(8, 8, 2))
        np.testing.assert_array_equal(model.rollout(z, high.actions), high.imagined)
    model.close()
    with pytest.raises(StageError, match="E_CLOSED"):
        model.encode(image)
    with NativeSim() as sim:
        for bad in (np.zeros(6), np.full(7, np.nan), np.zeros(7, np.float32)):
            with pytest.raises(StageError, match="E_INPUT"):
                sim.set_state(bad)
        with pytest.raises(StageError, match="E_INPUT"):
            sim.render(np.zeros(7), 65)
        with pytest.raises(StageError, match="E_INPUT"):
            sim.step(np.zeros(3))
    with pytest.raises(StageError, match="E_CLOSED"):
        sim.step(np.zeros(2))
    monkeypatch.setenv("JEPA_NATIVE_LIB", "relative/lib")
    with pytest.raises(StageError, match="E_CONFIG"):
        library_path()


def test_concurrent_close_drains_borrowers(monkeypatch):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    _, file = export_random()
    model = NativeModel(file)
    obs, goal = random_images(2)
    barrier = threading.Barrier(3)
    release = threading.Event()
    real = model._lib.jepa_plan

    def slow(*args):
        barrier.wait(5)
        assert release.wait(5)
        return real(*args)

    monkeypatch.setattr(model._lib, "jepa_plan", slow)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(model.plan, obs, goal, 0) for _ in range(2)]
        barrier.wait(5)
        closed = pool.submit(model.close)
        try:
            with model._lock:
                assert model._lock.wait_for(lambda: model._closing, timeout=1)
            assert not closed.done()
            with pytest.raises(RuntimeError, match="E_CLOSED"):
                model.encode(obs)
        finally:
            release.set()
        a, b = [f.result()[0] for f in futures]
        assert a.hash == b.hash and not np.shares_memory(a.actions, b.actions)
        closed.result()


def test_native_command_protocol(tmp_path):
    import hashlib
    import json
    import subprocess
    from pathlib import Path

    root = Path(__file__).parents[2]
    exe = str(root / "rust/target/release/jepa-plan")
    model = str(root / "fixtures/random.jepa")
    obs, goal = tmp_path / "secret.obs", tmp_path / "goal"
    obs.write_bytes(bytes(12288))
    goal.write_bytes(b"\xff" * 12288)
    base = ["--model", model, "--obs", str(obs), "--goal", str(goal)]

    def invoke(args, expected):
        p = subprocess.run([exe, *args], text=True, capture_output=True, check=False)
        assert p.returncode == expected and "secret" not in p.stderr
        if expected:
            assert not p.stdout and json.loads(p.stderr)["stage"] == "plan"
            return json.loads(p.stderr)["code"]
        assert not p.stderr
        return json.loads(p.stdout)

    for extra in (
        ["trailing"],
        ["--seed"],
        ["--seed", "-1"],
        ["--seed", str(2**64)],
        ["--seed", "3", "--seed", "0"],
        ["--obs", str(obs)],
    ):
        assert invoke(base + extra, 2) == "E_USAGE"
    assert invoke(base, 0)["actions"] == invoke(base + ["--seed", "42"], 0)["actions"]
    for kind in ("symlink", "hardlink", "same"):
        dest = tmp_path / kind
        if kind == "same":
            dest = obs
        elif kind == "symlink":
            dest.symlink_to(obs)
        else:
            dest.hardlink_to(obs)
        assert invoke(base + ["--out", str(dest)], 1) == "E_CONFIG"
        assert obs.read_bytes() == bytes(12288)
    bad = tmp_path / "missing" / "out"
    assert invoke(base + ["--out", str(bad)], 1) == "E_IO" and not bad.exists()
    out = tmp_path / "plan"
    result = invoke(base + ["--seed", "0", "--out", str(out)], 0)
    assert result["cost"] == 117440352 and len(out.read_bytes()) == 100
    assert np.fromfile(out, "<i2").tolist() == result["actions"]
    assert hashlib.sha256(out.read_bytes()).hexdigest() == result["plan_sha256"]
    obs.write_bytes(b"short")
    assert invoke(base, 1) == "E_INPUT"
