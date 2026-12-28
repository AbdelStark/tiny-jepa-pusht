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
        # Replan the last three blocks from the tail of the previous plan.
        tail = a.actions[2 * file.header.action_span :]
        a = reference.plan(goal, obs, seed, cem, tail)
        b, _ = native.plan(goal, obs, seed, cem, tail)
        assert (a.hash, a.cost, len(b.actions)) == (b.hash, b.cost, len(tail))
        np.testing.assert_array_equal(a.imagined, b.imagined)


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


def test_a_partial_block_warm_start_is_rejected():
    _, file = export_random()
    obs, goal = random_images(2, 0)
    for length in (3, file.header.plan_len + file.header.action_span):
        with pytest.raises(RuntimeError, match="whole action blocks"):
            NativeModel(file).plan(obs, goal, 0, warm=np.zeros(length, np.int16))
