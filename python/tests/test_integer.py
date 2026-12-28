"""The integer graph must compute what the float student computes."""

import numpy as np
import pytest
import torch

from jepa_pusht.export import latent_scale
from jepa_pusht.integer import IntegerModel
from tests.conftest import export_random, random_images


def relative_rmse(actual, expected):
    return np.sqrt(np.mean((actual - expected) ** 2) / np.mean(expected**2))


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("seed", [0, 1])
def test_integer_graph_matches_float_graph(bits, seed):
    """Guards every scale: pixels, actions, latents, the residual, and the proposal."""
    student, file = export_random(bits, seed)
    model, scale = IntegerModel(file), latent_scale(file)
    images = random_images(4, seed + 10)
    with torch.no_grad():
        z = student.encode(torch.from_numpy(images)).numpy()
        q = np.stack([model.encode(im) for im in images])
        assert relative_rmse(q * scale, z) < 2e-3

        plan = np.random.default_rng(seed).normal(size=(4, 50)).clip(-3, 3)
        blocks = torch.from_numpy(plan).float().view(4, 5, 10)
        expected = student.rollout(torch.from_numpy(z), blocks).numpy()
        q_plan = np.round(plan * 8192).clip(-32767, 32767).astype(np.int16)
        actual = np.stack([model.rollout(a, b[None])[0, 1:] for a, b in zip(q, q_plan)])
        assert relative_rmse(actual * scale, expected) < 5e-3

        proposal = student.propose(torch.from_numpy(z[:1]), torch.from_numpy(z[1:2])).numpy()[0]
        actual = model.propose(q[0], q[1]) / 8192
        assert relative_rmse(actual, proposal.clip(-4, 4)) < 5e-3


def test_affine_and_conv_match_plain_python_integers():
    _, file = export_random()
    model, rng = IntegerModel(file), np.random.default_rng(0)
    x = rng.integers(-32768, 32768, (3, 9, 9))
    out = model._conv("enc.conv0", x)
    w, b = file["enc.conv0.w"], file["enc.conv0.b"]
    mult, shift = file["enc.conv0.mult"], int(file["enc.conv0.shift"][0])
    for channel, oy, ox in [(0, 0, 0), (3, 2, 4), (7, 4, 4), (5, 0, 2)]:
        acc = int(b[channel])
        for c in range(3):
            for ky in range(3):
                for kx in range(3):
                    y, x_ = 2 * oy + ky - 1, 2 * ox + kx - 1
                    if 0 <= y < 9 and 0 <= x_ < 9:
                        acc += int(w[channel, c, ky, kx]) * int(x[c, y, x_])
        product = acc * int(mult[channel])
        half = (1 << shift) >> 1
        value = (abs(product) + half) >> shift
        assert out[channel, oy, ox] == min(max(value if product >= 0 else 0, 0), 32767)


def test_environment_actions_invert_normalization():
    _, file = export_random()
    actions = IntegerModel(file).to_env_action(np.array([8192, 0, 0, -16384], np.int16))
    expected = [[-0.0078 + 0.208, 0.0069], [-0.0078, 0.0069 - 2 * 0.206]]
    np.testing.assert_allclose(actions, expected, atol=5e-5)


def test_action_shape_dtype_and_solver_checks():
    from jepa_pusht.format import CemConfig
    from jepa_pusht.integer import plan_hash

    _, file = export_random()
    m = IntegerModel(file)
    obs, goal = random_images(2)
    z = m.encode(obs[:, ::-1])
    assert z.dtype == np.int16
    plans = np.zeros((1, 50), np.int16)
    assert m.rollout(z, plans).dtype == np.int16
    for invalid in (
        plans.astype(np.int64),
        plans[:, 1:],
        plans[0],
        plans[:0],
        np.full_like(plans, -32768),
        np.zeros((1025, 50), np.int16),
    ):
        with pytest.raises(ValueError, match="E_INPUT"):
            m.rollout(z, invalid)
    for invalid in (
        np.array([], np.int16),
        plans[0, :3],
        plans.astype(np.float32)[0],
        np.full(50, -32768, np.int16),
    ):
        with pytest.raises(ValueError, match="E_INPUT"):
            m.to_env_action(invalid)
        with pytest.raises(ValueError, match="E_INPUT"):
            plan_hash(invalid)
    for seed in (-1, 2**64, True, 1.0):
        with pytest.raises(ValueError, match="E_INPUT"):
            m.plan(obs, goal, seed)
    with pytest.raises(ValueError, match="E_INPUT"):
        m.plan(obs, goal, 0, CemConfig(4, 4, 0, 100, 2))


def test_tied_cost_draw_order_and_final_mean(monkeypatch):
    from jepa_pusht.fixedpoint import round_div
    from jepa_pusht.format import CemConfig
    from jepa_pusht.prng import XorShift64Star

    _, file = export_random()
    m = IntegerModel(file)
    image = np.zeros((64, 64, 3), np.uint8)
    monkeypatch.setattr(m, "propose", lambda x, y: None)
    monkeypatch.setattr(m, "_predict", lambda x, b: x)
    result = m.plan(image, image, 1, CemConfig(8, 2, 1))
    first = XorShift64Star(1).gaussian(np.full(50, 8192)).clip(-32767, 32767)
    np.testing.assert_array_equal(result.actions, round_div(first, 2))
    assert result.cost == 0 and np.any(result.actions != first) and np.any(result.actions != 0)


def test_delta_saturates_before_sum(monkeypatch):
    _, file = export_random()
    m = IntegerModel(file)
    original = m._affine

    def affine(name, x, relu=False):
        if name == "pred.fc2":
            return m._saturate(name, np.full((1, 24), -60000, np.int64))
        return original(name, x, relu)

    monkeypatch.setattr(m, "_affine", affine)
    states = m.rollout(np.full(24, 32767, np.int16), np.zeros((1, 50), np.int16))
    assert np.all(states[0, 1] == -1) and np.all(states[0, 2] == -32768)
