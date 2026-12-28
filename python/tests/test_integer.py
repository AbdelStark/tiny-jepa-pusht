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
        q_plan = np.round(plan * 8192).astype(np.int64)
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
    actions = IntegerModel(file).to_env_action(np.array([8192, 0, 0, -16384]))
    expected = [[-0.0078 + 0.208, 0.0069], [-0.0078, 0.0069 - 2 * 0.206]]
    np.testing.assert_allclose(actions, expected, atol=5e-5)
