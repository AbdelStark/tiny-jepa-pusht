from __future__ import annotations

import numpy as np
import pytest
import torch

from jepa_pusht.data import ExpertData
from jepa_pusht.export import export_student
from jepa_pusht.format import CemConfig, JepaFile
from jepa_pusht.student import Student, StudentConfig

TINY = StudentConfig(latent_dim=24, channels=(8, 12, 16, 8), pred_hidden=32, prop_hidden=16)
SMALL_CEM = CemConfig(samples=24, elites=6, iters=3)


def random_student(seed: int = 0, config: StudentConfig = TINY) -> Student:
    """A random network with non-trivial dynamics and BatchNorm statistics."""
    torch.manual_seed(seed)
    student = Student(config)
    torch.nn.init.normal_(student.pred[2].weight, std=0.1)
    student.train()
    student.encode(torch.from_numpy(random_images(32, seed)))
    return student.eval()


def random_images(n: int, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


def export_random(
    bits: int = 8, seed: int = 0, config: StudentConfig = TINY
) -> tuple[Student, JepaFile]:
    student = random_student(seed, config)
    blocks = np.random.default_rng(seed).normal(size=(32, 5, 10)).astype(np.float32)
    file = export_student(
        student, bits=bits, images=random_images(32, seed), blocks=blocks,
        action_mean=np.array([-0.0078, 0.0069]), action_std=np.array([0.208, 0.206]),
        cem=SMALL_CEM, smoke=True,
    )  # fmt: skip
    # Compare against a separately fused float graph. Export never mutates its caller.
    student.fuse_batchnorm()
    student.set_bits(bits)
    return student, file


@pytest.fixture(scope="session")
def simulated_data() -> ExpertData:
    """A miniature expert dataset recorded in the real simulator, so tests need no download."""
    from jepa_pusht.render import make_env

    env, rng = make_env(), np.random.default_rng(0)
    data = ExpertData.__new__(ExpertData)
    episodes, steps = 24, 60
    states, actions = [], []
    for _ in range(episodes):
        env.reset(seed=0)
        block = rng.uniform(200, 320, 2)
        env._set_state(np.array([*rng.uniform(80, 430, 2), *block, rng.uniform(0, 6.28), 0, 0]))
        for _ in range(steps):
            towards = (np.array(env.block.position) - np.array(env.agent.position)) / 400
            action = (towards + rng.normal(0, 0.1, 2)).astype(np.float32)
            states.append(env._get_obs())
            actions.append(action)
            env.step(action.astype(np.float64))
    env.close()
    data.state = np.array(states, np.float32)
    data.action = np.array(actions, np.float32)
    data.length = np.full(episodes, steps)
    data.offset = np.arange(episodes) * steps
    data.demo = np.arange(episodes) // 2
    data.test_demos, data.dev_demos = np.array([10, 11]), np.array([8, 9])
    data.train_demos = np.arange(8)
    return data
