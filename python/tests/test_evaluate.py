import numpy as np
import pytest

from jepa_pusht.data import Episodes
from jepa_pusht.evaluate import ConstantPolicy, StudentPolicy, evaluate
from jepa_pusht.metrics import mcnemar_exact, summarize, wilson_interval
from tests.conftest import export_random


class ReplayPolicy(ConstantPolicy):
    """Replays the recorded actions."""

    def __init__(self, data, episodes):
        self.data, self.rows, self.t = data, data.offset[episodes.episode] + episodes.start, 0

    def get_action(self, info, **_):
        self.t += 1
        return self.data.action[self.rows + self.t - 1]


@pytest.fixture
def tasks(simulated_data):
    return simulated_data.split_episodes("train", 6, seed=3)


def test_replaying_the_expert_succeeds(simulated_data):
    # From the first step only: later states omit the block's velocity, so a replay entered
    # in the middle of a push is not guaranteed to follow the recording.
    tasks = Episodes("starts", np.arange(6), np.zeros(6, int))
    report = evaluate(ReplayPolicy(simulated_data, tasks), simulated_data, tasks)
    assert report["success_rate"] == 1.0


def test_student_evaluation_is_reproducible_and_batch_independent(simulated_data, tasks):
    _, file = export_random()
    full = evaluate(StudentPolicy(file, tasks), simulated_data, tasks)
    again = evaluate(StudentPolicy(file, tasks, workers=1), simulated_data, tasks)
    assert full["outcomes"] == again["outcomes"] and full["n"] == 6
    one = Episodes("one", tasks.episode[2:3], tasks.start[2:3])
    assert (
        evaluate(StudentPolicy(file, one), simulated_data, one)["outcomes"] == full["outcomes"][2]
    )


def test_splits_are_disjoint_by_demo_and_tasks_fit_their_episodes(simulated_data):
    data = simulated_data
    groups = [set(data.demo[data.episodes_in(s)]) for s in ("train", "dev", "test")]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    tasks = data.split_episodes("test", 20)
    assert set(data.demo[tasks.episode]) <= set(data.test_demos)
    assert (tasks.start + 25 < data.length[tasks.episode]).all()


def test_statistics():
    low, high = wilson_interval(48, 50)
    assert (round(low, 3), round(high, 3)) == (0.865, 0.989)
    assert summarize(np.array([1, 0, 1, 1]))["success_rate"] == 0.75
    a, b = np.array([1] * 8 + [0] * 2), np.array([0] * 8 + [0] * 2)
    assert mcnemar_exact(a, a) == 1.0
    assert mcnemar_exact(a, b) == pytest.approx(2 / 2**8)


def test_task_draws_are_nested(simulated_data):
    small = simulated_data.split_episodes("train", 3)
    large = simulated_data.split_episodes("train", 6)
    assert large.episode[:3].tolist() == small.episode.tolist()
    assert large.start[:3].tolist() == small.start.tolist()
