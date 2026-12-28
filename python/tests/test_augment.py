"""The symmetries used for augmentation must commute with the simulator and the renderer."""

import numpy as np

from jepa_pusht.augment import block_corners, random_trajectory, transform
from jepa_pusht.native import NativeSim


def test_transformed_actions_reproduce_transformed_states(simulated_data):
    data, rng, moved = simulated_data, np.random.default_rng(0), 0
    for episode in range(12):
        rows = slice(data.offset[episode], data.offset[episode] + data.length[episode])
        result = random_trajectory(data.state[rows], np.nan_to_num(data.action[rows]), rng)
        if result is None:
            continue
        state, action = result
        original, twin = NativeSim(), NativeSim()
        original.set_state(data.state[rows][5])
        twin.set_state(state[5])
        # The settling step after a reset pulls the pusher slightly; compare after replay.
        for t in range(5, 25):
            original.step(np.nan_to_num(data.action[rows])[t])
            twin.step(action[t])
        # Replaying the transformed trajectory is as faithful as replaying the original.
        baseline = np.abs(original.state[:4] - data.state[rows][25, :4]).max()
        assert np.abs(twin.state[:4] - state[25, :4]).max() < baseline + 0.5
        moved += np.abs(state[25, 2:4] - state[5, 2:4]).max() > 1
    assert moved >= 2, "the test must exercise contact"


def test_mirror_maps_the_block_onto_itself():
    rng = np.random.default_rng(1)
    state = np.concatenate([rng.uniform(150, 350, (5, 4)), rng.uniform(0, 6, (5, 1)),
                            np.zeros((5, 2))], axis=1)  # fmt: skip
    mirrored, _ = transform(state, np.zeros((5, 2)), 0.0, True, np.zeros(2))
    expected = block_corners(state) * [-1, 1] + [512, 0]
    # The outline is the same set of points, listed in mirrored order.
    np.testing.assert_allclose(block_corners(mirrored)[:, [1, 0, 3, 2, 5, 4]], expected)


def test_a_full_turn_is_the_identity():
    state = np.array([[100.0, 200, 300, 250, 1.0, 3, 4]])
    out, action = transform(state, np.array([[0.1, 0.2]]), 2 * np.pi, False, np.zeros(2))
    np.testing.assert_allclose(out, state)
    np.testing.assert_allclose(action, [[0.1, 0.2]])
