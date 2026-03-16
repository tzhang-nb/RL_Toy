import numpy as np

from rl_playground.replay_buffer import ReplayBuffer


def test_replay_buffer_sample_shapes() -> None:
    buffer = ReplayBuffer(capacity=10)
    for idx in range(6):
        state = np.array([idx, idx + 1], dtype=np.float32)
        next_state = state + 1
        buffer.add(state, idx % 2, float(idx), next_state, idx % 3 == 0)

    batch = buffer.sample(4)

    assert batch.states.shape == (4, 2)
    assert batch.actions.shape == (4,)
    assert batch.rewards.shape == (4,)
    assert batch.next_states.shape == (4, 2)
    assert batch.dones.shape == (4,)


def test_replay_buffer_capacity_rollover() -> None:
    buffer = ReplayBuffer(capacity=3)
    for idx in range(5):
        state = np.array([idx], dtype=np.float32)
        buffer.add(state, 0, 0.0, state, False)

    assert len(buffer) == 3
