"""Unit tests for :mod:`lann.reinforcement_learning`.

``ReplayBuffer`` stores single frames in a circular array and rebuilds stacked
states (the last ``stack_size`` frames) when a state is requested or sampled.
The frames before an episode start are replaced by the first frame of the
episode.

Every test frame is filled with an integer frame id, so a stacked state can be
decoded back into the ids it was built from. Ids are ``episode * 100 + t``,
which lets us check that sampled states never mix episodes, never span
overwritten slots, and that ``next_state`` follows ``state``.
"""
import gymnasium as gym
import numpy as np
import pytest

from lann.reinforcement_learning import Replay, ReplayBuffer, make_env
from helpers import time_limit

SHAPE = (2, 2)


def frame(fid):
    return np.full(SHAPE, fid, dtype=np.int32)


def ids(stack):
    """Decode a stacked state (..., stack, H, W) into frame ids (..., stack)."""
    return np.asarray(stack)[..., 0, 0]


def make_buffer(capacity=100, stack_size=4, seed=0):
    return ReplayBuffer(capacity, SHAPE, stack_size=stack_size, frame_dtype=np.int32, seed=seed)


def play_episode(buf, episode, length):
    """Write an episode with ``length`` transitions. The transition from frame
    f uses action = reward = f, and done is 1 only on the last transition."""
    states = [buf.start_episode(frame(episode * 100))]
    for t in range(1, length + 1):
        prev = episode * 100 + t - 1
        states.append(buf.add_step(prev, float(prev), float(t == length), frame(prev + 1)))
    return states


def check_sample_invariants(batch, episode_lengths):
    """Invariants every sampled transition must satisfy."""
    s, ns = ids(batch.state), ids(batch.next_state)
    for row_s, row_ns, a, r, d in zip(s, ns, batch.action, batch.reward, batch.done):
        last = row_s[-1]
        # next_state is the state shifted by one frame in the same episode
        assert row_ns[-1] == last + 1
        np.testing.assert_array_equal(row_ns[:-1], np.maximum(row_s[1:], row_ns[0]))
        # all stacked frames belong to one episode and are consecutive or padded
        assert len(set(row_s // 100)) == 1 and len(set(row_ns // 100)) == 1
        assert np.all(np.diff(row_s) >= 0) and np.all(np.diff(row_s) <= 1)
        # stored action / reward / done belong to this transition
        assert a == last and r == last
        assert d == float(last % 100 + 1 == episode_lengths[last // 100])


def test_replay_namedtuple_fields():
    """Replay exposes the five transition fields in a fixed order."""
    assert Replay._fields == ("state", "action", "next_state", "reward", "done")


class TestReplayBufferBasics:
    def test_initial_state(self):
        """A fresh buffer holds no transitions and allocates arrays of the
        requested capacity and dtypes."""
        buf = make_buffer(capacity=10)
        assert len(buf) == 0
        assert buf.frames.shape == (10, *SHAPE) and buf.frames.dtype == np.int32
        assert buf.actions.dtype == np.int32 and buf.rewards.dtype == np.float32

    def test_default_frame_dtype_is_uint8(self):
        """By default frames are stored as uint8 (raw Atari pixels)."""
        assert ReplayBuffer(5, SHAPE).frames.dtype == np.uint8

    def test_sample_empty_raises(self):
        """Sampling with no transitions raises ValueError, even after an
        episode has started."""
        buf = make_buffer()
        with pytest.raises(ValueError, match="empty"):
            buf.sample(1)
        buf.start_episode(frame(0))
        with pytest.raises(ValueError, match="empty"):
            buf.sample(1)

    def test_start_episode_repeats_first_frame(self):
        """The initial state is the first frame repeated stack_size times."""
        state = make_buffer().start_episode(frame(7))
        assert state.shape == (4, *SHAPE)
        assert list(ids(state)) == [7, 7, 7, 7]

    def test_add_step_returns_rolling_stack(self):
        """Each add_step returns the newest stack_size frames, padded with the
        first frame at the episode start."""
        states = play_episode(make_buffer(), 0, 5)
        assert [list(ids(s)) for s in states] == [
            [0, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 2], [0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]]

    def test_new_episode_does_not_see_previous_frames(self):
        """After start_episode, the old episode's frames are not stacked."""
        buf = make_buffer()
        play_episode(buf, 0, 6)
        states = play_episode(buf, 1, 2)
        assert [list(ids(s)) for s in states] == [[100] * 4, [100, 100, 100, 101], [100, 100, 101, 102]]

    def test_returned_state_is_a_copy(self):
        """A returned state must not change when the buffer is written later."""
        buf = make_buffer(capacity=5)
        s = buf.start_episode(frame(0))
        play_episode(buf, 1, 10)
        assert list(ids(s)) == [0, 0, 0, 0]

    def test_len_counts_transitions(self):
        """len() counts transitions (add_step calls), not frames."""
        buf = make_buffer()
        play_episode(buf, 0, 5)
        play_episode(buf, 1, 3)
        assert len(buf) == 8

    def test_custom_stack_size(self):
        """stack_size controls the depth of returned states."""
        buf = make_buffer(stack_size=2)
        states = play_episode(buf, 0, 3)
        assert [list(ids(s)) for s in states] == [[0, 0], [0, 1], [1, 2], [2, 3]]
        assert buf.sample(4).state.shape == (4, 2, *SHAPE)


class TestReplayBufferSampling:
    def test_shapes_and_dtypes(self):
        """sample returns a Replay with batched arrays."""
        buf = make_buffer()
        play_episode(buf, 0, 10)
        b = buf.sample(8)
        assert isinstance(b, Replay)
        assert b.state.shape == b.next_state.shape == (8, 4, *SHAPE)
        assert b.action.shape == b.reward.shape == b.done.shape == (8,)

    def test_transitions_consistent_across_episodes(self):
        """Sampled transitions never cross an episode boundary, and the
        action/reward/done values belong to the sampled state."""
        buf = make_buffer()
        lengths = {0: 7, 1: 3, 2: 9}
        for ep, n in lengths.items():
            play_episode(buf, ep, n)
        check_sample_invariants(buf.sample(500), lengths)

    def test_sample_larger_than_buffer_uses_replacement(self):
        """Sampling more transitions than stored is allowed (with replacement)."""
        buf = make_buffer()
        play_episode(buf, 0, 3)
        b = buf.sample(50)
        assert set(ids(b.state)[:, -1]) <= {0, 1, 2}

    def test_deterministic_given_seed(self):
        """Two buffers with the same contents and seed draw the same samples."""
        a, b = make_buffer(seed=3), make_buffer(seed=3)
        for buf in (a, b):
            play_episode(buf, 0, 20)
        np.testing.assert_array_equal(a.sample(16).state, b.sample(16).state)


class TestReplayBufferWraparound:
    def test_size_and_len_bounded_by_capacity(self):
        """Once full, the frame count stays at capacity and old transitions are
        invalidated as their slots are overwritten."""
        buf = make_buffer(capacity=12)
        for ep in range(5):
            play_episode(buf, ep, 7)
        assert buf.size == 12
        assert len(buf) <= 11

    def test_samples_never_use_overwritten_frames(self):
        """After many wraparounds the sampled stacks are still valid (no stale
        or partly overwritten frames)."""
        buf = make_buffer(capacity=12)
        lengths = {ep: 3 + ep % 5 for ep in range(30)}
        for ep, n in lengths.items():
            play_episode(buf, ep, n)
        check_sample_invariants(buf.sample(500), lengths)

    def test_samples_only_recent_transitions(self):
        """Only the newest transitions remain: with capacity 12 and one long
        episode of 40 steps, every sampled id is at least 40 - 12."""
        buf = make_buffer(capacity=12)
        play_episode(buf, 0, 40)
        b = buf.sample(200)
        assert ids(b.state)[:, -1].min() >= 40 - 12
        check_sample_invariants(b, {0: 40})

    @pytest.mark.parametrize("capacity", [2, 4])
    def test_capacity_not_above_stack_size_rejected(self, capacity):
        """With capacity <= stack_size, every stored transition overlaps the
        write head once the buffer is full, so no index would be valid and
        sample() could never return. The constructor rejects it."""
        with pytest.raises(ValueError, match="capacity"):
            make_buffer(capacity=capacity, stack_size=4)

    def test_smallest_valid_capacity_samples(self):
        """capacity = stack_size + 1 is accepted and sampling terminates after
        the buffer has wrapped around several times."""
        buf = make_buffer(capacity=5, stack_size=4)
        play_episode(buf, 0, 20)
        with time_limit(3):
            b = buf.sample(8)
        check_sample_invariants(b, {0: 20})


@pytest.mark.slow
class TestMakeEnv:
    """These tests create a real ALE Breakout environment (ROMs ship with
    ale-py >= 0.9). They take a few seconds."""

    @pytest.mark.parametrize("kwargs,shape", [
        ({}, (4, 84, 84)),
        ({"stack_size": 0}, (84, 84)),
        ({"stack_size": 1}, (84, 84)),
        ({"stack_size": 0, "color": True}, (84, 84, 3)),
        ({"resolution": (42, 42), "stack_size": 2}, (2, 42, 42)),
    ])
    def test_observation_shape(self, kwargs, shape, capsys):
        """Observations are resized, optionally converted to grayscale, and
        stacked when stack_size > 1. A confirmation message is printed."""
        env = make_env("ALE/Breakout-v5", **kwargs)
        try:
            obs, _ = env.reset(seed=0)
            assert obs.shape == shape
            assert env.observation_space.shape == shape
            assert "Created environment for ALE/Breakout-v5" in capsys.readouterr().out
        finally:
            env.close()

    def test_unknown_environment(self):
        """An unknown id raises Gymnasium's error."""
        with pytest.raises(gym.error.Error):
            make_env("ALE/DoesNotExist-v5")
