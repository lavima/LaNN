"""Unit tests for :mod:`lann.trainer`.

Covered:
* ``CallbackState`` / ``TrainState`` value objects
* the callback dispatch in ``Trainer`` (order of hooks, early stopping)
* ``SupervisedTrainer`` (learning, batching, metrics,
  determinism, immutability of the input model)
* ``PrintEpochCallback`` output
* ``DQNTrainer`` argument validation and its training loop. The loop runs
  against ``FakeAtariEnv``, a tiny deterministic stand-in for an ALE
  environment that exposes the parts the trainer uses (``reset``, ``step``,
  ``action_space.sample``, ``unwrapped.ale.lives``). It raises if ``step``
  is called on a finished episode, as real Gymnasium environments
  require.
"""
import math

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from lann.metrics import Accuracy
from lann.modules import Flatten, Linear, Sequential
from lann.trainer import (Callback, CallbackState, DQNTrainer, PrintEpochCallback, SupervisedTrainer, Trainer,
                          TrainState)
from helpers import mse


# --------------------------------------------------------------------------- helpers
class Recorder(Callback):
    """Records every hook invocation together with a few state values. A hook
    named in ``stop_on`` returns True, which asks the trainer to stop."""

    def __init__(self, stop_on=None):
        self.events = []
        self.epochs = []
        self.losses = []
        self.metrics = []
        self.stop_on = stop_on

    def _rec(self, name):
        self.events.append(name)
        return self.stop_on == name

    def on_train_begin(self, cs, ts): return self._rec("train_begin")
    def on_train_end(self, cs, ts): return self._rec("train_end")
    def on_epoch_begin(self, cs, ts): return self._rec("epoch_begin")
    def on_step_begin(self, cs, ts): return self._rec("step_begin")
    def on_step_end(self, cs, ts): return self._rec("step_end")

    def on_epoch_end(self, cs, ts):
        self.epochs.append(cs.epoch)
        self.losses.append(cs.loss)
        self.metrics.append(cs.metric)
        return self._rec("epoch_end")


def separable_data(n=64):
    """Linearly separable binary data with labels of shape (n, 1)."""
    x = jr.normal(jr.key(3), (n, 2))
    y = (x[:, :1] + x[:, 1:] > 0).astype(jnp.float32)
    return x, y


# --------------------------------------------------------------------------- value objects
class TestCallbackState:
    def test_defaults(self):
        """A fresh CallbackState starts at epoch 0, with no metric."""
        cs = CallbackState()
        assert (cs.epoch, cs.loss, cs.metric) == (0, 0.0, None)


class TestTrainState:
    def _state(self):
        return TrainState(Linear(num_in=1, num_out=1), {"opt": jnp.ones(1)})

    def test_update_replaces_model_and_optimizer(self):
        """update returns a TrainState with the new model and optimizer state."""
        s = self._state()
        m = Linear(num_in=1, num_out=1, random_key=jr.key(9))
        u = s.update(m, "new")
        assert u.model is m and u.optimizer_state == "new"

    def test_is_pytree(self):
        """TrainState is a pytree: model leaves + optimizer leaves."""
        assert len(jax.tree.leaves(self._state())) == 2 + 1


class TestTrainerBase:
    def test_metric_to_python(self):
        """_metric_to_python converts JAX scalars to Python floats; None stays None."""
        assert Trainer._metric_to_python(None) is None
        a = Accuracy().update(jnp.array([[1.0]]), jnp.array([[1]]))
        out = Trainer._metric_to_python(a)
        assert out == {"accuracy": 1.0} and isinstance(out["accuracy"], float)

    def test_no_callbacks_defaults_to_empty_list(self):
        """callbacks=None is allowed."""
        assert Trainer()._callbacks == []

    def test_rejects_non_callback(self):
        """Callbacks must be Callback instances; plain functions are refused."""
        with pytest.raises(ValueError, match="instances of Callback"):
            Trainer(callbacks=[lambda *a: None])


# --------------------------------------------------------------------------- SupervisedTrainer
class TestSupervisedTrainer:
    def test_learns_linear_regression(self, linear_regression_data):
        """The final loss is far below the initial loss and the learned weights
        approach the true ones."""
        x, y, w_true = linear_regression_data
        rec = Recorder()
        trainer = SupervisedTrainer(optax.sgd(0.1), mse, callbacks=[rec])
        state = trainer.train(Linear(num_in=3, num_out=1), x, y, num_epochs=30, batch_size=16)
        assert rec.losses[-1] < 1e-3 * rec.losses[0]
        np.testing.assert_allclose(state.model.weights, w_true, atol=1e-2)
        np.testing.assert_allclose(state.model.bias, [1.0], atol=1e-2)

    def test_hook_order(self, linear_regression_data):
        """Hooks fire as train_begin, then per epoch epoch_begin,
        (step_begin, step_end) x n_batches, epoch_end, then train_end."""
        x, y, _ = linear_regression_data  # 64 samples, batch 16 -> 4 steps
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=3, num_out=1), x, y, num_epochs=2, batch_size=16)
        epoch = ["epoch_begin"] + ["step_begin", "step_end"] * 4 + ["epoch_end"]
        assert rec.events == ["train_begin"] + epoch * 2 + ["train_end"]

    def test_incomplete_last_batch_is_dropped(self):
        """25 samples with batch_size 10 gives 2 steps per epoch."""
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=1, num_out=1), jnp.ones((25, 1)), jnp.ones((25, 1)), num_epochs=1, batch_size=10)
        assert rec.events.count("step_end") == 2

    def test_epoch_loss_is_mean_of_batch_losses(self):
        """With learning rate 0 the model is fixed, so the reported epoch loss
        equals the full-data mean loss (equal-sized batches)."""
        x = jnp.arange(8.0)[:, None]
        y = jnp.zeros((8, 1))
        model = Linear(num_in=1, num_out=1, init_weights=lambda k, s, d=None: jnp.ones(s))
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.0), mse, callbacks=[rec]).train(model, x, y, num_epochs=1, batch_size=2)
        assert rec.losses[0] == pytest.approx(float(jnp.mean(x ** 2)))

    def test_metric_reported_per_epoch(self):
        """With a metric, CallbackState.metric holds Python floats each epoch
        and accuracy rises on separable data."""
        x, y = separable_data()
        rec = Recorder()
        SupervisedTrainer(optax.adam(0.1), optax.sigmoid_binary_cross_entropy, metric=Accuracy(),
                          callbacks=[rec]).train(Linear(num_in=2, num_out=1), x, y, num_epochs=30, batch_size=16)
        assert all(set(m) == {"accuracy"} for m in rec.metrics)
        assert all(0.0 <= m["accuracy"] <= 1.0 for m in rec.metrics)
        assert rec.metrics[-1]["accuracy"] >= 0.95

    def test_no_metric_gives_none(self, linear_regression_data):
        """Without a metric, CallbackState.metric is None."""
        x, y, _ = linear_regression_data
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=3, num_out=1), x, y, num_epochs=1, batch_size=16)
        assert rec.metrics == [None]

    def test_stop_from_step_end(self, linear_regression_data):
        """Returning True from on_step_end ends the current epoch after that
        step. epoch_end still runs and training continues with the next epoch."""
        x, y, _ = linear_regression_data
        rec = Recorder(stop_on="step_end")
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=3, num_out=1), x, y, num_epochs=5, batch_size=16)
        epoch = ["epoch_begin", "step_begin", "step_end", "epoch_end"]
        assert rec.events == ["train_begin"] + epoch * 5 + ["train_end"]

    def test_stop_from_epoch_end(self, linear_regression_data):
        """Returning True from on_epoch_end ends training after that epoch."""
        x, y, _ = linear_regression_data
        rec = Recorder(stop_on="epoch_end")
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=3, num_out=1), x, y, num_epochs=5, batch_size=16)
        assert rec.events.count("epoch_begin") == 1

    def test_callback_state_reset_between_train_calls(self, linear_regression_data):
        """A new CallbackState is created per train() call, so an early stop in
        one run does not leak into the next."""
        x, y, _ = linear_regression_data
        rec = Recorder(stop_on="epoch_end")
        t = SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec])
        t.train(Linear(num_in=3, num_out=1), x, y, num_epochs=3, batch_size=16)
        rec.stop_on = None
        t.train(Linear(num_in=3, num_out=1), x, y, num_epochs=3, batch_size=16)
        assert rec.events.count("epoch_begin") == 1 + 3

    def test_input_model_not_mutated(self, linear_regression_data):
        """Training is functional: the model passed in keeps its weights."""
        x, y, _ = linear_regression_data
        model = Linear(num_in=3, num_out=1)
        before = np.array(model.weights)
        state = SupervisedTrainer(optax.sgd(0.1), mse).train(model, x, y, num_epochs=2, batch_size=16)
        np.testing.assert_array_equal(model.weights, before)
        assert not np.array_equal(state.model.weights, before)

    def test_deterministic_given_key(self, linear_regression_data):
        """The same random_key gives identical results; a different key
        changes the batch order and so the result."""
        x, y, _ = linear_regression_data
        t = SupervisedTrainer(optax.sgd(0.05), mse)
        run = lambda k: t.train(Linear(num_in=3, num_out=1), x, y, num_epochs=2, batch_size=8, random_key=k).model.weights
        np.testing.assert_array_equal(run(jr.key(1)), run(jr.key(1)))
        assert not np.array_equal(run(jr.key(1)), run(jr.key(2)))

    def test_accepts_numpy_inputs(self, linear_regression_data):
        """NumPy arrays are converted with jnp.array."""
        x, y, _ = linear_regression_data
        state = SupervisedTrainer(optax.sgd(0.01), mse).train(
            Linear(num_in=3, num_out=1), np.asarray(x), np.asarray(y), num_epochs=1, batch_size=16)
        assert isinstance(state, TrainState)

    def test_metric_reset_before_first_epoch(self):
        """A metric instance that already holds counts (here because it was
        used by a SupervisedEvaluator, which updates it in place) must not
        affect training scores. The model always predicts 1 and the training
        labels are all 0, so the correct epoch-0 accuracy is 0.0. With 100
        leftover correct counts it is reported as 100/110."""
        from lann.evaluator import SupervisedEvaluator
        shared = Accuracy()
        model = Linear(num_in=1, num_out=1, init_weights=lambda k, s, d=None: jnp.ones(s))
        SupervisedEvaluator(mse, shared).evaluate(model, jnp.ones((100, 1)), jnp.ones((100, 1)))
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.0), mse, metric=shared, callbacks=[rec]).train(
            model, jnp.ones((10, 1)), jnp.zeros((10, 1)), num_epochs=1, batch_size=10)
        assert rec.metrics[0]["accuracy"] == 0.0

    def test_dataset_smaller_than_batch(self):
        """With fewer samples than batch_size no step could run and the average
        loss would be 0/0, so train raises ValueError before training."""
        rec = Recorder()
        with pytest.raises(ValueError, match="batch_size"):
            SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
                Linear(num_in=1, num_out=1), jnp.ones((3, 1)), jnp.ones((3, 1)), num_epochs=1, batch_size=5)
        assert rec.events == []

    def test_dataset_equal_to_batch(self):
        """Exactly batch_size samples is allowed: one step per epoch, finite loss."""
        rec = Recorder()
        SupervisedTrainer(optax.sgd(0.01), mse, callbacks=[rec]).train(
            Linear(num_in=1, num_out=1), jnp.ones((5, 1)), jnp.ones((5, 1)), num_epochs=2, batch_size=5)
        assert rec.events.count("step_end") == 2
        assert all(math.isfinite(loss) for loss in rec.losses)


# --------------------------------------------------------------------------- PrintEpochCallback
class TestPrintEpochCallback:
    def test_epoch_begin_output(self, capsys):
        """on_epoch_begin prints 'epoch N:' with a carriage return."""
        PrintEpochCallback().on_epoch_begin(CallbackState(epoch=3), None)
        assert capsys.readouterr().out == "epoch 3:\r"

    def test_epoch_end_output(self, capsys):
        """on_epoch_end prints epoch, loss and every metric."""
        cs = CallbackState(epoch=1, loss=0.5, metric={"accuracy": 0.9})
        ts = TrainState(None, None)
        PrintEpochCallback().on_epoch_end(cs, ts)
        assert capsys.readouterr().out == "epoch 1: loss: 0.5 accuracy: 0.9\n"

    def test_epoch_end_without_metric(self, capsys):
        """SupervisedTrainer allows metric=None, which gives metric=None in the
        callback state; printing must still work."""
        PrintEpochCallback().on_epoch_end(CallbackState(epoch=0, loss=1.0), TrainState(None, None))
        assert "loss: 1.0" in capsys.readouterr().out


# --------------------------------------------------------------------------- DQNTrainer
FRAME = (6, 6)


class FakeActionSpace:
    def __init__(self, n=2):
        self.n = n
        self.samples = 0
        self._rng = np.random.default_rng(0)

    def sample(self):
        self.samples += 1
        return self._rng.integers(self.n)


class FakeAtariEnv:
    """Deterministic environment: episodes last ``episode_length`` steps, every
    step gives ``reward`` and the frame value equals the step index."""

    def __init__(self, episode_length=5, reward=5.0, lives=3, life_loss_at=None):
        self.episode_length = episode_length
        self.reward = reward
        self.start_lives = lives
        self.life_loss_at = life_loss_at
        self.action_space = FakeActionSpace()
        self.unwrapped = self
        self.ale = self
        self.actions = []
        self.finished = True

    def lives(self):
        return self._lives

    def _frame(self):
        return np.full(FRAME, self.t, dtype=np.uint8)

    def reset(self):
        self.t, self.finished, self._lives = 0, False, self.start_lives
        return self._frame(), {}

    def step(self, action):
        if self.finished:
            raise RuntimeError("step() called on a finished episode without reset()")
        self.actions.append(int(action))
        self.t += 1
        if self.life_loss_at == self.t:
            self._lives -= 1
        terminated = self.t >= self.episode_length
        self.finished = terminated
        return self._frame(), self.reward, terminated, False, {"lives": self._lives}


def q_network():
    """Q-network for 4 stacked 6x6 frames and 2 actions."""
    return Sequential([Flatten(), Linear(num_in=4 * 6 * 6, num_out=2, random_key=jr.key(1))])


def make_dqn(env, callbacks=None, **kwargs):
    return DQNTrainer(env, q_network(), optax.losses.huber_loss, optax.sgd(1e-3), frame_shape=FRAME,
                      replay_buffer_size=100, callbacks=callbacks, **kwargs)


class TestDQNTrainerConstruction:
    @pytest.mark.parametrize("update,rate", [("soft", 0.01), ("hard", 100)])
    def test_valid_update_configurations(self, update, rate):
        """Soft updates need a float rate and hard updates an int rate."""
        t = make_dqn(FakeAtariEnv(), update=update, update_rate=rate)
        assert (t.update, t.update_rate) == (update, rate)

    @pytest.mark.parametrize("update,rate,msg", [
        ("soft", 1, "must be float"),
        ("hard", 0.5, "must be int"),
        ("polyak", 0.5, "unknown update type"),
    ])
    def test_invalid_update_configurations(self, update, rate, msg):
        """A wrong rate type or an unknown update mode raises ValueError."""
        with pytest.raises(ValueError, match=msg):
            make_dqn(FakeAtariEnv(), update=update, update_rate=rate)


class TestDQNTrainerTraining:
    def test_epoch_callback_receives_progress(self):
        """on_epoch_end runs once per epoch (=episode) with the epoch index, a
        finite loss and the episode reward in metric. Rewards are clipped to
        [-1, 1], so five steps with reward 5 give a total reward of 5."""
        rec = Recorder()
        make_dqn(FakeAtariEnv(episode_length=5, reward=5.0), callbacks=[rec]).train(num_epochs=3, batch_size=2)
        assert rec.epochs == [0, 1, 2]
        assert [float(m["reward"]) for m in rec.metrics] == [5.0, 5.0, 5.0]
        assert rec.events.count("step_end") == 15
        assert all(math.isfinite(loss) for loss in rec.losses)

    def test_negative_rewards_clipped(self):
        """A reward of -10 per step is clipped to -1."""
        rec = Recorder()
        make_dqn(FakeAtariEnv(episode_length=4, reward=-10.0), callbacks=[rec]).train(num_epochs=1, batch_size=2)
        assert float(rec.metrics[0]["reward"]) == -4.0

    def test_model_parameters_are_updated(self):
        """After training, trainer.model has different weights."""
        t = make_dqn(FakeAtariEnv(episode_length=6))
        before = np.array(t.model.layers[1].weights)
        t.train(num_epochs=2, batch_size=2)
        assert not np.array_equal(t.model.layers[1].weights, before)

    @pytest.mark.parametrize("update,rate", [("soft", 0.5), ("hard", 2)])
    def test_both_target_update_modes_run(self, update, rate):
        """Soft (Polyak) and hard (periodic copy) target updates both run."""
        make_dqn(FakeAtariEnv(episode_length=6), update=update, update_rate=rate).train(num_epochs=2, batch_size=2)

    def test_full_exploration_uses_random_actions(self):
        """With epsilon fixed at 1 every action comes from action_space.sample()."""
        env = FakeAtariEnv(episode_length=5)
        make_dqn(env).train(num_epochs=2, batch_size=2, epsilon_start=1.0, epsilon_end=1.0)
        assert env.action_space.samples == 10

    def test_greedy_policy_uses_model(self):
        """With epsilon fixed at 0 no random actions are drawn and every action
        is a valid argmax index."""
        env = FakeAtariEnv(episode_length=5)
        make_dqn(env).train(num_epochs=2, batch_size=2, epsilon_start=0.0, epsilon_end=0.0)
        assert env.action_space.samples == 0
        assert set(env.actions) <= {0, 1} and len(env.actions) == 10

    def test_life_loss_does_not_end_episode(self):
        """Losing a life marks the transition as done (for the target) but the
        episode continues until the environment terminates."""
        rec = Recorder()
        make_dqn(FakeAtariEnv(episode_length=6, life_loss_at=2), callbacks=[rec]).train(num_epochs=1, batch_size=2)
        assert rec.events.count("step_end") == 6

    def test_short_episodes_during_warmup(self):
        """If an episode ends before the buffer holds batch_size transitions,
        the trainer must still reset the environment instead of stepping a
        finished episode."""
        make_dqn(FakeAtariEnv(episode_length=3)).train(num_epochs=3, batch_size=8)
