import logging
import jax
import numpy as np
import jax.random as jr
import jax.numpy as jnp
import gymnasium as gym

from dataclasses import dataclass
from typing import Union, Any, Callable
from random import random, sample
from itertools import count
from jax import jit, value_and_grad
from jax.lax import scan
from jax.tree_util import tree_map
from optax import GradientTransformation, apply_updates

from .pytree import Pytree
from .modules import Module
from .metrics import Metric
from .reinforcement_learning import Transition, ReplayBuffer

logger = logging.getLogger(__name__)

@dataclass
class CallbackState:
    epoch : int = 0
    stop_training : bool = False
    loss : float = 0.0
    metric : dict[str, float] | None = None

class TrainState(Pytree):
    def __init__(self, step: jnp.int32, model: Module, optimizer_state: Any):
        self.step = step
        self.model = model
        self.optimizer_state = optimizer_state
    def reset_step(self):
        return TrainState(jnp.int32(0), self.model, self.optimizer_state)
    def next_step(self):
        return TrainState(self.step+1, self.model, self.optimizer_state)
    def update(self, model: Module, optimizer_state: Any):
        return TrainState(self.step, model, optimizer_state)

class Callback:
    def on_train_begin(self, callback_state, train_state): pass
    def on_train_end(self, callback_state, train_state): pass
    def on_epoch_begin(self, callback_state, train_state): pass
    def on_epoch_end(self, callback_state, train_state): pass
    def on_step_begin(self, callback_state, train_state): pass
    def on_step_end(self, callback_state, train_state): pass

class PrintEpochCallback(Callback):
    def on_epoch_begin(self, callback_state, train_state): 
        print(f'epoch {callback_state.epoch}:', flush=True, end='\r')
    def on_epoch_end(self, callback_state, train_state): 
        metric_strings = [f'{k}: {v}' for k, v in callback_state.metric.items()]
        print(f'epoch {callback_state.epoch} step {train_state.step}: loss: {callback_state.loss} {' '.join(metric_strings)}', flush=True)

class Trainer:

    def __init__(self, callbacks: list[Callback] | None = None):
        self._callbacks = callbacks or []
        self._callback_state = CallbackState()

    @staticmethod
    def _metric_to_python(metric:Metric | None) -> dict[str, float] | None:
        if metric is None:
            return None
        metric_values = metric.compute()
        return {k: float(v) for k, v in metric_values.items()}

    def _on_train_begin(self, train_state: TrainState) -> None:
        self._callback_state = CallbackState()
        for callback in self._callbacks:
            callback.on_train_begin(self._callback_state, train_state)

    def _on_train_end(self, train_state: TrainState, loss: float | jnp.ndarray, metric=None) -> None:
        self._callback_state.loss = float(loss)
        self._callback_state.metric = self._metric_to_python(metric)
        for callback in self._callbacks:
            callback.on_train_end(self._callback_state, train_state)

    def _on_epoch_begin(self, epoch: int, train_state: TrainState) -> None:
        self._callback_state.epoch = epoch 
        for callback in self._callbacks:
            callback.on_epoch_begin(self._callback_state, train_state)

    def _on_epoch_end(self, train_state: TrainState, loss: float | jnp.ndarray, metric=None) -> bool:
        self._callback_state.loss = float(loss)
        self._callback_state.metric = self._metric_to_python(metric)
        for callback in self._callbacks:
            callback.on_epoch_end(self._callback_state, train_state)
        return self._callback_state.stop_training

    def _on_step_begin(self, train_state: TrainState) -> None:
        for callback in self._callbacks:
            callback.on_step_begin(self._callback_state, train_state)

    def _on_step_end(self, train_state: TrainState, loss: float | jnp.ndarray, metric=None) -> bool:
        self._callback_state.loss = float(loss)
        self._callback_state.metric = self._metric_to_python(metric)
        for callback in self._callbacks:
            callback.on_step_end(self._callback_state, train_state)
        return self._callback_state.stop_training


class SupervisedTrainer(Trainer):

    def __init__(self, optimizer:GradientTransformation, loss: Callable, metric: Metric | None = None, callbacks: list[Callback] = None):
        super().__init__(callbacks)
        self.optimizer = optimizer
        self.loss = loss
        self.metric = metric


    def train(self, model: Module, x, y, num_epochs=10, batch_size=10, random_key=jr.key(0)):

        def _batch_loss_and_eval(model, metric, x, y):
            logits = model(x)
            jax.debug.callback(_log_batch_loss_and_eval, x, y, logits)
            loss_values = self.loss(logits, y)
            if metric is not None:
                metric = metric.update(logits, y)
            return jnp.mean(loss_values), metric

        @jit
        def _train_step(train_state, metric, x, y):
            (loss_value, metric), gradients = value_and_grad(_batch_loss_and_eval, has_aux=True)(train_state.model, metric, x, y)

            updates, optimizer_state = self.optimizer.update(gradients, train_state.optimizer_state, train_state.model)
            model = apply_updates(train_state.model, updates)

            return train_state.update(model, optimizer_state), loss_value, metric

        # This could probably be left to JAX
        x = jnp.array(x)
        y = jnp.array(y)

        metric = self.metric
        optimizer_state = self.optimizer.init(model)
        train_state = TrainState(jnp.int32(0), model, optimizer_state)

        self._on_train_begin(train_state)

        stop_training = False
        average_loss = jnp.float32(0.0)

        for epoch in range(num_epochs):
            self._on_epoch_begin(epoch, train_state)
            random_key, random_epoch = jr.split(random_key, 2)

            n_batches = x.shape[0]//batch_size
            indices = jr.permutation(random_epoch, x.shape[0])
            batched_indices = indices[ : n_batches*batch_size].reshape(-1, batch_size)

            accumulated_loss = jnp.float32(0.0)
            for batch_indices in batched_indices:
                train_state = train_state.next_step()
                self._on_step_begin(train_state)
                train_state, loss_value, metric = _train_step(train_state, metric, x[batch_indices], y[batch_indices])

                accumulated_loss += loss_value
                if self._on_step_end(train_state, loss_value, metric):
                    stop_training = True
                    break

            average_loss = accumulated_loss / train_state.step
            if metric is not None:
                scores = metric.compute()
            else:
                scores = None
            jax.debug.callback(_log_epoch, epoch, average_loss, scores)

            stop_training = self._on_epoch_end(train_state, average_loss, metric)
            if stop_training:
                break
            if epoch+1<num_epochs:
                if metric is not None:
                    metric = metric.reset()
                train_state = train_state.reset_step()

        self._on_train_end(train_state, average_loss, metric)

        return train_state 


class RLTrainer(Trainer):

    def __init__(self, environment, model, loss, optimizer, frame_shape, replay_buffer_size=1000000, update='soft', update_rate=0.00005, reward_when_truncated=True, summary_writer=None, callbacks=None):
        super().__init__(callbacks)
        self.environment = environment
        self.model = model
        self.loss = loss
        self.optimizer = optimizer
        self.frame_shape = frame_shape
        self.replay_buffer_size = replay_buffer_size

        if update == 'soft' and type(update_rate) is not float:
            raise ValueError('update_rate must be float when using soft updates')
        elif update == 'hard' and type(update_rate) is not int:
            raise ValueError('update_rate must be int when using hard updates')
        elif update not in ['soft', 'hard']:
            raise ValueError('unknown update type')

        self.update = update
        self.update_rate = update_rate
        self.reward_when_truncated = reward_when_truncated
        self.summary_writer = summary_writer

    def train(self, num_epochs=100, batch_size=32, epsilon_start=1.0, epsilon_end=0.1, epsilon_decay_rate=1e-6, discount_factor=0.99):

        def _select_action(state):
            epsilon = max(epsilon_end, epsilon_start - total_step_counter * epsilon_decay_rate)
            if epsilon > random():
                action = np.array(self.environment.action_space.sample())
            else:
                action = np.argmax(self.model(state[None, ...]), axis=1)[0]
            return action

        @jax.jit
        def _train_step(model, target_model, optimizer_state, transition_batch):
            def _batch_loss(model, states, actions, targets):
                all_quality_values = model(states)
                quality_values = jnp.take_along_axis(all_quality_values, actions[:, None], axis=1).squeeze()
                loss_values = self.loss(quality_values, targets)
                return jnp.mean(loss_values)

            next_quality_values = jnp.max(target_model(transition_batch.next_state), axis=1)

            targets = transition_batch.reward + ((1.0 - transition_batch.done) * discount_factor * next_quality_values)

            loss_value, gradients = value_and_grad(_batch_loss)(model, transition_batch.state, transition_batch.action, targets)
            updates, optimizer_state = self.optimizer.update(gradients, optimizer_state, model)
            model = apply_updates(model, updates)

            return model, optimizer_state, loss_value


        replay_buffer = ReplayBuffer(self.replay_buffer_size, self.frame_shape)
        target_model = tree_map(jnp.array, self.model)
        
        optimizer_state = self.optimizer.init(self.model)

        total_step_counter = 0
        loss_value = 0.0

        for epoch in range(num_epochs):
            frame, _ = self.environment.reset()
            state = replay_buffer.start_episode(frame)
            num_lives = self.environment.unwrapped.ale.lives()

            total_reward = 0

            for step_count in count():

                action = _select_action(state) 
                frame, reward, terminated, truncated, info = self.environment.step(action)
                total_step_counter += 1

                reward = np.clip(reward, -1.0, 1.0)
                total_reward += reward

                state = replay_buffer.add_step(action, reward, done, frame)

                if info['lives'] < num_lives:
                    done = np.array(1.0, dtype=np.float32)
                    num_lives = info['lives']
                else:
                    done = np.array(terminated or truncated if self.reward_when_truncated else terminated, dtype=np.float32)
                
                if len(replay_buffer) < batch_size:
                    continue

                transitions = replay_buffer.sample(batch_size) 
                transition_batch = tree_map(lambda *xs: np.stack(xs), *transitions)

                self.model, optimizer_state, loss_value = _train_step(self.model, target_model, optimizer_state, transition_batch)

                if self.update == 'soft':
                    target_model = tree_map(lambda a, b: a*(1-self.update_rate) + b*self.update_rate, target_model, self.model)
                elif total_step_counter % self.update_rate == 0:
                    target_model = tree_map(jnp.array, self.model)

                if terminated or truncated:
                    break


            for callback in self._callbacks:
                callback(self.model, epoch, loss_value, total_reward, total_step_counter)



def _log_batch_loss_and_eval(x, y, logits):
    logger.debug(f'x.shape: {x.shape} y.shape: {y.shape} logits.shape: {logits.shape}')

def _log_epoch(epoch, loss, scores):
    if scores is not None:
        score_strings = [f'{name}: {value:.4f}' for name, value in scores.items()]
        logger.info(f'epoch {epoch}: loss: {loss:.4f} '+', '.join(score_strings))
    else:
        logger.info(f'epoch {epoch}: loss: {loss:.4f}')
        
