import jax 
import jax.numpy as jnp
import jax.random as jr

from dataclasses import dataclass
from abc import ABC, abstractmethod 
from typing import TypeVar, Generic, Any
from jax.typing import ArrayLike

from .modules import Module
from .trainer import Trainer, TrainState
from .evaluator import Evaluator

T = TypeVar('T')

class Validator(ABC, Generic[T]):
    @abstractmethod
    def validate(self, model: Module, *args, **kwargs) -> T:
        raise NotImplementedError('Validator subclass must implement validate')

@dataclass
class HoldoutResult:
    train_state: TrainState
    train_scores: dict[str, float]
    val_scores: dict[str, float]
    test_scores: dict[str, float]

class HoldoutValidator(Validator[HoldoutResult]):
    def __init__(self, trainer:Trainer, evaluator:Evaluator):
        self.trainer = trainer
        self.evaluator = evaluator

    def validate(
            self, 
            model: Module, 
            x, y, 
            val_fraction: float | None = 0.2, 
            test_fraction: float | None = 0.2,
            train_indices: ArrayLike | None = None, 
            val_indices: ArrayLike | None = None, 
            test_indices: ArrayLike | None = None, 
            shuffle: bool = True,
            random_key: jax.Array=jr.key(0),
            **trainer_kwargs):
             
        if test_indices is not None and val_indices is not None and train_indices is not None:
            pass
        elif train_indices is not None and val_indices is not None and test_indices is None:
            all_indices = jnp.arange(x.shape[0])
            test_indices = all_indices[~jnp.isin(all_indices, jnp.concat((train_indices, val_indices), axis=0))]
        elif train_indices is not None and val_indices is None and test_indices is not None:
            all_indices = jnp.arange(x.shape[0])
            val_indices = all_indices[~jnp.isin(all_indices, jnp.concat((train_indices, test_indices), axis=0))]
        elif train_indices is None and val_indices is not None and test_indices is not None:
            all_indices = jnp.arange(x.shape[0])
            train_indices = all_indices[~jnp.isin(all_indices, jnp.concat((val_indices, test_indices), axis=0))]
        elif val_fraction is not None and test_fraction is not None:
            if not (0.0 < val_fraction < 1.0):
                raise ValueError('The val fraction must be in the range (0, 1)')
            if not (0.0 < test_fraction < 1.0):
                raise ValueError('The test fraction must be in the range (0, 1)')
            if not (0.0 < val_fraction+test_fraction < 1.0):
                raise ValueError('The sum of the specified fractions must be in the range (0, 1)')

            available_indices = jnp.arange(x.shape[0]) 
            num_val = int(x.shape[0] * val_fraction)
            num_test = int(x.shape[0] * test_fraction)
            if shuffle:
                available_indices = jr.permutation(random_key, available_indices)
            val_indices = available_indices[:num_val]
            test_indices = available_indices[num_val:num_val+num_test]
            train_indices = available_indices[num_val+num_test:]
        elif train_indices is None or val_indices is None or test_indices is None:
            raise ValueError('Provide either val_fraction and test_fraction or pre-split indices')

        train_state = self.trainer.train(model, x[train_indices], y[train_indices], **trainer_kwargs)
        return HoldoutResult(
            train_state = train_state,
            train_scores = self.evaluator.evaluate(train_state.model, x[train_indices], y[train_indices]),
            val_scores = self.evaluator.evaluate(train_state.model, x[val_indices], y[val_indices]),
            test_scores = self.evaluator.evaluate(train_state.model, x[test_indices], y[test_indices]))


