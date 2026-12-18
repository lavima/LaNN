import jax 
import jax.numpy as jnp
import jax.random as jr

from typing import TypeVar, Generic, Any
from jax.typing import ArrayLike

from .modules import Module
from .trainer import Trainer, TrainState
from .evaluator import Evaluator

class NHoldout():
    def __init__(self, val_fraction: float = 0.2, num_repetitions: int = 1, shuffle: bool = True, random_key: jax.Array=jr.key(0)):
        if not (0.0 < val_fraction < 1.0):
            raise ValueError('The val fraction must be in the range (0, 1)')
        self.val_fraction = val_fraction
        self.num_repetitions = num_repetitions
        self.shuffle = shuffle
        self.random_key = random_key

    def split(self, x, y):
        all_indices = jnp.arange(x.shape[0]) 
        for i in range(self.num_repetitions):
            num_val = int(x.shape[0] * val_fraction)
            num_train = x.shape[0] - num_val

            if shuffle:
                indices = jr.permutation(random_key, all_indices)

            train_indices = indices[:num_train]
            val_indices = indices[num_train:]
            
            yield train_indices, val_indices


