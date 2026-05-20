import logging
import jax
import numpy as np
import jax.random as jr
import jax.numpy as jnp

from abc import ABC, abstractmethod
from typing import Callable

from .metrics import Metric
from .modules import Module

logger = logging.getLogger(__name__)

class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, model: Module, **args) -> dict[str, float]: 
        raise NotImplementedError('Subclass must implement the evaluate method')

class SupervisedEvaluator(Evaluator):
    def __init__(self, loss: Callable, metric: Metric | None = None):
        self.loss = loss
        self.metric = metric

    def evaluate(self, model: Module, x, y) -> dict[str, float]:
        logits = model(x)
        result = {'loss': float(jnp.mean(self.loss(logits, y)))}
        
        if self.metric is None:
            return result

        metric = self.metric.reset().update(logits, y)
        result.update({k: float(v) for k, v in metric.compute().items()})

        return result

