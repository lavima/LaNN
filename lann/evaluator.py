import logging
import jax.numpy as jnp

from abc import ABC, abstractmethod
from typing import Callable

from .utils import dot_dict
from .metrics import Metric
from .modules import Module

logger = logging.getLogger(__name__)

EvaluateResults = dot_dict

class Evaluator(ABC):
    @abstractmethod
    def evaluate(self, model: Module, **kwargs) -> EvaluateResult: 
        raise NotImplementedError('Subclass must implement the evaluate method')

class SupervisedEvaluator(Evaluator):
    def __init__(self, loss: Callable, metric: Metric | None = None):
        self.loss = loss
        self.metric = metric

        @jax.jit
        def _batch_eval(model, metric, x, y):
            logits = model(x)
            jax.debug.callback(_log_batch_eval, x, y, logits)
            losses = self.loss(logits, y)
            if metric is not None:
                metric = metric.update(logits, y)
            return losses, metric
        self._batch_eval = _batch_eval

        @jax.jit
        def _batch_sum(model, metric, x, y):
            losses, metric = _batch_eval(model, metric, x, y)
            return jnp.sum(losses), metric
        self._batch_sum = _batch_sum

    def evaluate(self, model: Module, x, y, batch_size=10) -> dict[str, float]:
        metric = self.metric.reset()
        loss_total = 0.0
        for batch_index in range(0, x.shape[0], batch_size):
            batch_slice = slice(batch_index, batch_index+batch_size)
            loss_sum, metric = _batch_sum(model, metric, x, y)
            loss_total += loss_sum
        result = EvaluateResults({'loss': float(loss_total / x.shape[0])})
        if metric is not None:
            result.update({k: float(v) for k, v in metric.compute().items()})

        return result

def _log_batch_eval(x, y, logits):
    logger.debug(f'x.shape: {x.shape} y.shape: {y.shape} logits.shape: {logits.shape}')

