import jax
import jax.numpy as jnp
import jax.random as jr

from abc import ABC, abstractmethod

from .utils import dot_dict
from .trainer import Trainer, SupervisedTrainer
from .evaluator import Evaluator, SupervisedEvaluator
from .iterator import NHoldout

ExperimentResults = dot_dict

class Experiment(ABC):

    def __init__(self, *, trainer: Trainer, evaluator: Evaluator):
        self.trainer = trainer
        self.evaluator = evaluator

    @abstractmethod
    def run(self, **kwargs) -> ExperimentResults:
        raise NotImplementedException('Subclasses must implement run')

    def save(self, path: str | None = None) -> None:
        return None

class SupervisedExperiment(Experiment):
    def __init__(self, *, inputs, targets, iterator=NHoldout(num_repetitions=1), **kwargs):
        super().__init__(**kwargs)
        self.inputs = inputs
        self.targets = targets
        self.iterator = iterator

    def run(self, **kwargs) -> ExperimentResults:
        for train_inputs, train_targets in self.iterator.split(self.inputs, self.outputs):
            pass

