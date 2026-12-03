"""Unit tests for :mod:`lann.evaluator`.

``SupervisedEvaluator.evaluate(model, x, y)`` returns
``{'loss': mean(loss(model(x), y)), **metric scores}``, all as Python floats.
"""
import jax.numpy as jnp
import pytest

from lann.evaluator import Evaluator, SupervisedEvaluator
from lann.metrics import Accuracy, Metrics, PrecisionRecallFMeasure
from lann.modules import Linear
from helpers import mse


def ones_model(num_in=2):
    """Linear model with all-ones weights and zero bias: y = sum(x)."""
    return Linear(num_in=num_in, num_out=1, init_weights=lambda k, s, d=None: jnp.ones(s))


X = jnp.array([[1.0, 1.0], [-1.0, -2.0], [0.5, 0.0], [-0.5, 0.0]])  # outputs 2, -3, 0.5, -0.5
Y = jnp.array([[1.0], [0.0], [0.0], [0.0]])


def test_evaluator_is_abstract():
    """Evaluator cannot be instantiated without implementing evaluate."""
    with pytest.raises(TypeError):
        Evaluator()


def test_loss_only():
    """Without a metric only the mean loss is returned.
    Squared errors: (2-1)^2, 9, 0.25, 0.25 -> mean 10.5/4."""
    out = SupervisedEvaluator(mse).evaluate(ones_model(), X, Y)
    assert out == {"loss": pytest.approx(10.5 / 4)}
    assert isinstance(out["loss"], float)


def test_with_metric():
    """Metric scores are merged into the result. Predictions (logit > 0):
    1, 0, 1, 0 vs labels 1, 0, 0, 0 -> accuracy 3/4."""
    out = SupervisedEvaluator(mse, Accuracy()).evaluate(ones_model(), X, Y)
    assert set(out) == {"loss", "accuracy"}
    assert out["accuracy"] == pytest.approx(0.75)
    assert all(isinstance(v, float) for v in out.values())


def test_metric_is_reset_between_calls():
    """Repeated evaluation gives the same scores, because the metric is reset
    every time and does not accumulate."""
    ev = SupervisedEvaluator(mse, Accuracy())
    first = ev.evaluate(ones_model(), X, Y)
    second = ev.evaluate(ones_model(), X, Y)
    assert first == second


def test_metric_collection():
    """A Metrics collection contributes all member scores."""
    ev = SupervisedEvaluator(mse, Metrics([Accuracy(), PrecisionRecallFMeasure()]))
    out = ev.evaluate(ones_model(), X, Y)
    assert set(out) == {"loss", "accuracy", "precision", "recall", "fmeasure"}
    assert out["precision"] == pytest.approx(0.5) and out["recall"] == pytest.approx(1.0)
