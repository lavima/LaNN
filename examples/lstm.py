import logging
import jax
import jax.numpy as jnp
import jax.random as jr

from jax import jit, value_and_grad
from jax.lax import scan
from jax.tree import flatten
from optax import adam, apply_updates
from optax.losses import softmax_cross_entropy_with_integer_labels
from sklearn.datasets import make_classification

from lann.metrics import PrecisionRecallFMeasure, Accuracy, Metrics
from lann.modules import Sequential, LSTMCell, RNN, LastStep, Linear
from lann.activation import relu, sigmoid
from lann.trainer import SupervisedTrainer
from lann.evaluator import SupervisedEvaluator
from lann.validator import HoldoutValidator


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

random_key = jr.key(13)

random_key, random_linear1, random_linear2, random_linear3, random_conv1, random_conv2 = jr.split(random_key, 6)

random_key, random_x, random_y = jr.split(random_key, 3)

x, y = make_classification(n_samples=10000, n_features=64*7, n_classes=4, n_informative=94)
x = x.reshape(10000, 64, 7)
y = y.astype(jnp.int8)

model = Sequential([
    RNN(LSTMCell(num_features_in=7, num_features_hidden=10)),
    # RNN(LSTMCell(num_features_in=10, num_features_hidden=10)),
    LastStep(),
    Linear(num_in=10, num_out=4, random_key=random_linear1) 
    ])

params, treedef = flatten(model)
print(treedef)
print(params)

optimizer = adam(1e-3)

metric = Metrics([Accuracy(), PrecisionRecallFMeasure(num_classes=10, average='macro')])
trainer = SupervisedTrainer(optimizer, softmax_cross_entropy_with_integer_labels, metric=metric)
evaluator = SupervisedEvaluator(softmax_cross_entropy_with_integer_labels, metric=metric)
validator = HoldoutValidator(trainer, evaluator)

result = validator.validate(model, x, y, num_epochs=200, batch_size=50)
print(result)
