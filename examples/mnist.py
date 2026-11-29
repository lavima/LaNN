import logging
import jax
import jax.numpy as jnp
import jax.random as jr

from jax.tree import flatten
from optax import adam
from optax.losses import softmax_cross_entropy_with_integer_labels

from lann.datasets import load_mnist
from lann.metrics import PrecisionRecallFMeasure, Accuracy, Metrics
from lann.modules import Linear, LinearActivation, Conv, MaxPool, Flatten, Sequence
from lann.activation import relu, sigmoid
from lann.trainer import SupervisedTrainer, PrintEpochCallback
from lann.evaluator import SupervisedEvaluator
from lann.validator import HoldoutValidator

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

random_key = jr.key(13)

random_key, random_linear1, random_linear2, random_linear3, random_conv1, random_conv2 = jr.split(random_key, 6)

(train_images, train_labels), (test_images, test_labels) = load_mnist()

model = Sequence([
    Conv(num_channels_in=1, num_channels_out=8, window_size=(3, 3), random_key=random_conv1),
    MaxPool(),
    Conv(num_channels_in=8, num_channels_out=8, window_size=(3, 3), random_key=random_conv2),
    MaxPool(),
    Flatten(),
    LinearActivation(num_in=392, num_out=196, activation=relu, random_key=random_linear1),
    LinearActivation(num_in=196, num_out=98, activation=relu, random_key=random_linear2),
    Linear(num_in=98, num_out=10, random_key=random_linear3)])

optimizer = adam(1e-3)

metric = Metrics([Accuracy(), PrecisionRecallFMeasure(num_classes=10, average='micro')])

trainer = SupervisedTrainer(optimizer, softmax_cross_entropy_with_integer_labels, metric, callbacks=[PrintEpochCallback()])
evaluator = SupervisedEvaluator(softmax_cross_entropy_with_integer_labels, metric)
validator = HoldoutValidator(trainer, evaluator)

results = validator.validate(model, train_images, train_labels, num_epochs=10, batch_size=100)
print(results)
