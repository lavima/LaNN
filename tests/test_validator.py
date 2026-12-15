"""Unit tests for :mod:`lann.validator` (``HoldoutValidator``).

Most tests use a recording trainer and evaluator, so they check only the
splitting logic. The data is ``x = y = arange(n)``, so every row's value is
its original index, and the arrays a component receives show exactly which
indices it got.
"""
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from lann.evaluator import Evaluator, SupervisedEvaluator
from lann.modules import Linear
from lann.trainer import SupervisedTrainer, TrainState
from lann.validator import HoldoutResult, HoldoutValidator, Validator
from helpers import mse

N = 50


class RecordingTrainer:
    def __init__(self):
        self.calls = []

    def train(self, model, x, y, **kwargs):
        self.calls.append((np.asarray(x), np.asarray(y), kwargs))
        return TrainState(model, None)


class RecordingEvaluator(Evaluator):
    def __init__(self):
        self.calls = []

    def evaluate(self, model, x, y):
        self.calls.append(np.asarray(x))
        return {"n": float(x.shape[0])}


def data(n=N):
    idx = jnp.arange(n, dtype=jnp.float32)[:, None]
    return idx, idx


def run(**kwargs):
    trainer, evaluator = RecordingTrainer(), RecordingEvaluator()
    x, y = data()
    result = HoldoutValidator(trainer, evaluator).validate(Linear(num_in=1, num_out=1), x, y, **kwargs)
    train_ids = trainer.calls[0][0][:, 0].astype(int)
    eval_ids = [c[:, 0].astype(int) for c in evaluator.calls]
    return result, trainer, train_ids, eval_ids


def test_validator_is_abstract():
    """Validator cannot be instantiated directly."""
    with pytest.raises(TypeError):
        Validator()


def test_fraction_split_sizes():
    """Defaults 0.2/0.2 on 50 rows: val 10, test 10, train 30."""
    result, _, train_ids, (tr_eval, val_ids, test_ids) = run()
    assert (len(train_ids), len(val_ids), len(test_ids)) == (30, 10, 10)
    assert result.val_scores == {"n": 10.0} and result.test_scores == {"n": 10.0}


def test_splits_are_disjoint_and_complete():
    """Every row ends up in exactly one split."""
    _, _, train_ids, (_, val_ids, test_ids) = run()
    all_ids = np.concatenate([train_ids, val_ids, test_ids])
    assert sorted(all_ids) == list(range(N))


def test_train_scores_use_training_rows():
    """The first evaluation uses the same rows as training, with x and y
    sliced consistently."""
    _, trainer, train_ids, (tr_eval, _, _) = run()
    np.testing.assert_array_equal(train_ids, tr_eval)
    np.testing.assert_array_equal(trainer.calls[0][0], trainer.calls[0][1])


def test_no_shuffle_takes_contiguous_blocks():
    """With shuffle=False, val = first block, test = next block, train = rest."""
    _, _, train_ids, (_, val_ids, test_ids) = run(shuffle=False)
    assert list(val_ids) == list(range(0, 10))
    assert list(test_ids) == list(range(10, 20))
    assert list(train_ids) == list(range(20, N))


def test_shuffle_is_deterministic_given_key():
    """The same random_key gives the same split; another key gives a different one."""
    a = run(random_key=jr.key(1))[2]
    b = run(random_key=jr.key(1))[2]
    c = run(random_key=jr.key(2))[2]
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_explicit_indices():
    """Pre-split indices are used as given (fractions are ignored)."""
    _, _, train_ids, (_, val_ids, test_ids) = run(
        train_indices=jnp.arange(0, 5), val_indices=jnp.arange(5, 7), test_indices=jnp.arange(7, 10))
    assert list(train_ids) == [0, 1, 2, 3, 4]
    assert list(val_ids) == [5, 6] and list(test_ids) == [7, 8, 9]


def test_trainer_kwargs_forwarded():
    """Unknown keyword arguments are passed on to trainer.train."""
    _, trainer, _, _ = run(num_epochs=7, batch_size=3)
    assert trainer.calls[0][2] == {"num_epochs": 7, "batch_size": 3}


@pytest.mark.parametrize("val,test", [(0.0, 0.2), (1.0, 0.2), (0.2, 0.0), (0.2, 1.5), (0.5, 0.5), (0.7, 0.4)])
def test_invalid_fractions_rejected(val, test):
    """Each fraction must be in (0, 1) and so must their sum."""
    with pytest.raises(ValueError):
        run(val_fraction=val, test_fraction=test)


def test_no_split_information_rejected():
    """Without usable fractions or a full set of indices, ValueError is raised."""
    with pytest.raises(ValueError, match="Provide either"):
        run(val_fraction=None)


def test_result_type():
    """validate returns a HoldoutResult holding the TrainState from the trainer."""
    result = run()[0]
    assert isinstance(result, HoldoutResult)
    assert isinstance(result.train_state, TrainState)


@pytest.mark.parametrize("given,derived", [
    (("val", "test"), "train"),
    (("train", "val"), "test"),
    (("train", "test"), "val"),
])
def test_missing_split_is_the_remaining_rows(given, derived):
    """With index sets for two of the three splits, the third split is every
    row not used by the other two (in ascending order), and the explicit sets
    are used as given."""
    explicit = {"train": jnp.arange(20, 30), "val": jnp.arange(0, 5), "test": jnp.arange(5, 10)}
    _, _, train_ids, (_, val_ids, test_ids) = run(**{f"{k}_indices": explicit[k] for k in given})
    got = {"train": list(train_ids), "val": list(val_ids), "test": list(test_ids)}
    for k in given:
        assert got[k] == list(np.asarray(explicit[k]))
    used = set().union(*(got[k] for k in given))
    assert got[derived] == [i for i in range(N) if i not in used]


def test_end_to_end_with_real_components(linear_regression_data):
    """Integration: real SupervisedTrainer and SupervisedEvaluator learn a
    noiseless regression, so the losses on all three splits are tiny."""
    x, y, _ = linear_regression_data
    v = HoldoutValidator(SupervisedTrainer(optax.sgd(0.1), mse), SupervisedEvaluator(mse))
    r = v.validate(Linear(num_in=3, num_out=1), x, y, num_epochs=40, batch_size=8)
    for scores in (r.train_scores, r.val_scores, r.test_scores):
        assert scores["loss"] < 1e-3
