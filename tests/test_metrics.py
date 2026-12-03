"""Unit tests for :mod:`lann.metrics`.

Metrics follow a functional-style protocol: ``reset()`` / ``update(logits, y)``
return the metric (so they can be threaded through ``jit``), ``compute()``
returns a dict of scores, and ``_SummedState`` subclasses can ``merge`` two
states or ``reduce`` a stacked (per-device) state by summing over axis 0.

Classification rule used by Accuracy and PrecisionRecallFMeasure:
* logits with a single output column -> binary, predicted 1 iff logit > 0
* otherwise -> argmax over axis 1
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lann.metrics import Accuracy, Metric, Metrics, PrecisionRecallFMeasure
from helpers import known_bug


def onehot_logits(preds, num_classes):
    """Logits whose argmax equals ``preds``."""
    return jax.nn.one_hot(jnp.asarray(preds), num_classes)


def binary_logits(preds):
    """(n, 1) logits that classify as ``preds`` (1 -> +1.0, 0 -> -1.0)."""
    return jnp.where(jnp.asarray(preds)[:, None] == 1, 1.0, -1.0)


def scores(metric):
    return {k: float(v) for k, v in metric.compute().items()}


class TestMetricBase:
    def test_base_class_cannot_be_used_directly(self):
        """Metric.__init__ calls reset(), which is abstract."""
        with pytest.raises(NotImplementedError):
            Metric()

    def test_batch_update_resets_first(self):
        """batch_update == reset().update(...), so earlier counts are discarded."""
        a = Accuracy().update(onehot_logits([0, 0], 2), jnp.array([1, 1]))
        a = a.batch_update(onehot_logits([1], 2), jnp.array([1]))
        assert scores(a) == {"accuracy": 1.0}


class TestAccuracy:
    def test_multiclass(self):
        """argmax predictions: 3 of 4 correct."""
        a = Accuracy().update(onehot_logits([0, 1, 2, 2], 3), jnp.array([0, 1, 2, 0]))
        assert scores(a)["accuracy"] == pytest.approx(0.75)

    def test_binary_with_column_labels(self):
        """Binary mode thresholds the logits at 0. Labels must be (n, 1)."""
        logits = jnp.array([[2.0], [-1.0], [0.5], [-3.0]])
        a = Accuracy().update(logits, jnp.array([[1], [0], [0], [0]]))
        assert scores(a)["accuracy"] == pytest.approx(0.75)

    def test_threshold_is_strictly_greater_than_zero(self):
        """A logit of exactly 0 is classified as 0."""
        a = Accuracy().update(jnp.array([[0.0]]), jnp.array([[0]]))
        assert scores(a)["accuracy"] == 1.0

    def test_accumulates_across_updates(self):
        """Counts accumulate: (2/2 + 0/2) -> 0.5."""
        a = Accuracy()
        a = a.update(onehot_logits([0, 1], 2), jnp.array([0, 1]))
        a = a.update(onehot_logits([0, 1], 2), jnp.array([1, 0]))
        assert float(a.num_correct) == 2 and float(a.num_total) == 4
        assert scores(a)["accuracy"] == 0.5

    def test_reset(self):
        """reset() zeroes both counters."""
        a = Accuracy().update(onehot_logits([0], 2), jnp.array([0])).reset()
        assert float(a.num_correct) == 0 and float(a.num_total) == 0

    def test_update_inside_jit(self):
        """The metric can be threaded through jit as a pytree."""
        step = jax.jit(lambda m, l, y: m.update(l, y))
        a = step(Accuracy(), onehot_logits([0, 1, 1], 2), jnp.array([0, 1, 0]))
        assert isinstance(a, Accuracy)
        assert scores(a)["accuracy"] == pytest.approx(2 / 3)

    def test_merge(self):
        """merge adds the counters of two states."""
        a = Accuracy().update(onehot_logits([0], 2), jnp.array([0]))
        b = Accuracy().update(onehot_logits([0, 1, 0], 2), jnp.array([1, 1, 1]))
        assert scores(a.merge(b))["accuracy"] == pytest.approx(2 / 4)

    def test_reduce_stacked_device_states(self):
        """reduce sums a leading device axis (e.g. after pmap/shard_map)."""
        a = Accuracy().update(onehot_logits([0, 0], 2), jnp.array([0, 0]))
        b = Accuracy().update(onehot_logits([0, 0], 2), jnp.array([1, 1]))
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs), a, b)
        assert scores(stacked.reduce())["accuracy"] == 0.5

    @known_bug("BUG-07", "binary logits (n,1) with labels (n,) broadcast to (n,n) and give a wrong accuracy")
    def test_binary_with_flat_labels_is_correct_or_rejected(self):
        """Predictions [1, 1] vs labels [1, 0] are 50% accurate. With flat
        labels the comparison silently broadcasts (n,1) == (n,) to an (n,n)
        matrix and reports 100%. Correct behaviour is to compute 0.5 or to
        raise a clear error."""
        try:
            a = Accuracy().update(binary_logits([1, 1]), jnp.array([1, 0]))
        except (ValueError, TypeError):
            return
        assert scores(a)["accuracy"] == pytest.approx(0.5)


class TestPrecisionRecallFMeasureBinary:
    # preds:  1  0  1  0  1
    # labels: 1  1  0  0  1   ->  TP=2, FP=1, FN=1
    LOGITS = jnp.array([[2.0], [-1.0], [3.0], [-2.0], [1.0]])
    Y = jnp.array([[1], [1], [0], [0], [1]])

    def test_single_batch(self):
        """P = 2/3, R = 2/3, F1 = 2/3."""
        m = PrecisionRecallFMeasure().update(self.LOGITS, self.Y)
        assert (float(m.true_positives), float(m.false_positives), float(m.false_negatives)) == (2, 1, 1)
        s = scores(m)
        assert s["precision"] == pytest.approx(2 / 3)
        assert s["recall"] == pytest.approx(2 / 3)
        assert s["fmeasure"] == pytest.approx(2 / 3)

    def test_two_column_logits(self):
        """With 2-column logits, argmax is used and class 1 is the positive class."""
        logits = onehot_logits([1, 0, 1, 0, 1], 2)
        m = PrecisionRecallFMeasure().update(logits, self.Y[:, 0])
        assert scores(m)["precision"] == pytest.approx(2 / 3)

    def test_works_under_jit(self):
        """update can be traced."""
        m = jax.jit(lambda m, l, y: m.update(l, y))(PrecisionRecallFMeasure(), self.LOGITS, self.Y)
        assert scores(m)["recall"] == pytest.approx(2 / 3)

    @known_bug("BUG-04", "binary/macro PRF overwrite counts on every update instead of accumulating")
    def test_accumulates_across_updates(self):
        """Splitting the data into two batches must give the same result as one
        batch. SupervisedTrainer calls update once per mini-batch."""
        m = PrecisionRecallFMeasure()
        m = m.update(self.LOGITS[:3], self.Y[:3])
        m = m.update(self.LOGITS[3:], self.Y[3:])
        assert (float(m.true_positives), float(m.false_positives), float(m.false_negatives)) == (2, 1, 1)

    @known_bug("BUG-06", "F-beta uses beta instead of beta**2 in the denominator")
    def test_f_beta(self):
        """F_beta = (1 + b^2) P R / (b^2 P + R). With P = 1/2, R = 1/3 and b = 2:
        5 * (1/6) / (2 + 1/3) = 0.35714..."""
        logits = binary_logits([1, 1, 0, 0])
        y = jnp.array([[1], [0], [1], [1]])
        s = scores(PrecisionRecallFMeasure(beta=2.0).update(logits, y))
        assert s["precision"] == pytest.approx(0.5) and s["recall"] == pytest.approx(1 / 3)
        assert s["fmeasure"] == pytest.approx(5 * (1 / 6) / (4 * 0.5 + 1 / 3))

    def test_no_positive_predictions_gives_nan_precision(self):
        """Characterisation: with no predicted positives, precision is 0/0 = NaN
        (no zero_division handling). Documented in KNOWN_ISSUES.md."""
        s = scores(PrecisionRecallFMeasure().update(binary_logits([0, 0]), jnp.array([[1], [0]])))
        assert np.isnan(s["precision"])


class TestPrecisionRecallFMeasureMulticlass:
    # preds:  0 1 2 1
    # labels: 0 1 2 2
    # per class c0: TP1 FP0 FN0 | c1: TP1 FP1 FN0 | c2: TP1 FP0 FN1
    LOGITS = onehot_logits([0, 1, 2, 1], 3)
    Y = jnp.array([0, 1, 2, 2])

    def test_micro_equals_accuracy(self):
        """For single-label multi-class data, micro P = R = F1 = accuracy (3/4)."""
        m = PrecisionRecallFMeasure(num_classes=3, average="micro")
        m = m.update(self.LOGITS, self.Y)
        for v in scores(m).values():
            assert v == pytest.approx(0.75)

    def test_micro_accumulates(self):
        """Micro averaging accumulates across updates."""
        m = PrecisionRecallFMeasure(num_classes=3, average="micro")
        m = m.update(self.LOGITS[:2], self.Y[:2]).update(self.LOGITS[2:], self.Y[2:])
        assert float(m.true_positives) == 3 and float(m.false_positives) == 1

    def test_macro_state_shapes(self):
        """Macro keeps one counter per class."""
        m = PrecisionRecallFMeasure(num_classes=3, average="macro")
        assert m.true_positives.shape == (3,)

    def test_macro_true_and_false_positives(self):
        """Per-class TP and FP are correct (these use the predicted class)."""
        m = PrecisionRecallFMeasure(num_classes=3, average="macro").update(self.LOGITS, self.Y)
        np.testing.assert_array_equal(m.true_positives, [1, 1, 1])
        np.testing.assert_array_equal(m.false_positives, [0, 1, 0])

    @known_bug("BUG-05", "macro false negatives count wrong predictions not of class c instead of (y==c & pred!=c)")
    def test_macro_false_negatives_and_scores(self):
        """FN_c must count samples whose true label is c but were predicted as
        something else: [0, 0, 1]. Then macro P = (1 + 1/2 + 1)/3 and macro
        R = (1 + 1 + 1/2)/3."""
        m = PrecisionRecallFMeasure(num_classes=3, average="macro").update(self.LOGITS, self.Y)
        np.testing.assert_array_equal(m.false_negatives, [0, 0, 1])
        s = scores(m)
        assert s["precision"] == pytest.approx(2.5 / 3)
        assert s["recall"] == pytest.approx(2.5 / 3)

    def test_invalid_configuration_raises(self):
        """An unknown average for num_classes > 2 is rejected at construction
        (reset is called from __init__)."""
        with pytest.raises(ValueError, match="Incompatible"):
            PrecisionRecallFMeasure(num_classes=3, average="weighted")


class TestMetricsCollection:
    def test_compute_merges_all_scores(self):
        """Metrics combines the score dicts of its members."""
        m = Metrics([Accuracy(), PrecisionRecallFMeasure()])
        m = m.update(binary_logits([1, 0, 1, 0, 1]), TestPrecisionRecallFMeasureBinary.Y)
        assert set(scores(m)) == {"accuracy", "precision", "recall", "fmeasure"}
        assert scores(m)["accuracy"] == pytest.approx(3 / 5)

    def test_reset_propagates(self):
        """reset() resets every member metric."""
        m = Metrics([Accuracy()]).update(onehot_logits([0], 2), jnp.array([0])).reset()
        assert float(m.metrics[0].num_total) == 0

    def test_inside_jit(self):
        """The collection is a pytree (its list of metrics is a child)."""
        m = jax.jit(lambda m, l, y: m.update(l, y))(Metrics([Accuracy()]), onehot_logits([0, 1], 2), jnp.array([0, 0]))
        assert scores(m)["accuracy"] == 0.5

    @known_bug("BUG-08", "Metrics does not implement merge()/reduce()", raises=NotImplementedError)
    def test_merge(self):
        """A collection should merge member-wise like its members do."""
        a = Metrics([Accuracy()]).update(onehot_logits([0], 2), jnp.array([0]))
        b = Metrics([Accuracy()]).update(onehot_logits([0], 2), jnp.array([1]))
        assert scores(a.merge(b))["accuracy"] == 0.5
