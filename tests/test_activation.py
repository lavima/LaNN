"""Unit tests for :mod:`lann.activation`.

Every activation is compared against an independent reference (NumPy or
``jax.nn``) and checked for the properties the rest of the library relies on:
shape preservation, numerical stability and compatibility with ``jax.jit``
and ``jax.grad``.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lann import activation

X = jnp.array([[-3.0, -0.5, 0.0, 0.5, 3.0], [10.0, -10.0, 1.0, 2.0, -1.0]])


class TestSigmoid:
    def test_matches_reference_formula(self):
        """sigmoid(x) must equal 1 / (1 + exp(-x)) element-wise."""
        expected = 1.0 / (1.0 + np.exp(-np.asarray(X)))
        np.testing.assert_allclose(activation.sigmoid(X), expected, rtol=1e-6)

    def test_zero_maps_to_one_half(self):
        """The midpoint of the logistic curve is 0.5 at x = 0."""
        assert float(activation.sigmoid(jnp.array(0.0))) == pytest.approx(0.5)

    def test_output_range_and_shape(self):
        """Output lies in [0, 1] (it saturates to exactly 0 or 1 in float32
        for large |x|) and keeps the input shape."""
        out = activation.sigmoid(jnp.linspace(-50, 50, 101))
        assert out.shape == (101,)
        assert bool(jnp.all((out >= 0) & (out <= 1)))

    def test_works_under_jit_and_grad(self):
        """The debug callback inside sigmoid must not break tracing. The
        derivative at 0 is sigmoid(0) * (1 - sigmoid(0)) = 0.25."""
        jitted = jax.jit(activation.sigmoid)
        np.testing.assert_allclose(jitted(X), activation.sigmoid(X), rtol=1e-6)
        assert float(jax.grad(activation.sigmoid)(0.0)) == pytest.approx(0.25)


class TestSoftmax:
    def test_rows_sum_to_one(self):
        """Softmax is computed over the last axis, so each row sums to 1."""
        np.testing.assert_allclose(jnp.sum(activation.softmax(X), axis=-1), 1.0, rtol=1e-6)

    def test_matches_jax_nn_softmax(self):
        """Result must agree with the reference implementation in jax.nn."""
        np.testing.assert_allclose(activation.softmax(X), jax.nn.softmax(X, axis=-1), rtol=1e-6)

    def test_shift_invariance(self):
        """softmax(x + c) == softmax(x) for any constant c added to a row."""
        np.testing.assert_allclose(activation.softmax(X + 123.0), activation.softmax(X), rtol=1e-5)

    def test_numerically_stable_for_large_inputs(self):
        """Subtracting the row max prevents exp overflow: [1000, 1000] gives
        [0.5, 0.5] instead of NaN."""
        out = activation.softmax(jnp.array([[1000.0, 1000.0]]))
        np.testing.assert_allclose(out, [[0.5, 0.5]])

    def test_one_dimensional_input(self):
        """A 1-D vector is treated as a single row."""
        out = activation.softmax(jnp.array([0.0, 0.0, 0.0, 0.0]))
        np.testing.assert_allclose(out, [0.25] * 4)


class TestElementwise:
    def test_tanh(self):
        """tanh matches numpy.tanh."""
        np.testing.assert_allclose(activation.tanh(X), np.tanh(np.asarray(X)), rtol=1e-6)

    def test_relu(self):
        """relu zeros negatives and keeps positives (and zero) unchanged."""
        np.testing.assert_array_equal(
            activation.relu(jnp.array([-2.0, -0.0, 0.0, 3.5])), [0.0, 0.0, 0.0, 3.5])

    def test_relu_preserves_integer_dtype(self):
        """jnp.maximum(x, 0) keeps the input's dtype for integer arrays."""
        assert activation.relu(jnp.array([-1, 2])).dtype == jnp.int32

    def test_linear_is_identity(self):
        """linear returns its input object unchanged."""
        assert activation.linear(X) is X
