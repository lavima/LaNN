"""Unit tests for :mod:`lann.modules`.

Covers every module (Linear, LinearActivation, Conv, LSTMCell, RNN, MaxPool,
Flatten, Relu, Sequential) and the ``iter_modules`` traversal helper. Outputs
are compared with independent NumPy/JAX reference computations, and
pytree behaviour (static vs. trainable attributes) is checked because the
optimizer and jit depend on it.
"""
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import optax
import pytest

from lann import initializers
from lann.activation import relu, sigmoid, tanh
from lann.modules import (Conv, Flatten, Linear, LinearActivation, LSTMCell, MaxPool, Module, Relu, RNN,
                          Sequential, iter_modules)
from helpers import mse


def ones_init(key, shape, dtype=None):
    """Deterministic initializer used to make expected outputs easy to compute."""
    return jnp.ones(shape, dtype=dtype or jnp.float32)


class TestLinear:
    def test_shapes(self, key):
        """weights are (num_in, num_out), bias is (num_out,) and the output
        is (batch, num_out)."""
        m = Linear(num_in=3, num_out=5, random_key=key)
        assert m.weights.shape == (3, 5) and m.bias.shape == (5,)
        assert m(jnp.ones((7, 3))).shape == (7, 5)

    def test_bias_initialized_to_zero_by_default(self, key):
        """The default bias initializer is ``zeros``."""
        assert not bool(jnp.any(Linear(num_in=2, num_out=4, random_key=key).bias))

    def test_forward_matches_affine_map(self, key):
        """__call__ computes x @ W + b."""
        m = Linear(num_in=3, num_out=2, init_bias=ones_init, random_key=key)
        x = jr.normal(jr.key(1), (4, 3))
        np.testing.assert_allclose(m(x), np.asarray(x) @ np.asarray(m.weights) + 1.0, rtol=1e-5)

    def test_without_bias(self, key):
        """use_bias=False creates no bias attribute and computes x @ W only."""
        m = Linear(num_in=3, num_out=2, use_bias=False, random_key=key)
        assert not hasattr(m, "bias")
        assert len(jax.tree.leaves(m)) == 1
        x = jnp.ones((1, 3))
        np.testing.assert_allclose(m(x), x @ m.weights)

    def test_use_bias_without_initializer_raises(self, key):
        """use_bias=True with init_bias=None is rejected."""
        with pytest.raises(ValueError, match="bias initializer"):
            Linear(num_in=2, num_out=2, init_bias=None, random_key=key)

    def test_custom_initializers_are_used(self, key):
        """The provided init_weights/init_bias callables are honoured."""
        m = Linear(num_in=2, num_out=3, init_weights=ones_init, init_bias=ones_init, random_key=key)
        np.testing.assert_array_equal(m.weights, np.ones((2, 3)))
        np.testing.assert_array_equal(m(jnp.ones((1, 2))), [[3.0, 3.0, 3.0]])

    def test_static_and_trainable_attributes(self, key):
        """Only weights and bias are pytree leaves; the configuration
        attributes are static so the optimizer never touches them."""
        m = Linear(num_in=3, num_out=2, random_key=key)
        assert m._pytree_fields == ("weights", "bias")
        assert {"num_in", "num_out", "init_weights", "use_bias", "init_bias"} <= set(m._pytree_static_fields)

    def test_different_keys_give_different_weights(self):
        """Explicit random keys lead to different initial weights."""
        a = Linear(num_in=4, num_out=4, random_key=jr.key(1))
        b = Linear(num_in=4, num_out=4, random_key=jr.key(2))
        assert not np.array_equal(a.weights, b.weights)

    def test_default_random_key_is_shared(self):
        """Characterisation test, a documented pitfall (see KNOWN_ISSUES.md,
        'Design observations'): the default ``random_key=jr.key(0)`` is
        evaluated once, so modules built without a key start with identical
        weights."""
        a = Linear(num_in=4, num_out=4)
        b = Linear(num_in=4, num_out=4)
        np.testing.assert_array_equal(a.weights, b.weights)


class TestLinearActivation:
    def test_applies_activation_to_affine_output(self, key):
        """The output is activation(x @ W + b)."""
        m = LinearActivation(num_in=3, num_out=4, activation=relu, random_key=key)
        x = jr.normal(jr.key(3), (5, 3))
        np.testing.assert_allclose(m(x), np.maximum(np.asarray(x) @ np.asarray(m.weights), 0), rtol=1e-5)

    def test_default_activation_is_identity(self, key):
        """Without an activation it behaves exactly like Linear."""
        kwargs = dict(num_in=3, num_out=2, random_key=key)
        x = jnp.ones((2, 3))
        np.testing.assert_allclose(LinearActivation(**kwargs)(x), Linear(**kwargs)(x))

    def test_activation_is_static(self, key):
        """The activation function is static data, not a leaf."""
        m = LinearActivation(num_in=2, num_out=2, activation=tanh, random_key=key)
        assert "activation" in m._pytree_static_fields
        assert len(jax.tree.leaves(m)) == 2
        assert isinstance(m, Linear)


class TestConv:
    def test_kernel_shape_is_hwio(self, key):
        """The kernel is (H, W, C_in, C_out)."""
        m = Conv(num_channels_in=3, num_channels_out=8, window_size=(5, 3), random_key=key)
        assert m.kernel.shape == (5, 3, 3, 8)

    def test_same_padding_preserves_spatial_shape(self, key):
        """With SAME padding and stride 1, H and W are unchanged."""
        m = Conv(num_channels_in=3, num_channels_out=8, random_key=key)
        assert m(jnp.ones((2, 10, 12, 3))).shape == (2, 10, 12, 8)

    def test_valid_padding_and_strides(self, key):
        """VALID with an 8x8 window and stride 4 on 84x84 gives 20x20 (the
        DQN Atari geometry used in examples/rl_breakout.py)."""
        m = Conv(num_channels_in=4, num_channels_out=32, window_size=(8, 8), strides=(4, 4),
                 padding="VALID", random_key=key)
        assert m(jnp.ones((1, 84, 84, 4))).shape == (1, 20, 20, 32)

    def test_one_by_one_conv_is_channel_matmul(self, key):
        """A 1x1 convolution equals a per-pixel matmul with kernel[0, 0]."""
        m = Conv(num_channels_in=3, num_channels_out=2, window_size=(1, 1), random_key=key)
        x = jr.normal(jr.key(5), (2, 4, 4, 3))
        np.testing.assert_allclose(m(x), np.einsum("nhwc,cd->nhwd", x, m.kernel[0, 0]), rtol=1e-5, atol=1e-6)

    def test_known_value_with_ones_kernel(self, key):
        """A 3x3 ones kernel with VALID padding sums each 3x3 neighbourhood."""
        m = Conv(num_channels_in=1, num_channels_out=1, padding="VALID", init_kernel=ones_init, random_key=key)
        x = jnp.arange(16.0).reshape(1, 4, 4, 1)
        np.testing.assert_allclose(m(x)[0, :, :, 0], [[45, 54], [81, 90]])

    def test_explicit_padding_converted_to_tuple(self, key):
        """A list padding spec is stored as a (hashable) tuple and works."""
        m = Conv(num_channels_in=1, num_channels_out=1, padding=[(1, 1), (1, 1)], random_key=key)
        assert m.padding == ((1, 1), (1, 1))
        assert m(jnp.ones((1, 4, 4, 1))).shape == (1, 4, 4, 1)

    def test_only_kernel_is_trainable(self, key):
        """Conv has no bias, so the kernel is the only leaf."""
        assert len(jax.tree.leaves(Conv(num_channels_in=1, num_channels_out=1, random_key=key))) == 1


class TestLSTMCell:
    def test_output_shapes(self, key):
        """Given x (B, F_in) and states (B, H), it returns y and c of shape (B, H)."""
        cell = LSTMCell(3, 5, random_key=key)
        y, c = cell(jnp.ones((2, 3)), jnp.zeros((2, 5)), jnp.zeros((2, 5)))
        assert y.shape == (2, 5) and c.shape == (2, 5)

    def test_matches_lstm_equations(self, key):
        """Check the gate wiring against the LSTM equations:
        f,i,o = sigmoid(W x + U y), z = tanh(W x + U y),
        c' = i*z + f*c, y' = o * tanh(c')."""
        cell = LSTMCell(3, 4, random_key=key)
        x, c, y = jr.normal(jr.key(1), (2, 3)), jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4))
        f = sigmoid(cell.w_f(x) + cell.u_f(y))
        i = sigmoid(cell.w_i(x) + cell.u_i(y))
        z = tanh(cell.w_z(x) + cell.u_z(y))
        o = sigmoid(cell.w_o(x) + cell.u_o(y))
        c_exp = i * z + f * c
        y_out, c_out = cell(x, c, y)
        np.testing.assert_allclose(c_out, c_exp, rtol=1e-5)
        np.testing.assert_allclose(y_out, o * jnp.tanh(c_exp), rtol=1e-5)

    def test_recurrent_weights_have_no_bias(self, key):
        """The U (hidden-to-hidden) matrices are created with use_bias=False."""
        cell = LSTMCell(3, 4, random_key=key)
        assert all(not u.use_bias for u in (cell.u_f, cell.u_i, cell.u_z, cell.u_o))
        assert all(w.use_bias for w in (cell.w_f, cell.w_i, cell.w_z, cell.w_o))

    def test_all_gate_weights_are_distinct(self, key):
        """Every gate gets its own random key, so no two weight matrices are equal."""
        cell = LSTMCell(4, 4, random_key=key)
        mats = [m.weights for m in (cell.w_f, cell.u_f, cell.w_i, cell.u_i, cell.w_z, cell.u_z, cell.w_o, cell.u_o)]
        for a in range(len(mats)):
            for b in range(a + 1, len(mats)):
                assert not np.array_equal(mats[a], mats[b])


class TestRNN:
    def test_returns_last_output(self, key):
        """RNN scans over axis 1 (time) of (B, T, F) inputs and returns only
        the final hidden output, matching an explicit Python loop."""
        cell = LSTMCell(3, 4, random_key=key)
        rnn = RNN(cell)
        x = jr.normal(jr.key(9), (2, 6, 3))
        out = rnn(x)
        assert out.shape == (2, 4)

        y = c = jnp.zeros((2, 4))
        for t in range(6):
            y, c = cell(x[:, t], c, y)
        np.testing.assert_allclose(out, y, rtol=1e-5, atol=1e-6)

    def test_jit_and_grad(self, key):
        """The scan-based forward pass works under jit and is differentiable."""
        rnn = RNN(LSTMCell(2, 3, random_key=key))
        x = jnp.ones((1, 4, 2))
        grads = jax.grad(lambda m: jnp.sum(m(x)))(rnn)
        assert jax.tree.structure(grads) == jax.tree.structure(rnn)
        assert jax.jit(lambda m: m(x))(rnn).shape == (1, 3)


class TestParameterFreeModules:
    def test_maxpool_default(self):
        """MaxPool defaults to a 2x2 window, stride 2 and padding 'Valid'."""
        out = MaxPool()(jnp.arange(16.0).reshape(1, 4, 4, 1))
        np.testing.assert_array_equal(out[0, :, :, 0], [[5, 7], [13, 15]])

    def test_maxpool_has_no_leaves(self):
        """MaxPool has no trainable parameters."""
        assert jax.tree.leaves(MaxPool()) == []

    def test_flatten(self):
        """Flatten keeps the batch axis."""
        assert Flatten()(jnp.ones((3, 2, 2, 5))).shape == (3, 20)

    def test_relu(self):
        """Relu wraps lann.activation.relu."""
        np.testing.assert_array_equal(Relu()(jnp.array([-1.0, 2.0])), [0.0, 2.0])


class TestSequential:
    def _layers(self):
        return [Linear(num_in=3, num_out=4, random_key=jr.key(1)), Relu(),
                Linear(num_in=4, num_out=2, random_key=jr.key(2))]

    def test_composition(self):
        """Sequential applies layers in order."""
        layers = self._layers()
        x = jnp.ones((5, 3))
        np.testing.assert_allclose(Sequential(layers)(x), layers[2](layers[1](layers[0](x))))

    def test_empty_sequential_is_identity(self):
        """With no layers the input is returned unchanged."""
        x = jnp.ones(3)
        assert Sequential()(x) is x

    def test_add_and_extend_are_non_mutating(self):
        """add/extend return a new Sequential and leave the original untouched."""
        s = Sequential(self._layers()[:1])
        s2 = s.add(Relu())
        s3 = s.extend([Relu(), Flatten()])
        assert len(s.layers) == 1 and len(s2.layers) == 2 and len(s3.layers) == 3
        assert isinstance(s2, Sequential) and s2 is not s

    def test_layers_stored_as_tuple(self):
        """Any iterable of layers is stored as a tuple."""
        assert isinstance(Sequential(iter(self._layers())).layers, tuple)

    def test_training_step_reduces_loss(self, linear_regression_data):
        """End to end: jit + value_and_grad + optax on a Sequential model
        lowers the loss, which shows the pytree registration is correct."""
        x, y, _ = linear_regression_data
        model = Sequential([Linear(num_in=3, num_out=1, random_key=jr.key(0))])
        opt = optax.sgd(0.1)
        state = opt.init(model)

        @jax.jit
        def step(m, s):
            loss, g = jax.value_and_grad(lambda m: jnp.mean(mse(m(x), y)))(m)
            u, s = opt.update(g, s, m)
            return optax.apply_updates(m, u), s, loss

        _, _, first = step(model, state)
        for _ in range(50):
            model, state, loss = step(model, state)
        assert float(loss) < 0.01 * float(first)


class TestIterModules:
    def test_depth_first_order(self):
        """iter_modules yields the root first, then children depth first,
        descending into tuples/lists of modules."""
        inner = Sequential([Relu(), Flatten()])
        outer = Sequential([Linear(num_in=1, num_out=1), inner, MaxPool()])
        kinds = [type(m).__name__ for m in iter_modules(outer)]
        assert kinds == ["Sequential", "Linear", "Sequential", "Relu", "Flatten", "MaxPool"]

    def test_attribute_submodules(self, key):
        """Submodules held as attributes (LSTMCell gates, RNN.cell) are visited."""
        mods = list(iter_modules(RNN(LSTMCell(2, 2, random_key=key))))
        assert len(mods) == 2 + 8
        assert all(isinstance(m, Module) for m in mods)

    def test_leaf_module(self):
        """A module without submodules yields only itself."""
        r = Relu()
        assert list(iter_modules(r)) == [r]
