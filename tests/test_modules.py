"""Unit tests for :mod:`lann.modules`.

Covers every module (Linear, LinearActivation, Conv, RNNCell, LSTMCell, RNN,
LastStep, MaxPool, Flatten, Relu, Sequential), including LSTMCell and RNN used as a single layer
and stacked in several layers, and the ``iter_modules`` traversal helper. Outputs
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
from lann.modules import (Conv, Flatten, LastStep, Linear, LinearActivation, LSTMCell, MaxPool, Module, Relu, RNN,
                          RNNCell, Sequential, iter_modules)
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


def lstm_reference(cell, carry, x):
    """Independent reference for one LSTM step, written from the equations
    f,i,o = sigmoid(W x + U h), z = tanh(W x + U h), c' = i*z + f*c,
    h' = o * tanh(c'). Returns ((c', h'), h') like RNNCell.__call__."""
    c, h = carry
    f = sigmoid(cell.w_f(x) + cell.u_f(h))
    i = sigmoid(cell.w_i(x) + cell.u_i(h))
    z = tanh(cell.w_z(x) + cell.u_z(h))
    o = sigmoid(cell.w_o(x) + cell.u_o(h))
    c = i * z + f * c
    h = o * jnp.tanh(c)
    return (c, h), h


def unrolled_stack(cells, x):
    """Reference for a stack of LSTM layers: an explicit Python loop over time
    in which, at every step, layer k receives the output of layer k-1 (layer 0
    receives the input). Built from single cell calls, starting from each
    cell's ``initial_carry``. Returns the top-layer output for every time
    step, shape (B, T, H_top)."""
    carries = [cell.initial_carry(x.shape[0]) for cell in cells]
    outputs = []
    for t in range(x.shape[1]):
        h = x[:, t]
        for k, cell in enumerate(cells):
            carries[k], h = cell(carries[k], h)
        outputs.append(h)
    return jnp.stack(outputs, axis=1)


def make_cells(sizes, seed=0):
    """LSTM cells with sizes[k] -> sizes[k+1] features and distinct keys."""
    keys = jr.split(jr.key(seed), len(sizes) - 1)
    return [LSTMCell(n_in, n_out, random_key=k) for n_in, n_out, k in zip(sizes[:-1], sizes[1:], keys)]


class StackedCell(RNNCell):
    """Test-only RNNCell that stacks LSTMCells within one time step, with a
    tuple of per-layer carries as its carry. Wrapped in RNN it is a
    multi-layer LSTM, which shows that the RNNCell interface composes into a
    trainable pytree without any further library support."""

    def __init__(self, cells):
        self.cells = tuple(cells)

    def initial_carry(self, batch_size, dtype=jnp.float32):
        return tuple(cell.initial_carry(batch_size, dtype) for cell in self.cells)

    def __call__(self, carry, x):
        new_carry = []
        for cell, layer_carry in zip(self.cells, carry):
            layer_carry, x = cell(layer_carry, x)
            new_carry.append(layer_carry)
        return tuple(new_carry), x


class CumSumCell(RNNCell):
    """Test-only RNNCell with no parameters: its carry starts at one and adds
    the input at every step, so RNN(CumSumCell()) computes 1 + cumsum(x)."""

    def initial_carry(self, batch_size, dtype=jnp.float32):
        return jnp.ones((batch_size, 1), dtype=dtype)

    def __call__(self, carry, x):
        carry = carry + x
        return carry, carry


def mean_of_first_feature(n=32, t=5, f=2, seed=11):
    """Toy sequence regression: the target is the time-mean of feature 0."""
    x = jr.normal(jr.key(seed), (n, t, f))
    return x, jnp.mean(x[:, :, :1], axis=1)


def train(model, x, y, steps=150, lr=0.03):
    """Train with Adam and return (first loss, last loss, trained model)."""
    opt = optax.adam(lr)
    state = opt.init(model)

    @jax.jit
    def step(m, s):
        loss, g = jax.value_and_grad(lambda m: jnp.mean(mse(m(x), y)))(m)
        u, s = opt.update(g, s, m)
        return optax.apply_updates(m, u), s, loss

    model, state, first = step(model, state)
    for _ in range(steps):
        model, state, loss = step(model, state)
    return float(first), float(loss), model


def assert_every_leaf_has_gradient(grads):
    """No parameter array of any layer has an all-zero gradient (biases of
    the recurrent U matrices do not exist, so every leaf should be reached)."""
    for path, g in jax.tree_util.tree_flatten_with_path(grads)[0]:
        assert bool(jnp.any(g != 0)), f"zero gradient at {jax.tree_util.keystr(path)}"


class TestRNNCell:
    def test_base_class_is_abstract(self):
        """RNNCell only defines the interface: both methods raise."""
        cell = RNNCell()
        with pytest.raises(NotImplementedError):
            cell.initial_carry(2)
        with pytest.raises(NotImplementedError):
            cell(None, jnp.ones((2, 3)))

    def test_lstm_cell_is_an_rnn_cell(self, key):
        assert isinstance(LSTMCell(2, 3, random_key=key), RNNCell)


class TestLSTMCell:
    def test_initial_carry(self, key):
        """initial_carry(B) is a (c, h) pair of zeros, each (B, H)."""
        c, h = LSTMCell(3, 5, random_key=key).initial_carry(4)
        assert c.shape == (4, 5) and h.shape == (4, 5)
        assert c.dtype == jnp.float32 and h.dtype == jnp.float32
        assert not bool(jnp.any(c)) and not bool(jnp.any(h))

    def test_initial_carry_dtype(self, key):
        c, h = LSTMCell(3, 5, random_key=key).initial_carry(2, dtype=jnp.float16)
        assert c.dtype == jnp.float16 and h.dtype == jnp.float16

    def test_output_shapes(self, key):
        """Given a carry (c, h) of (B, H) and x (B, F_in), it returns a new
        carry of the same structure and an output of shape (B, H)."""
        cell = LSTMCell(3, 5, random_key=key)
        (c, h), out = cell(cell.initial_carry(2), jnp.ones((2, 3)))
        assert c.shape == (2, 5) and h.shape == (2, 5) and out.shape == (2, 5)

    def test_matches_lstm_equations(self, key):
        """Check the gate wiring against the LSTM equations (see
        ``lstm_reference``). The output is the new hidden state h'."""
        cell = LSTMCell(3, 4, random_key=key)
        x, c, h = jr.normal(jr.key(1), (2, 3)), jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4))
        (c_exp, h_exp), _ = lstm_reference(cell, (c, h), x)
        (c_out, h_out), out = cell((c, h), x)
        np.testing.assert_allclose(c_out, c_exp, rtol=1e-5)
        np.testing.assert_allclose(h_out, h_exp, rtol=1e-5)
        np.testing.assert_allclose(out, h_exp, rtol=1e-5)

    def test_cell_state_matches_lstm_equations(self, key):
        """The new cell state c' = i*z + f*c."""
        cell = LSTMCell(3, 4, random_key=key)
        x, c, h = jr.normal(jr.key(1), (2, 3)), jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4))
        (c_exp, _), _ = lstm_reference(cell, (c, h), x)
        (c_out, _), _ = cell((c, h), x)
        np.testing.assert_allclose(c_out, c_exp, rtol=1e-5)

    def test_output_is_new_hidden_state(self, key):
        """The output equals the h of the returned carry, which is what the
        next time step and the next layer receive."""
        cell = LSTMCell(3, 4, random_key=key)
        (_, h), out = cell((jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4))), jr.normal(jr.key(1), (2, 3)))
        np.testing.assert_array_equal(out, h)

    def test_recurrent_weights_have_no_bias(self, key):
        """The U (hidden-to-hidden) matrices are created with use_bias=False."""
        cell = LSTMCell(3, 4, random_key=key)
        assert all(not u.use_bias for u in (cell.u_f, cell.u_i, cell.u_z, cell.u_o))
        assert all(w.use_bias for w in (cell.w_f, cell.w_i, cell.w_z, cell.w_o))

    def test_weight_shapes(self, key):
        """Input matrices W are (F_in, H) and recurrent matrices U are (H, H),
        which is what lets the output of one cell feed a cell of the next layer."""
        cell = LSTMCell(3, 4, random_key=key)
        assert all(w.weights.shape == (3, 4) for w in (cell.w_f, cell.w_i, cell.w_z, cell.w_o))
        assert all(u.weights.shape == (4, 4) for u in (cell.u_f, cell.u_i, cell.u_z, cell.u_o))

    def test_sizes_are_static(self, key):
        """num_features_in/hidden are static, so the pytree leaves are just
        the 8 weight matrices and the 4 input biases."""
        cell = LSTMCell(3, 4, random_key=key)
        assert {"num_features_in", "num_features_hidden"} <= set(cell._pytree_static_fields)
        assert len(jax.tree.leaves(cell)) == 8 + 4

    def test_all_gate_weights_are_distinct(self, key):
        """Every gate gets its own random key, so no two weight matrices are equal."""
        cell = LSTMCell(4, 4, random_key=key)
        mats = [m.weights for m in (cell.w_f, cell.u_f, cell.w_i, cell.u_i, cell.w_z, cell.u_z, cell.w_o, cell.u_o)]
        for a in range(len(mats)):
            for b in range(a + 1, len(mats)):
                assert not np.array_equal(mats[a], mats[b])

    def test_single_step_jit(self, key):
        """One cell step gives the same result under jit."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(1), (2, 3))
        carry = (jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4)))
        (c_jit, h_jit), out_jit = jax.jit(lambda m: m(carry, x))(cell)
        (c_ref, h_ref), out_ref = cell(carry, x)
        np.testing.assert_allclose(c_jit, c_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(h_jit, h_ref, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(out_jit, out_ref, rtol=1e-5, atol=1e-6)

    def test_single_step_grad_reaches_every_parameter(self, key):
        """Every parameter receives a gradient from a loss on the output."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(1), (2, 3))
        carry = (jr.normal(jr.key(2), (2, 4)), jr.normal(jr.key(3), (2, 4)))
        assert_every_leaf_has_gradient(jax.grad(lambda m: jnp.sum(m(carry, x)[1]))(cell))


class TestStackedLSTMCells:
    """LSTMCells stacked in several layers within one time step (StackedCell):
    the output of layer k is the input of layer k+1, and each layer keeps its
    own (c, h) carry."""

    @pytest.mark.parametrize("sizes", [(3, 4), (3, 4, 5), (3, 6, 4, 2)], ids=["1-layer", "2-layers", "3-layers"])
    def test_stack_matches_layerwise_computation(self, sizes):
        """Interleaving the layers at every time step is equivalent to running
        layer 0 over the whole sequence, then layer 1 over that output
        sequence, and so on. This compares the interleaved scan against that
        layer-by-layer reference, both built from single cell calls."""
        cells = make_cells(sizes)
        x = jr.normal(jr.key(7), (2, 6, sizes[0]))

        seq = x
        for cell in cells:
            seq = unrolled_stack([cell], seq)

        out = RNN(StackedCell(cells))(x)
        assert out.shape == (2, 6, sizes[-1])
        np.testing.assert_allclose(out, seq, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(unrolled_stack(cells, x), seq, rtol=1e-5, atol=1e-6)

    def test_initial_carry_has_one_entry_per_layer(self):
        carry = StackedCell(make_cells((3, 4, 5))).initial_carry(2)
        assert [(c.shape, h.shape) for c, h in carry] == [((2, 4), (2, 4)), ((2, 5), (2, 5))]

    def test_layers_have_independent_states(self):
        """Each layer's carry stays its own: running a 2-layer stack for one
        step from zero carries gives the second layer exactly cell1(cell0(x))."""
        cell0, cell1 = make_cells((3, 4, 5))
        x = jr.normal(jr.key(8), (2, 3))
        _, y0 = cell0(cell0.initial_carry(2), x)
        _, y1 = cell1(cell1.initial_carry(2), y0)
        np.testing.assert_allclose(RNN(StackedCell([cell0, cell1]))(x[:, None, :])[:, 0], y1, rtol=1e-5, atol=1e-6)

    def test_mismatched_layer_sizes_rejected(self):
        """If layer k+1 does not expect H_k input features, the call fails."""
        cells = [LSTMCell(3, 4, random_key=jr.key(1)), LSTMCell(5, 2, random_key=jr.key(2))]
        with pytest.raises(TypeError):
            RNN(StackedCell(cells))(jnp.ones((2, 3, 3)))

    def test_jit(self):
        """The stack runs under jit with the same result."""
        model = RNN(StackedCell(make_cells((3, 4, 5, 2))))
        x = jr.normal(jr.key(9), (2, 5, 3))
        np.testing.assert_allclose(jax.jit(lambda m: m(x))(model), model(x), rtol=1e-5, atol=1e-6)

    def test_grad_reaches_every_layer(self):
        """Every parameter of every layer gets a non-zero gradient from a loss
        on the top layer."""
        model = RNN(StackedCell(make_cells((3, 4, 5, 2))))
        x = jr.normal(jr.key(9), (2, 5, 3))
        grads = jax.grad(lambda m: jnp.sum(m(x)[:, -1] ** 2))(model)
        assert jax.tree.structure(grads) == jax.tree.structure(model)
        assert_every_leaf_has_gradient(grads)

    def test_iter_modules_visits_every_layer(self):
        """All cells of the stack and their 8 Linear gates are visited."""
        mods = list(iter_modules(RNN(StackedCell(make_cells((2, 3, 3, 2))))))
        assert sum(isinstance(m, LSTMCell) for m in mods) == 3
        assert sum(isinstance(m, Linear) for m in mods) == 3 * 8

    def test_stack_trains(self):
        """End to end: a 2-layer stack with a Linear head learns a sequence
        regression with optax, which needs gradients through both layers."""
        x, y = mean_of_first_feature()
        model = Sequential([RNN(StackedCell(make_cells((2, 8, 8)))), LastStep(),
                            Linear(num_in=8, num_out=1, random_key=jr.key(3))])
        first, last, _ = train(model, x, y)
        assert last < 0.1 * first


class TestLastStep:
    def test_selects_last_time_step(self):
        x = jnp.arange(24.0).reshape(2, 3, 4)
        np.testing.assert_array_equal(LastStep()(x), x[:, -1, :])

    def test_has_no_leaves(self):
        assert jax.tree.leaves(LastStep()) == []


class TestRNN:
    def test_returns_full_sequence(self, key):
        """RNN scans over axis 1 (time) of (B, T, F) inputs and returns the
        output of every time step, (B, T, H), matching an explicit Python loop
        that starts from the cell's initial carry."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(9), (2, 6, 3))
        out = RNN(cell)(x)
        assert out.shape == (2, 6, 4)

        carry, expected = cell.initial_carry(2), []
        for t in range(6):
            carry, y = cell(carry, x[:, t])
            expected.append(y)
        np.testing.assert_allclose(out, jnp.stack(expected, axis=1), rtol=1e-5, atol=1e-6)

    def test_matches_lstm_reference(self, key):
        """RNN(LSTMCell) equals the LSTM equations unrolled over time."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(9), (2, 6, 3))
        carry, expected = (jnp.zeros((2, 4)), jnp.zeros((2, 4))), []
        for t in range(6):
            carry, y = lstm_reference(cell, carry, x[:, t])
            expected.append(y)
        np.testing.assert_allclose(RNN(cell)(x), jnp.stack(expected, axis=1), rtol=1e-5, atol=1e-6)

    def test_last_step_gives_final_output(self, key):
        """Sequential([RNN, LastStep]) returns the final output (B, H)."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(9), (2, 6, 3))
        out = Sequential([RNN(cell), LastStep()])(x)
        assert out.shape == (2, 4)
        np.testing.assert_allclose(out, RNN(cell)(x)[:, -1], rtol=1e-5, atol=1e-6)

    def test_works_with_any_rnn_cell(self):
        """RNN only uses the RNNCell interface: initial_carry for the start
        carry and __call__(carry, x) -> (carry, output) at every step."""
        x = jr.normal(jr.key(1), (3, 5, 1))
        np.testing.assert_allclose(RNN(CumSumCell())(x), 1.0 + jnp.cumsum(x, axis=1), rtol=1e-5, atol=1e-6)

    def test_single_time_step(self, key):
        """With T = 1 the result is one cell step from the initial carry."""
        cell = LSTMCell(3, 4, random_key=key)
        x = jr.normal(jr.key(1), (2, 1, 3))
        _, y = cell(cell.initial_carry(2), x[:, 0])
        np.testing.assert_allclose(RNN(cell)(x), y[:, None, :], rtol=1e-5, atol=1e-6)

    def test_cell_is_the_only_child(self, key):
        """RNN adds no parameters of its own: its leaves are the cell's leaves."""
        cell = LSTMCell(2, 3, random_key=key)
        assert len(jax.tree.leaves(RNN(cell))) == len(jax.tree.leaves(cell))

    def test_jit(self, key):
        """The scan-based forward pass works under jit."""
        rnn = RNN(LSTMCell(2, 3, random_key=key))
        x = jr.normal(jr.key(1), (1, 4, 2))
        out = jax.jit(lambda m: m(x))(rnn)
        assert out.shape == (1, 4, 3)
        np.testing.assert_allclose(out, rnn(x), rtol=1e-5, atol=1e-6)

    def test_grad(self, key):
        """The forward pass is differentiable and every parameter gets a gradient."""
        rnn = RNN(LSTMCell(2, 3, random_key=key))
        x = jr.normal(jr.key(1), (1, 4, 2))
        grads = jax.grad(lambda m: jnp.sum(m(x)))(rnn)
        assert jax.tree.structure(grads) == jax.tree.structure(rnn)
        assert_every_leaf_has_gradient(grads)

    def test_single_layer_in_sequential_trains(self):
        """End to end: Sequential([RNN, LastStep, Linear]) learns a sequence
        regression with jit + optax."""
        x, y = mean_of_first_feature()
        model = Sequential([RNN(LSTMCell(2, 8, random_key=jr.key(1))), LastStep(),
                            Linear(num_in=8, num_out=1, random_key=jr.key(2))])
        first, last, _ = train(model, x, y)
        assert last < 0.1 * first


class TestStackedRNN:
    """RNN layers stacked with Sequential, the usual way to build a deep LSTM."""

    @pytest.mark.parametrize("sizes", [(3, 4, 5), (3, 6, 4, 2)], ids=["2-layers", "3-layers"])
    def test_stacked_rnn_matches_unrolled_stack(self, sizes):
        """Sequential([RNN(cell_0), ..., RNN(cell_k)]) computes a stacked LSTM:
        its output equals the top-layer output of the explicit loop in
        ``unrolled_stack`` at every time step."""
        cells = make_cells(sizes)
        x = jr.normal(jr.key(4), (2, 6, sizes[0]))
        out = Sequential([RNN(cell) for cell in cells])(x)
        assert out.shape == (2, 6, sizes[-1])
        np.testing.assert_allclose(out, unrolled_stack(cells, x), rtol=1e-5, atol=1e-6)

    def test_stacked_rnn_equals_stacked_cell(self):
        """Stacking RNN layers and stacking cells inside one RNN are equivalent."""
        cells = make_cells((3, 4, 5))
        x = jr.normal(jr.key(4), (2, 6, 3))
        np.testing.assert_allclose(Sequential([RNN(c) for c in cells])(x), RNN(StackedCell(cells))(x),
                                   rtol=1e-5, atol=1e-6)

    def test_stacked_rnn_trains(self):
        """End to end: Sequential([RNN, RNN, LastStep, Linear]) learns the same
        sequence regression as the single-layer model."""
        x, y = mean_of_first_feature()
        cells = make_cells((2, 8, 8))
        model = Sequential([RNN(cells[0]), RNN(cells[1]), LastStep(), Linear(num_in=8, num_out=1, random_key=jr.key(3))])
        first, last, _ = train(model, x, y)
        assert last < 0.1 * first

    def test_iter_modules_visits_every_layer(self):
        """A Sequential of RNNs exposes every RNN, cell and gate to iter_modules."""
        mods = list(iter_modules(Sequential([RNN(c) for c in make_cells((2, 3, 3))])))
        assert sum(isinstance(m, RNN) for m in mods) == 2
        assert sum(isinstance(m, LSTMCell) for m in mods) == 2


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
