"""Unit tests for :mod:`lann.initializers`.

The variance-scaling initializers are checked statistically: we draw a large
array and compare the empirical mean and variance with the theoretical
values. Sample sizes and tolerances are chosen so that a correct
implementation passes reliably (the relative standard error of a sample
variance with n samples is about sqrt(2/n), i.e. <1% for n >= 30 000).

Theoretical targets (fan_in / fan_out as computed by ``_compute_fans``):

* glorot: Var = 2 / (fan_in + fan_out)
* he:     Var = 2 / fan_in
* uniform: U(-L, L) with L = sqrt(3 * Var), so mean 0 and the same variance
"""
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from lann import initializers as init
from helpers import known_bug

KEY = jr.key(7)


def _var(a):
    return float(jnp.var(a))


class TestZeros:
    def test_shape_and_values(self):
        """zeros ignores the key and returns an all-zero array."""
        out = init.zeros(KEY, (3, 4))
        assert out.shape == (3, 4)
        assert not bool(jnp.any(out))

    def test_dtype(self):
        """An explicit dtype is honoured."""
        assert init.zeros(KEY, (2,), dtype=jnp.int32).dtype == jnp.int32

    def test_satisfies_initializer_protocol(self):
        """Initializer is a runtime-checkable Protocol; plain functions match."""
        assert isinstance(init.zeros, init.Initializer)
        assert isinstance(init.he_normal(), init.Initializer)


class TestNormalVariance:
    def test_glorot_normal_dense(self):
        """Dense weights (in, out) = (300, 200): Var = 2/(300+200) = 0.004."""
        w = init.glorot_normal()(KEY, (300, 200))
        assert w.shape == (300, 200) and w.dtype == jnp.float32
        assert abs(float(jnp.mean(w))) < 0.005
        assert _var(w) == pytest.approx(2 / 500, rel=0.05)

    def test_he_normal_dense(self):
        """he_normal on (300, 200): Var = 2/300."""
        w = init.he_normal()(KEY, (300, 200))
        assert _var(w) == pytest.approx(2 / 300, rel=0.05)

    def test_he_normal_conv_kernel_hwio(self):
        """For an HWIO kernel (5, 5, 32, 64) the receptive field (5*5) scales
        both fans: fan_in = 32*25 = 800, so Var = 2/800."""
        w = init.he_normal()(KEY, (5, 5, 32, 64))
        assert _var(w) == pytest.approx(2 / 800, rel=0.05)

    def test_glorot_conv_kernel_hwio(self):
        """fan_in = 32*25, fan_out = 64*25, so Var = 2/(800+1600)."""
        w = init.glorot_normal()(KEY, (5, 5, 32, 64))
        assert _var(w) == pytest.approx(2 / 2400, rel=0.05)

    def test_sequence_in_axis(self):
        """in_axis=(0, 1) multiplies those axes: (20, 30, 50) gives fan_in=600
        and remaining=1, so Var = 2/600."""
        w = init.he_normal(in_axis=(0, 1), out_axis=-1)(KEY, (20, 30, 50))
        assert _var(w) == pytest.approx(2 / 600, rel=0.05)

    def test_batch_axis_excluded_from_fans(self):
        """batch_axis=0 on (10, 100, 200): fans are 100 and 200, not scaled by
        the batch size, so Var = 2/300."""
        w = init.glorot_normal(batch_axis=0)(KEY, (10, 100, 200))
        assert _var(w) == pytest.approx(2 / 300, rel=0.05)

    def test_he_truncated_normal(self):
        """The truncated variant rescales by the std of N(0,1) truncated to
        [-2, 2] (0.8796...), so the variance is still 2/fan_in and every value
        lies within 2 * sqrt(2/fan_in) / 0.8796."""
        fan_in = 300
        w = init.he_normal(truncate=True)(KEY, (fan_in, 200))
        bound = 2 * np.sqrt(2 / fan_in) / 0.87962566103423978
        assert float(jnp.max(jnp.abs(w))) <= bound + 1e-6
        assert _var(w) == pytest.approx(2 / fan_in, rel=0.05)

    @known_bug("BUG-01", "glorot_normal(truncate=True) passes misspelled 'trancated_normal'")
    def test_glorot_truncated_normal(self):
        """glorot_normal(truncate=True) must produce truncated-normal weights
        with Var = 2/(fan_in+fan_out) instead of raising ValueError."""
        w = init.glorot_normal(truncate=True)(KEY, (300, 200))
        assert _var(w) == pytest.approx(2 / 500, rel=0.05)


class TestUniform:
    @pytest.mark.parametrize("factory,var", [(init.glorot_uniform, 2 / 500), (init.he_uniform, 2 / 300)])
    def test_upper_bound(self, factory, var):
        """No value may exceed L = sqrt(3 * Var). (This holds today.)"""
        w = factory()(KEY, (300, 200))
        assert float(jnp.max(w)) <= np.sqrt(3 * var) + 1e-6

    @known_bug("BUG-02", "uniform initializers sample U(0, L) instead of U(-L, L)")
    @pytest.mark.parametrize("factory,var", [(init.glorot_uniform, 2 / 500), (init.he_uniform, 2 / 300)])
    def test_zero_mean_symmetric_and_correct_variance(self, factory, var):
        """Variance-scaling uniform must be U(-L, L): mean 0, negative values
        present, and variance L^2/3 = Var. The current code uses
        jr.uniform's default [0, 1) range, so mean = L/2 and Var/4."""
        w = factory()(KEY, (300, 200))
        assert abs(float(jnp.mean(w))) < 0.01 * np.sqrt(3 * var)
        assert float(jnp.min(w)) < 0
        assert _var(w) == pytest.approx(var, rel=0.05)


class TestGeneralBehaviour:
    def test_deterministic_for_same_key(self):
        """The same key must give identical weights."""
        f = init.he_normal()
        np.testing.assert_array_equal(f(KEY, (4, 4)), f(KEY, (4, 4)))

    def test_different_keys_differ(self):
        """Different keys must give different weights."""
        f = init.he_normal()
        assert not np.array_equal(f(jr.key(1), (4, 4)), f(jr.key(2), (4, 4)))

    @pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16, jnp.float32])
    @pytest.mark.parametrize("distribution", ["normal", "truncated_normal", "uniform"])
    def test_dtype_respected(self, dtype, distribution):
        """The requested dtype is used for every distribution."""
        f = init.scaled_variance("he", distribution)
        assert f(KEY, (8, 8), dtype=dtype).dtype == dtype

    def test_default_dtype_is_float32(self):
        """When dtype is None the initializer falls back to float32."""
        assert init.he_normal()(KEY, (2, 2)).dtype == jnp.float32

    def test_unknown_type_raises(self):
        """An unsupported scaling type raises ValueError at call time."""
        with pytest.raises(ValueError, match="Unknown variance scaler"):
            init.scaled_variance("lecun", "normal")(KEY, (2, 2))

    def test_unknown_distribution_raises(self):
        """An unsupported distribution raises ValueError at call time."""
        with pytest.raises(ValueError, match="Unknown distribution"):
            init.scaled_variance("he", "cauchy")(KEY, (2, 2))
