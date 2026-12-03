"""Shared pytest configuration and fixtures for the LaNN test suite.

* Forces JAX onto the CPU so the suite is deterministic and runs on machines
  without a GPU (must happen before ``jax`` is imported anywhere).
* Provides small reusable fixtures (random keys, toy data sets).
"""
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax.numpy as jnp  # noqa: E402
import jax.random as jr  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture
def key():
    """A fixed JAX PRNG key so every test is reproducible."""
    return jr.key(42)


@pytest.fixture
def linear_regression_data():
    """A noiseless linear regression problem ``y = x @ w_true + 1``.

    Returns ``(x, y, w_true)`` with ``x`` of shape (64, 3) and ``y`` of
    shape (64, 1). Useful to check that training actually reduces the loss.
    """
    kx, _ = jr.split(jr.key(0))
    x = jr.normal(kx, (64, 3))
    w_true = jnp.array([[1.5], [-2.0], [0.5]])
    y = x @ w_true + 1.0
    return x, y, w_true
