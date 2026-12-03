"""Unit tests for :mod:`lann.functions` (``max_pool`` and ``flatten``).

``max_pool`` works on NHWC tensors and pools only over H and W: the batch and
channel dimensions always get window/stride 1.
"""
import jax.numpy as jnp
import numpy as np
import pytest

from lann.functions import flatten, max_pool
from helpers import known_bug


def _grid(h=4, w=4, c=1, n=1):
    """NHWC tensor whose values 0..N-1 are laid out in row-major order."""
    return jnp.arange(n * h * w * c, dtype=jnp.float32).reshape(n, h, w, c)


class TestMaxPool:
    def test_known_values_valid_padding(self):
        """A 2x2 window with stride 2 over a 4x4 ramp picks the bottom-right
        element of each block: [[5, 7], [13, 15]]."""
        out = max_pool(_grid(), (2, 2), (2, 2))
        assert out.shape == (1, 2, 2, 1)
        np.testing.assert_array_equal(out[0, :, :, 0], [[5, 7], [13, 15]])

    def test_same_padding_output_shape(self):
        """SAME padding with stride 2 on a 5x5 input yields ceil(5/2) = 3."""
        out = max_pool(_grid(5, 5), (2, 2), (2, 2), padding="SAME")
        assert out.shape == (1, 3, 3, 1)
        # The padded border uses -inf, so the corner value is the real element.
        assert float(out[0, -1, -1, 0]) == 24.0

    def test_channels_and_batch_pooled_independently(self):
        """Pooling must not mix channels or batch elements."""
        x = _grid(4, 4, c=3, n=2)
        out = max_pool(x, (2, 2), (2, 2))
        assert out.shape == (2, 2, 2, 3)
        for n in range(2):
            for c in range(3):
                np.testing.assert_array_equal(
                    out[n, :, :, c], max_pool(x[n:n + 1, :, :, c:c + 1], (2, 2), (2, 2))[0, :, :, 0])

    def test_overlapping_windows(self):
        """Stride 1 with a 2x2 window gives (H-1)x(W-1) overlapping maxima."""
        out = max_pool(_grid(), (2, 2), (1, 1))
        assert out.shape == (1, 3, 3, 1)
        np.testing.assert_array_equal(out[0, :, :, 0], [[5, 6, 7], [9, 10, 11], [13, 14, 15]])

    def test_negative_values(self):
        """The init value is -inf, so all-negative inputs are handled correctly."""
        out = max_pool(-_grid() - 1, (2, 2), (2, 2))
        np.testing.assert_array_equal(out[0, :, :, 0], [[-1, -3], [-9, -11]])

    def test_accepts_lowercase_padding_string(self):
        """lann.modules.MaxPool defaults to padding='Valid' (mixed case); JAX
        accepts it case-insensitively."""
        assert max_pool(_grid(), (2, 2), (2, 2), padding="Valid").shape == (1, 2, 2, 1)

    @known_bug("BUG-03", "max_pool(strides=None) raises TypeError although the signature allows None")
    def test_strides_none_is_supported(self):
        """The signature says ``strides: Sequence[int] | None = None``, so
        calling without strides must work instead of crashing on tuple(None)."""
        out = max_pool(_grid(), (2, 2))
        assert out.ndim == 4


class TestFlatten:
    @pytest.mark.parametrize("shape", [(2, 3), (2, 3, 4), (5, 2, 3, 4)])
    def test_keeps_batch_axis(self, shape):
        """flatten collapses every axis except the first."""
        x = jnp.ones(shape)
        assert flatten(x).shape == (shape[0], int(np.prod(shape[1:])))

    def test_preserves_row_major_order(self):
        """Element order must match a C-order reshape of each sample."""
        x = jnp.arange(24).reshape(2, 3, 4)
        np.testing.assert_array_equal(flatten(x), np.arange(24).reshape(2, 12))
