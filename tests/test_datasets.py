"""Unit tests for :mod:`lann.datasets`.

``load_mnist`` downloads MNIST with kagglehub and parses the IDX files. The
download is replaced (monkeypatched) by a function that returns a temporary
directory holding small synthetic IDX files, so the tests need no
network and finish quickly.

IDX format: big-endian header (magic, count[, rows, cols]) followed by uint8 data.
"""
import logging
import struct

import numpy as np
import pytest

from lann import datasets


def write_images(path, images):
    n, rows, cols = images.shape
    path.write_bytes(struct.pack(">IIII", 2051, n, rows, cols) + images.astype(np.uint8).tobytes())


def write_labels(path, labels):
    path.write_bytes(struct.pack(">II", 2049, len(labels)) + np.asarray(labels, dtype=np.uint8).tobytes())


@pytest.fixture
def fake_mnist(tmp_path, monkeypatch):
    """Create tiny train/test IDX files and redirect dataset_download to them."""
    train_images = np.arange(3 * 2 * 3).reshape(3, 2, 3) * 10  # values 0..170
    train_images[-1, -1, -1] = 255  # include both extremes, 0 and 255
    test_images = np.full((2, 2, 3), 51)
    write_images(tmp_path / "train-images.idx3-ubyte", train_images)
    write_labels(tmp_path / "train-labels.idx1-ubyte", [5, 0, 9])
    write_images(tmp_path / "t10k-images.idx3-ubyte", test_images)
    write_labels(tmp_path / "t10k-labels.idx1-ubyte", [1, 2])

    requested = []

    def fake_download(handle):
        requested.append(handle)
        return str(tmp_path)

    monkeypatch.setattr(datasets, "dataset_download", fake_download)
    return requested, train_images


def test_downloads_expected_dataset(fake_mnist):
    """The Kaggle handle 'hojjatk/mnist-dataset' is requested."""
    requested, _ = fake_mnist
    datasets.load_mnist()
    assert requested == ["hojjatk/mnist-dataset"]


def test_structure_and_shapes(fake_mnist):
    """Returns ((x_train, y_train), (x_test, y_test)) with images as NHWC
    (num, rows, cols, 1)."""
    (x_tr, y_tr), (x_te, y_te) = datasets.load_mnist()
    assert x_tr.shape == (3, 2, 3, 1) and x_te.shape == (2, 2, 3, 1)
    assert y_tr.shape == (3,) and y_te.shape == (2,)


def test_images_normalised_to_unit_interval(fake_mnist):
    """Pixels are converted to float32 and divided by 255."""
    _, raw = fake_mnist
    (x_tr, _), (x_te, _) = datasets.load_mnist()
    assert x_tr.dtype == np.float32
    np.testing.assert_allclose(x_tr[..., 0], raw / 255.0, rtol=1e-6)
    assert x_tr.max() == 1.0 and x_tr.min() == 0.0
    np.testing.assert_allclose(x_te, 0.2)


def test_labels(fake_mnist):
    """Labels are returned unchanged as uint8."""
    (_, y_tr), (_, y_te) = datasets.load_mnist()
    assert y_tr.dtype == np.uint8
    assert list(y_tr) == [5, 0, 9] and list(y_te) == [1, 2]


def test_logs_loading(fake_mnist, caplog):
    """An INFO message 'Loading MNIST' is logged."""
    with caplog.at_level(logging.INFO, logger="lann.datasets"):
        datasets.load_mnist()
    assert "Loading MNIST" in caplog.text
