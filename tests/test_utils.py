"""Unit tests for :mod:`lann.utils` (``dot_dict``).

``dot_dict`` is a dict with attribute access that is also registered as a JAX
pytree whose children are its values, ordered by sorted key.
"""
import jax
import jax.numpy as jnp

from lann.utils import dot_dict
from helpers import known_bug


def test_attribute_and_item_access_are_equivalent():
    """d.k and d['k'] read and write the same entry."""
    d = dot_dict(a=1)
    d.b = 2
    assert d["b"] == 2 and d.a == 1
    assert dict(d) == {"a": 1, "b": 2}


def test_is_a_dict():
    """dot_dict is a dict subclass, so it works anywhere a dict is expected."""
    assert isinstance(dot_dict(), dict)


def test_pytree_flatten_sorted_by_key():
    """Leaves are ordered by sorted key, whatever the insertion order."""
    d = dot_dict(b=jnp.array(2.0), a=jnp.array(1.0))
    assert [float(x) for x in jax.tree.leaves(d)] == [1.0, 2.0]


def test_tree_map_returns_dot_dict():
    """tree_unflatten rebuilds a dot_dict, so attribute access still works."""
    d = jax.tree.map(lambda x: x + 1, dot_dict(a=1, b=2))
    assert isinstance(d, dot_dict)
    assert d.a == 2 and d.b == 3


def test_key_paths_use_dict_keys():
    """tree_flatten_with_keys exposes DictKey entries."""
    paths, _ = jax.tree_util.tree_flatten_with_path(dot_dict(a=1, b=2))
    assert [jax.tree_util.keystr(p) for p, _ in paths] == ["['a']", "['b']"]


def test_through_jit():
    """A dot_dict can be passed through jit as a pytree argument."""
    out = jax.jit(lambda d: d.a * d.b)(dot_dict(a=jnp.array(3.0), b=jnp.array(4.0)))
    assert float(out) == 12.0


@known_bug("BUG-18", "missing attribute raises KeyError, so hasattr/getattr(default) break")
def test_missing_attribute_raises_attribute_error():
    """Python's attribute protocol expects AttributeError, so hasattr returns
    False and getattr(obj, name, default) returns the default."""
    d = dot_dict(a=1)
    assert hasattr(d, "missing") is False
    assert getattr(d, "missing", "default") == "default"
