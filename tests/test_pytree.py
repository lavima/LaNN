"""Unit tests for :mod:`lann.pytree`.

``Pytree`` is the foundation of every module, metric and train state in LaNN.
Subclasses are registered with JAX automatically. Attributes declared with
``static_field()`` at class level are stored as auxiliary (static) data, and
every other instance attribute that exists when ``__init__`` returns becomes a
pytree child (a leaf or a subtree). Instances are frozen after ``__init__``, and
``replace`` returns a modified copy.
"""
import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lann.pytree import Pytree, static_field


class Point(Pytree):
    """Test fixture: two array children and one static field."""
    name: str = static_field()

    def __init__(self, x, y, name="p"):
        self.x = x
        self.y = y
        self.name = name


class Point3(Point):
    """A subclass that adds one child and one static field."""
    unit: str = static_field()

    def __init__(self, x, y, z, name="p3", unit="m"):
        super().__init__(x, y, name)
        self.z = z
        self.unit = unit


class TestStaticField:
    def test_sets_static_metadata(self):
        """static_field returns a dataclasses.Field tagged static=True."""
        f = static_field()
        assert isinstance(f, dataclasses.Field)
        assert f.metadata["static"] is True

    def test_merges_existing_metadata(self):
        """User metadata is kept and 'static' is added."""
        f = static_field(metadata={"doc": "hello"})
        assert f.metadata == {"doc": "hello", "static": True}

    def test_does_not_mutate_caller_metadata(self):
        """The dict passed as metadata belongs to the caller and must not be
        changed in place."""
        md = {"doc": "hello"}
        static_field(metadata=md)
        assert md == {"doc": "hello"}


class TestRegistration:
    def test_static_and_dynamic_partition(self):
        """Static fields are collected at class creation and dynamic fields at
        construction."""
        p = Point(jnp.ones(2), jnp.zeros(3))
        assert set(p._pytree_static_fields) == {"name"}
        assert p._pytree_fields == ("x", "y")

    def test_leaves_exclude_static_fields(self):
        """Only the arrays become leaves; the static string does not."""
        leaves = jax.tree.leaves(Point(jnp.ones(2), jnp.zeros(3), name="a"))
        assert len(leaves) == 2

    def test_static_fields_inherited(self):
        """A subclass's static set is the union of its own and its parents'."""
        assert set(Point3._pytree_static_fields) == {"name", "unit"}
        p = Point3(jnp.ones(1), jnp.ones(1), jnp.ones(1))
        assert p._pytree_fields == ("x", "y", "z")

    def test_static_value_is_part_of_treedef(self):
        """Different static values give different tree structures, so jit
        retraces and the values are never mixed up."""
        a = Point(jnp.ones(1), jnp.ones(1), name="a")
        b = Point(jnp.ones(1), jnp.ones(1), name="b")
        assert jax.tree.structure(a) != jax.tree.structure(b)
        assert jax.tree.structure(a) == jax.tree.structure(Point(jnp.zeros(1), jnp.zeros(1), name="a"))

    def test_key_paths(self):
        """flatten_with_keys exposes the attribute names as key paths."""
        paths = [jax.tree_util.keystr(p) for p, _ in
                 jax.tree_util.tree_flatten_with_path(Point(jnp.ones(1), jnp.ones(1)))[0]]
        assert paths == [".x", ".y"]


class TestRoundTrip:
    def test_tree_map_returns_new_instance(self):
        """tree_map builds a new object of the same class with the static data
        kept and the leaves transformed. The original is unchanged."""
        p = Point(jnp.array([1.0]), jnp.array([2.0]), name="orig")
        q = jax.tree.map(lambda a: a * 10, p)
        assert type(q) is Point and q is not p
        assert q.name == "orig"
        np.testing.assert_array_equal(q.x, [10.0])
        np.testing.assert_array_equal(p.x, [1.0])

    def test_nested_pytrees(self):
        """Pytrees nested in pytrees and in Python containers are traversed."""
        outer = Point(Point(jnp.ones(1), jnp.ones(1)), [jnp.ones(2), jnp.ones(3)])
        assert len(jax.tree.leaves(outer)) == 4

    def test_jit_and_grad(self):
        """A Pytree can cross jit boundaries and grad returns gradients with the
        same structure (static data preserved)."""
        p = Point(jnp.array(3.0), jnp.array(4.0), name="g")

        @jax.jit
        def f(pt):
            return pt.x ** 2 + pt.y

        assert float(f(p)) == 13.0
        g = jax.grad(f)(p)
        assert isinstance(g, Point) and g.name == "g"
        assert float(g.x) == 6.0 and float(g.y) == 1.0

    def test_constructor_runs_init_once(self):
        """PytreeMeta.__call__ runs __init__ exactly once per construction."""
        calls = []

        class Counted(Pytree):
            def __init__(self):
                calls.append(1)
                self.a = jnp.ones(1)

        Counted()
        assert calls == [1]


class _WithDefault(Pytree):
    a: int = static_field(default=3)

    def __init__(self):
        self.b = jnp.ones(2)


class _WithFactory(Pytree):
    a: list = static_field(default_factory=lambda: [1, 2])

    def __init__(self):
        self.b = jnp.ones(1)


class _MissingStatic(Pytree):
    a: int = static_field()

    def __init__(self):
        self.b = jnp.ones(1)


class TestStaticDefaults:
    def test_static_field_default_is_applied(self):
        """A static field with a default and no assignment in __init__ reads
        as the default and survives flattening."""
        obj = _WithDefault()
        assert obj.a == 3
        assert jax.tree.map(lambda x: x, obj).a == 3

    def test_default_factory_called_per_instance(self):
        """default_factory gives each instance its own value."""
        a, b = _WithFactory(), _WithFactory()
        assert a.a == [1, 2] and a.a is not b.a

    def test_init_overrides_default(self):
        """A value assigned in __init__ wins over the declared default."""
        class Override(_WithDefault):
            def __init__(self):
                super().__init__()
                self.a = 7

        assert Override().a == 7

    def test_static_field_without_value_or_default_rejected(self):
        """A static field that __init__ never sets and has no default raises
        TypeError at construction instead of failing later in flatten."""
        with pytest.raises(TypeError, match="did not set static field"):
            _MissingStatic()

    def test_static_fields_not_left_on_class(self):
        """The Field objects are removed from the class, so an instance never
        reads a dataclasses.Field by accident."""
        assert "name" not in vars(Point)
        assert not isinstance(getattr(Point, "name", None), dataclasses.Field)


class TestImmutability:
    def test_setattr_after_init_raises(self):
        """Instances are frozen once __init__ returns."""
        p = Point(jnp.ones(1), jnp.ones(1))
        with pytest.raises(AttributeError, match="frozen"):
            p.x = jnp.zeros(1)
        with pytest.raises(AttributeError, match="frozen"):
            p.new_attribute = 1

    def test_delattr_raises(self):
        """Attributes cannot be deleted from a frozen instance."""
        p = Point(jnp.ones(1), jnp.ones(1))
        with pytest.raises(AttributeError, match="frozen"):
            del p.x

    def test_unflattened_instances_are_frozen(self):
        """Objects rebuilt by tree_map/jit are frozen as well."""
        q = jax.tree.map(lambda a: a, Point(jnp.ones(1), jnp.ones(1)))
        with pytest.raises(AttributeError, match="frozen"):
            q.x = jnp.zeros(1)

    def test_replace_returns_modified_copy(self):
        """replace builds a new frozen instance with the given attributes
        changed (children and static fields alike) and leaves the original
        untouched."""
        p = Point(jnp.ones(1), jnp.ones(1), name="a")
        q = p.replace(x=jnp.zeros(1), name="b")
        assert type(q) is Point and q is not p
        np.testing.assert_array_equal(q.x, [0.0])
        np.testing.assert_array_equal(p.x, [1.0])
        assert (p.name, q.name) == ("a", "b")
        assert q._pytree_fields == p._pytree_fields
        assert jax.tree.structure(q) == jax.tree.structure(Point(jnp.ones(1), jnp.ones(1), name="b"))
        with pytest.raises(AttributeError, match="frozen"):
            q.x = jnp.ones(1)

    def test_replace_unknown_attribute_raises(self):
        """replace cannot add attributes that the instance does not have."""
        with pytest.raises(AttributeError, match="unknown"):
            Point(jnp.ones(1), jnp.ones(1)).replace(unknown=1)

