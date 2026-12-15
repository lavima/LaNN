import typing as tp

from types import MappingProxyType
from dataclasses import field, Field, MISSING
from functools import partial
from abc import ABCMeta
from jax.tree_util import register_pytree_node, GetAttrKey

def static_field(
    *,
    default: tp.Any = MISSING,
    default_factory: tp.Any = MISSING,
    init: bool = True,
    repr: bool = True,
    hash: tp.Optional[bool] = None,
    compare: bool = True,
    metadata: tp.Optional[tp.Mapping[str, tp.Any]] = None):
    """A wrapper around dataclasses.field that sets metadata['static'] to True"""

    if metadata is None:
        metadata = dict(static=True)
    else:
        metadata = dict(metadata)
        metadata['static'] = True
    
    return field(
        default=default,
        default_factory=default_factory,
        init=init,
        repr=repr,
        hash=hash,
        compare=compare,
        metadata=metadata)
    
class PytreeMeta(ABCMeta):
    """
    PytreeMeta is the metaclass for the Pytree base class. Inspired simple_pytree, but 
    simpler. 
    """
    def __call__(cls, *args, **kwargs):
        """
        Called when Pytree() or a subclass is invoked. Makes sure that __init__ is 
        invoked, assuming any Pytree children attributes are created here. All instance
        variables not registered as static will be registered as a pytree field
        """
        obj = cls.__new__(cls)

        for name, field in cls._pytree_static_fields.items():
            if field.default is not MISSING:
                obj.__dict__[name] = field.default
            elif field.default_factory is not MISSING:
                obj.__dict__[name] = field.default_factory()

        obj.__init__(*args, **kwargs)

        missing_static_values = [name for name in cls._pytree_static_fields if name not in obj.__dict__]
        if missing_static_values:
            raise TypeError(f'{cls.__name__} did not set static field(s) {missing_static_values} and they have no default values')

        obj._pytree_fields = tuple(field for field in vars(obj) if field not in obj._pytree_static_fields)
        obj._pytree_frozen = True
        
        return obj

class Pytree(metaclass=PytreeMeta):
    """
    Base class for all Pytree objects. Inspired by simple_pytree, but simpler. 
    """
    _pytree_fields: tp.Tuple[str, ...]
    _pytree_static_fields: tp.Tuple[str, ...]
    _pytree_frozen: bool = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        static_fields = {} 
        for base in reversed(cls.__mro__[1:]):
            static_fields.update(getattr(base, '_pytree_static_fields', {}))
        for name, value in list(vars(cls).items()):
            if isinstance(value, Field) and value.metadata.get("static", False):
                static_fields[name] = value
                delattr(cls, name)

        cls._pytree_static_fields = MappingProxyType(static_fields)
        register_pytree_node(cls, cls._flatten, cls._unflatten, flatten_with_keys_func=partial(cls._flatten, with_keys=True))

    def __setattr__(self, name: str, value: tp.Any) -> None:
        if self._pytree_frozen:
            raise AttributeError(f'Cannot mutate attribute \'{name}\' on frozen PyTree \'{type(self).__name__}\'. Use \'.replace()\' instead')
        object.__setattr__(self, name, value)

    def __delattr__(self, name) -> None:
        if self._pytree_frozen:
            raise AttributeError(f'Cannot delete attribute \'{name}\' on frozen PyTree \'{type(self).__name__}\'')
        object.__delattr__(self, name)

    def replace(self, **kwargs):
        not_defined = set(kwargs) - set(vars(self))
        if not_defined:
            raise AttributeError(f'\'{type(self).__name__}\' has not attribute(s): {not_defined}')

        obj = object.__new__(type(self))
        obj.__dict__.update(vars(self))
        obj.__dict__.update(kwargs)

        return obj

    @classmethod
    def _flatten(cls, pytree, with_keys=False):
        all_vars = vars(pytree)
        if with_keys:
            children = tuple((GetAttrKey(name), all_vars[name]) for name in pytree._pytree_fields)
        else:
            children = tuple(all_vars[name] for name in pytree._pytree_fields)
        aux_data = (pytree._pytree_fields, tuple(all_vars[name] for name in pytree._pytree_static_fields))
        return children, aux_data
    
    @classmethod
    def _unflatten(cls, aux_data, children):
        pytree_fields, static_values = aux_data
        obj = object.__new__(cls)
        obj.__dict__.update(zip(cls._pytree_static_fields, static_values))
        obj.__dict__.update(zip(pytree_fields, children))
        obj.__dict__['_pytree_fields'] = pytree_fields
        obj.__dict__['_pytree_frozen'] = True
        return obj



