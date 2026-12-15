import logging
import jax
import jax.random as jr
import jax.numpy as jnp

from typing import Any, Callable, Sequence, Union, Tuple
from functools import partial
from jax.typing import ArrayLike
from jax.lax import conv_general_dilated

from .typing import Shape
from .activation import linear, sigmoid, tanh, relu
from .pytree import Pytree, static_field
from .functions import max_pool, flatten
from .initializers import Initializer, zeros, glorot_normal, he_normal

logger = logging.getLogger(__name__)

class Module(Pytree):

    """
    Module is the base class for all LaNN modules. Inherit from this to create modules, 
    where a module is a modular part of an architecture. All modules are Pytrees, so they
    can easily be used with JAX functions
    """
    def describe(self):
        print('test')

def iter_modules(module:Module):
    """iter_modules is an iterator for recursively traversing a module hierarchy

    Args:
        module: the module to travers 

    Yields: Traverses the hiearchy in a depth-first manner
        
    """
    yield module
    for name, value in vars(module).items():
        # print(f'{name} {type(value)} {isinstance(value, Module)}')
        if isinstance(value, Module):
            yield from iter_modules(value)
        elif isinstance(value, (list,set,tuple)):
            for item in value:
                if isinstance(item, Module):
                    yield from iter_modules(item)
    
class Linear(Module):
    """The Linear module is a fully connected linear combination with bias. There is
    no activation function (see Dense)

    Attributes:
        num_in: 
        num_out: 
        weights: 
        bias: 
    """
    num_in : int = static_field()
    num_out : int = static_field()
    init_weights : Callable[[jax.Array, Shape, Any|None], jax.Array] = static_field()
    use_bias : bool = static_field()
    init_bias : Callable[[jax.Array, Shape, Any|None], jax.Array] = static_field()

    def __init__(
            self, 
            *, 
            num_in:int, 
            num_out:int, 
            init_weights:Initializer=glorot_normal(), 
            use_bias:bool=True,
            init_bias:Initializer|None=zeros, 
            random_key:ArrayLike=jr.key(0)):
        """Construct a new Linear module

        Args:
            num_in: 
            num_out: 
            random_key: 
        """
        self.num_in = num_in
        self.num_out = num_out
        self.init_weights = init_weights
        self.use_bias = use_bias
        self.init_bias = init_bias

        key_weights, key_bias = jr.split(random_key)

        self.weights = init_weights(key_weights, (num_in, num_out))
        if use_bias:
            if not init_bias:
                raise ValueError('The bias initializer must be set when use_bias=True')
            self.bias = init_bias(key_bias, (num_out,))

    def __call__(self, x):
        if self.use_bias:
            return jnp.dot(x, self.weights) + self.bias
        else:
            return jnp.dot(x, self.weights) 

class LinearActivation(Linear):
    activation : Callable[[jax.Array], jax.Array] = static_field()
    def __init__(self, activation: Callable[[jax.Array], jax.Array]=linear, **kwargs):
        super().__init__(**kwargs)
        self.activation = activation

    def __call__(self, x):
        return self.activation(super().__call__(x))

def log_conv_shape(input_shape, kernel_shape, output_shape):
    logger.debug(f'input_shape: {input_shape} kernel_shape: {kernel_shape} output_shape: {output_shape}')

class Conv(Module):
    """Conv is a convolution module. The dimension numbers used are
    ('NHWC', 'HWIO, 'NHWC') (see Jax.lax.conv_general_dilated documentation
    for details on meaning of each character). This ordering has been chosen
    partly because it is intuitive (NHWC) and partly because it makes the 
    implementation of the initializers easy (HWIO). I think it also matches 
    most popular JAX libraries.

    Would it be better to just specify the kernel size directly?

    Attributes:
        num_channels_in: 
        num_channels_out: 
        window_size: 
        strides: 
        padding: 
        kernel: 
    """
    num_channels_in : int = static_field()
    num_channels_out : int = static_field()
    window_size : Sequence[int] = static_field()
    strides : Sequence[int] = static_field()
    padding : Union[str, Sequence[Tuple[int, int]]] = static_field()
    init_kernel : Initializer = static_field()

    def __init__(
            self, 
            *,
            num_channels_in:int, 
            num_channels_out:int, 
            window_size:Sequence[int]=(3, 3), 
            strides:Sequence[int]=(1, 1), 
            padding:Union[str, Sequence[Tuple[int, int]]]='SAME', 
            init_kernel:Initializer=he_normal(), 
            random_key:jax.Array=jr.key(0)):
        self.num_channels_in = num_channels_in
        self.num_channels_out = num_channels_out
        self.window_size = tuple(window_size)
        self.strides = tuple(strides)
        if isinstance(padding, str):
            self.padding = padding
        else:
            self.padding = tuple(padding)
        self.init_kernel = init_kernel

        self.kernel = init_kernel(random_key, tuple(window_size) + (num_channels_in, num_channels_out))

    def __call__(self, inputs):
        outputs = conv_general_dilated(inputs, self.kernel, self.strides, self.padding, dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
        jax.debug.callback(log_conv_shape, inputs.shape, self.kernel.shape, outputs.shape)
        return outputs

class RNNCell(Module):
    def initial_carry(self, batch_size: int, dtype=jnp.float32):
        raise NotImplementedError()

    def __call__(self, carry, inputs):
        raise NotImplementedError()

class LSTMCell(RNNCell):
    num_features_in:int = static_field()
    num_features_hidden:int = static_field()

    def __init__(self, num_features_in, num_features_hidden, random_key=jr.key(0)):
        self.num_features_in = num_features_in
        self.num_features_hidden = num_features_hidden

        linear_ih = partial(Linear, num_in=num_features_in, num_out=num_features_hidden)
        linear_hh = partial(Linear, num_in=num_features_hidden, num_out=num_features_hidden, use_bias=False)

        random_wf, random_uf, random_key = jr.split(random_key, 3)
        random_wi, random_ui, random_key = jr.split(random_key, 3)
        random_wz, random_uz, random_key = jr.split(random_key, 3)
        random_wo, random_uo = jr.split(random_key, 2)

        self.w_f = linear_ih(random_key=random_wf)
        self.u_f = linear_hh(random_key=random_uf)
        self.w_i = linear_ih(random_key=random_wi)
        self.u_i = linear_hh(random_key=random_ui)
        self.w_z = linear_ih(random_key=random_wz)
        self.u_z = linear_hh(random_key=random_uz)
        self.w_o = linear_ih(random_key=random_wo)
        self.u_o = linear_hh(random_key=random_uo)

    def initial_carry(self, batch_size: int, dtype=jnp.float32):
        return (jnp.zeros((batch_size, self.num_features_hidden), dtype=dtype), jnp.zeros((batch_size, self.num_features_hidden), dtype=dtype))

    def __call__(self, carry, x):
        c, h = carry
        f = sigmoid(self.w_f(x) + self.u_f(h))
        i = sigmoid(self.w_i(x) + self.u_i(h))
        z = tanh(self.w_z(x) + self.u_z(h))
        o = sigmoid(self.w_o(x) + self.u_o(h))
        c = i*z+c*f
        y = o*tanh(c)
        return (c, y), y 

class RNN(Module):
    def __init__(self, cell):
        self.cell = cell

    def __call__(self, inputs):
        carry = self.cell.initial_carry(inputs.shape[0], inputs.dtype) 
        final_carry, outputs = jax.lax.scan(self.cell, carry, jnp.swapaxes(inputs, 0, 1))
        return jnp.swapaxes(outputs, 0, 1)
        
class LastStep(Module):
    def __call__(self, inputs):
        return inputs[:, -1, :]

class MaxPool(Module):
    """MaxPool provides a module wrapper for lann.functions.max_pool

    Attributes:
        window_size: 
        strides: 
        padding: 
        window_size: 
        strides: 
        padding: 
    """
    window_size: Sequence[int] = static_field()
    strides: Sequence[int]|None = static_field() 
    padding: Union[str, Sequence[Tuple[int, int]]] = static_field()

    def __init__(self, window_size: Sequence[int]=(2, 2), strides: Sequence[int]=(2, 2), padding: Union[str, Sequence[Tuple[int, int]]]='Valid'):
        self.window_size = window_size
        self.strides = strides
        self.padding = padding

    def __call__(self, inputs):
        return max_pool(inputs, self.window_size, self.strides, self.padding)

class Flatten(Module):
    def __call__(self, inputs):
        return flatten(inputs)

class Relu(Module):
    def __call__(self, inputs):
        return relu(inputs)

class Sequential(Module):
    """Sequential represents a sequence of modules.
    Attributes:
        layers: a sequence of modules
    """

    def __init__(self, layers=()):
        self.layers = tuple(layers)

    def __call__(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
        
    def add(self, layer):
        return Sequential(self.layers + (layer,))

    def extend(self, layers):
        return Sequential(self.layers + tuple(layers))

