"""
ARITHMETIC.PY

tensor arithmetic functions
"""


from .common import *
from . import system
from . import util
from .tensorclass import *


# binary operations (e.g. out = a + b)

def add(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "add"), system.dispatcher, a.ctensor, b.ctensor))

def sub(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "sub"), system.dispatcher, a.ctensor, b.ctensor))

def mul(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "mul"), system.dispatcher, a.ctensor, b.ctensor))

def div(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "div"), system.dispatcher, a.ctensor, b.ctensor))


# in-place unary operations (e.g. a += b)

def uadd(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "uadd"), system.dispatcher, a.ctensor, b.ctensor))

def usub(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "usub"), system.dispatcher, a.ctensor, b.ctensor))

def umul(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "umul"), system.dispatcher, a.ctensor, b.ctensor))

def udiv(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "udiv"), system.dispatcher, a.ctensor, b.ctensor))


# misc functions

def ln(a):
    dtype, (a,) = util.check_tensors(a, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "ln"), system.dispatcher, a.ctensor))

def exp(a):
    dtype, (a,) = util.check_tensors(a, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "exp"), system.dispatcher, a.ctensor))

def maximum(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "maximum"), system.dispatcher, a.ctensor, b.ctensor))

def minimum(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "minimum"), system.dispatcher, a.ctensor, b.ctensor))

def step(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "step"), system.dispatcher, a.ctensor, b.ctensor))


# matrix multiplication

def matmul2d(a, b):
    dtype, (a, b) = util.check_tensors(a, b, cast_consts = True)
    return Tensor(system.run(with_type(dtype, "matmul2d"), system.dispatcher, a.ctensor, b.ctensor))