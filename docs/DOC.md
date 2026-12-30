# Oxide Documentation

This is a documentation of Oxide's interface, features, and example usage.

[Setup](#setup) \
[Creating a Tensor](#creating-a-tensor) \
[Tensor Indexing](#tensor-indexing) \
[Tensor Class Attributes & Methods](#tensor-class-attributes--methods) \
[Tensor Arithmetic](#tensor-arithmetic) \
[Tensor Modifications](#tensor-modifications) \
[Tensor Shape Manipulations](#tensor-shape-manipulations) \
[Miscellaneous Functions](#miscellaneous-functions)

# Setup

### Python

After installing Oxide from [PyPI](https://pypi.org/project/mtl-oxide), import it as shown below:
```py
import oxide
# no further setup needed!
```

[Sample Program](https://github.com/jasononono/oxide/blob/main/docs/sample_py.py) (Python)

### C++

Oxide is a library intended for Python, but the C++ interface is also optionally available. (but more complicated to set up)

To build Oxide for your machine, consider the [CMakeLists.txt](https://github.com/jasononono/oxide/blob/main/CMakeLists.txt) file.

Next, when compiling your program, link the library and its [oxide.hpp](https://github.com/jasononono/oxide/blob/main/src/include/oxide.hpp) header.

In your "main" file:
1. include the [oxide.hpp](https://github.com/jasononono/oxide/blob/main/src/include/oxide.hpp) header
2. create a *run()* function that takes in references for the oxide::Backend& and oxide::Dispatcher& classes.
3. use the 'OXIDE_MAIN' macro after the function to automatically generate the *int main()* entry function.
4. in parentheses, input the relative or absolute path to your CMake build/ directory (see below). This is used when oxide tries to import its shader program stored in that build/ directory.

**Example**
```cpp
#include "oxide.hpp"

void run(oxide::Backend& backend,
         oxide::Dispatcher& dispatcher) {
    // YOUR CODE HERE
}

OXIDE_MAIN(build)
```

[Sample Program](https://github.com/jasononono/oxide/blob/main/docs/sample_cpp.cpp) (C++)

**The documentation onwards will be for the Python interface, but most functions are used similarly in C++.**

# Creating a Tensor

### tensor(iterable)
Create a tensor from a Python iterable.
- **iterable**: the Python iterable (e.g. list, tuple)
```py
my_list = [[1, 3, 5], [2, 4, 6]]
A = oxide.tensor(my_list)
```

### rand(shape)
Generate a tensor filled with random 32-bit floats from the range [0, 1).
- **shape**: shape of the tensor
```py
A = oxide.rand([3, 4])
```

### random(shape, a = 0, b = 1, dtype = float32)
Generate a tensor filled with random numbers from the range [a, b].
- **shape**: shape of the tensor
- **a**: lower bound of the sample range, inclusive
- **b**: upper bound of the sample range, inclusive
- **dtype**: data type of the elements
```py
A = oxide.random([3, 4], 2, 8, oxide.float32)
```

### filled(shape, value, dtype = float32)
Generate a tensor filled with the specified value.
- **shape**: shape of the tensor
- **value**: value to be filled
- **dtype**: data type of the elements
```py
A = oxide.filled([3, 4], 3.14, oxide.float32)
```

### zeros(shape, dtype = float32)
Generate a tensor filled with 0s.
- **shape**: shape of the tensor
- **dtype**: data type of the elements
```py
A = oxide.zeros([3, 4], oxide.float32)
```

### ones(shape, dtype = float32)
Generate a tensor filled with 1s.
- **shape**: shape of the tensor
- **dtype**: data type of the elements
```py
A = oxide.ones([3, 4], oxide.float32)
```

### constview(value, dtype = float32)
Convert a constant value (e.g. int, float) into a 0d tensor
- **value**: the primitive value
- **dtype** data type of the resulting tensor
```py
A = oxide.constview(12.4, oxide.float32)
```

# Tensor Indexing
Elements are retrieved from a tensor with a list of *indices*, where each corresponds to a dimension of the tensor.

You can also index a subtensor, which returns a new Tensor object.

Oxide tensors are **zero-indexed**. Negative indices will be treated as if **counting from the right**.

```py
A = oxide.rand([5, 6, 4])

A[3, 2, 3] = 55.12
print(A[3, 2, -1]) # returns a 0d tensor
print(A[3][2][-1]) # similar to above
print(a[3][2][-1].value())

print(A[3, 2]) # returns a subtensor

print(A[10, -20, 30]) # Error! Index out of range
```

# Tensor Class Attributes & Methods
The *Tensor* class has many attributes that the user can query.

### Tensor.ndim
Number of dimensions

### Tensor.size
Total number of elements

### Tensor.offset
Offset of view, used to calculate position in the underlying data buffer

### Tensor.shape
Shape of tensor

### Tensor.strides
Strides of view, used to calculate position in the underlying data buffer

### Tensor.dtype
Data type of the tensor's elements

### Tensor.contiguous
Whether the tensor's elements are stored in order in its memory chunk

### Tensor.constant
Whether the tensor is 0d (constant) 

### Tensor.value()
Gets the base value of a 0d (constant) tensor

# Tensor Arithmetic

### add(a, b)
Element-wise addition.
```py
out = oxide.add(a, b)
out = a + b # alternative syntax
```
Similarly, subtraction (sub), multiplication (mul), and division (div) all work the same.

### uadd(a, b)
Element-wise in-place addition. The result will be stored in the first tensor.
```py
oxide.uadd(a, b)
a += b # alternative syntax
```
Similarly, subtraction (usub), multiplication (umul), and division (udiv) all work the same.

### ln(a)
Computes the natural log of every element in the tensor.
```py
out = oxide.ln(a)
```

### exp(a)
Computes e^x for every element x in the tensor.
```py
out = oxide.exp(a)
```

### maximum(a, b)
Returns a new tensor with the maximum element taken from both tensors for every index.
```py
out = oxide.maximum(a, b)
```

### minimum(a, b)
Returns a new tensor with the minimum element taken from both tensors for every index.
```py
out = oxide.minimum(a, b)
```

### step(a, b)
Returns a new tensor filled with 0s and 1s indicating whether a[i] > b[i] for every index i.
```py
out = oxide.step(a, b)
```

### matmul2d(a, b)
Performs 2-dimensional matrix multiplication on the two tensors, i.e. [..., a, b] @ [..., b, c] = [..., a, c].
```py
out = oxide.matmul2d(a, b)
out = a @ b # alternative syntax
```

# Tensor Modifications

### set_view(view, value)
Copy the contents of a view to another using the gpu
- **view**: the recipient tensor
- **value**: the source tensor
```py
A = oxide.zeros([7, 4], oxide.float32)
B = oxide.rand([7, 4])

oxide.set_view(A, B)
A[[]] = B # alternative syntax
```

# Tensor Shape Manipulations

### reshape(view, shape, copy = 0)
Returns a tensor with a modified shape that views the original chunk of data (when possible). If the input tensor is not contiguous, then the data will be copied into a new memory.
- **view**: the source tensor
- **shape**: the new desired shape
- **copy**: an optional parameter that can be set to be one of these flags:
    - **AVOID**: avoid duplicating data, throws an error if reshaping is not possible without copying
    - **FORCED**: always duplicate data
```py
A = oxide.ones([2, 6], oxide.int32)
B = oxide.reshape(A, [4, 3], oxide.AVOID)
```

### ravel(view, copy = 0)
Returns a flattened 1d version of the tensor.
- **view**: the source tensor
- **copy**: an optional parameter; see the reshape function above for details
```py
A = oxide.ones([2, 6], oxide.int32)
B = oxide.ravel(A, oxide.AVOID)
``` 

### flatten(view)
Flattens the tensor into a 1d view in-place. If the input tensor is not contiguous, then the function will throw an error.
- **view**: the source tensor
```py
A = oxide.ones([2, 6], oxide.int32)
oxide.flatten(A)
```

### transpose(view, order)
Reorder the axes of the tensor based on the provided order. The ith axis of the output tensor will be the order[i]th axis of the original tensor.
- **view**: the source tensor
- **order**: the desired axes order
```py
A = oxide.ones([3, 4, 5], oxide.int32)
B = oxide.transpose(A, [1, 2, 0])
``` 

# Miscellaneous Functions

### topy(tensor)
Returns the tensor as a python list
- **tensor**: the Oxide tensor
```py
A = oxide.rand([3, 4])
my_list = oxide.topy(A)
print(my_list)
```