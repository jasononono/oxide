/*
FUNCTIONS.HPP

L3 functions providing basic interface for specific computations (e.g. tensor binary addition).
calling them requires passing either the Dispatcher or Backend object (based on function type)
*/


#pragma once

#include "tensor.hpp"
#include "dispatcher.hpp"
#include "backend.hpp"
#include "common.hpp"
#include <algorithm>


namespace oxide {


    // broadcasting the smaller array to the bigger one:
    // 1. the arrays are aligned to the right
    // 2. axes x, y can be broadcasted if:
    //      - x = y, or
    //      - x = 1 or y = 1 (the single value will be broadcasted to every element of the other array)
    template <typename dtype>
    uint broadcast(Dispatcher& dispatcher, const TensorView<dtype>& a, const TensorView<dtype>& b, const uint ndim, std::vector<uint>& out_shape, std::vector<iint>& a_strides, std::vector<iint>& b_strides);

    // broadcasting an array b to a fixed sized array a
    // 1. b is aligned to the right and must not have more dims than a
    // 2. axes x of a and y of b can be broadcasted if:
    //      - x = y, or
    //      - y = 1
    template <typename dtype>
    void ubroadcast(Dispatcher& dispatcher, const TensorView<dtype>& a, const TensorView<dtype>& b, std::vector<iint>& a_strides, std::vector<iint>& b_strides);

    // broadcasting the smaller array to the bigger one (used for matmul):
    // 1. the arrays are aligned to the right
    // 2. the last two axes must satisfy matmul properties (i.e. [..., a, b] @ [..., b, c] -> [..., a, c])
    // 3. the remaining axes are broadcasted normally
    template <typename dtype>
    uint mmbroadcast(Dispatcher& dispatcher, const TensorView<dtype>& a, const TensorView<dtype>& b, const uint ndim, std::vector<uint>& out_shape, std::vector<iint>& a_strides, std::vector<iint>& b_strides);


    // initialize operations for every arithmetic function (+-*/) and for every numeric dtype

    #define TEMPLATE(dtype) \
    TEMPLATE2D(add, dtype) \
    TEMPLATE2D(sub, dtype) \
    TEMPLATE2D(mul, dtype) \
    TEMPLATE2D(div, dtype)

    // binary operations, e.g. out = a + b
    #define TEMPLATE2D(op, null) template <typename dtype> \
    TensorView<dtype> op(Dispatcher& dispatcher, const TensorView<dtype>& a, const TensorView<dtype>& b);
    TEMPLATE(null)
    #undef TEMPLATE2D

    // unary operations, e.g. a += b
    #define TEMPLATE2D(op, null) template <typename dtype> \
    TensorView<dtype>& u##op(Dispatcher& dispatcher, TensorView<dtype>& a, const TensorView<dtype>& b);
    TEMPLATE(null)
    #undef TEMPLATE2D

    #undef TEMPLATE


    template <typename dtype>
    TensorView<dtype> ln(Dispatcher& dispatcher, const TensorView<dtype>& a); // compute ln(x) for every element x

    template <typename dtype>
    TensorView<dtype> exp(Dispatcher& dispatcher, const TensorView<dtype>& a); // compute e^x for every element x

    template <typename dtype>
    TensorView<dtype> maximum(Dispatcher& dispatcher, const TensorView<dtype>& a, TensorView<dtype>& b); // returns a new tensor with out[i] = max(a[i], b[i]) for all indices

    template <typename dtype>
    TensorView<dtype> minimum(Dispatcher& dispatcher, const TensorView<dtype>& a, TensorView<dtype>& b); // returns a new tensor with out[i] = min(a[i], b[i]) for all indices

    template <typename dtype>
    TensorView<dtype> step(Dispatcher& dispatcher, const TensorView<dtype>& a, TensorView<dtype>& b); // returns a new tensor with out[i] = 1 if a[i] > b[i], otherwise 0 (for all indices)


    template <typename dtype>
    TensorView<dtype> matmul2d(Dispatcher& dispatcher, const TensorView<dtype>& a, const TensorView<dtype>& b); // 2d matrix multiplication


    template <typename dtype>
    TensorView<dtype> make_view(Backend& backend, const std::vector<uint>& shape, const std::vector<dtype>& data); // shortcut for initing from data & shape

    template <typename dtype>
    TensorView<dtype>& set_view(Dispatcher& dispatcher, TensorView<dtype>& a, const TensorView<dtype>& b); // copy values from b to a for every index (functions like the unary operation a = b)


    TensorView<float32> rand(Dispatcher& dispatcher, const std::vector<uint>& shape); // generate float32 tensor randomly filled with elements from range [0, 1)

    template <typename dtype>
    TensorView<dtype> random(Dispatcher& dispatcher, const std::vector<uint>& shape, dtype a, dtype b); // generate tensor randomly filled with elements from range [a, b]


    template <typename dtype>
    TensorView<dtype> filled(Backend& backend, const std::vector<uint>& shape, dtype value); // generate tensor filled with value

    template <typename dtype>
    TensorView<dtype> zeros(Backend& backend, const std::vector<uint>& shape); // generate tensor filled with 0s

    template <typename dtype>
    TensorView<dtype> ones(Backend& backend, const std::vector<uint>& shape); // generate tensor filled with 1s


    template <typename dtype>
    TensorView<dtype> constview(Backend& backend, dtype value); // convert value into 0d tensor


    // these functions below do not modify the underlying data (whenever possible)
    // a.k.a. they're fast

    template <typename dtype>
    TensorView<dtype> reshape(Dispatcher& dispatcher, const TensorView<dtype>& view, const std::vector<uint>& shape, iint copy = 0); // returns a reshaped view without modifying the data (whenever possible). AVOID and FORCED flags are used as copy options

    template <typename dtype>
    TensorView<dtype> ravel(Dispatcher& dispatcher, const TensorView<dtype>& view, iint copy = 0); // returns a flattened 1d view. AVOID and FORCED flags are used as copy options

    template <typename dtype>
    TensorView<dtype>& flatten(TensorView<dtype>& view); // what ravel() does, but modifies the view in-place (if possible)

    template <typename dtype>
    TensorView<dtype> transpose(const TensorView<dtype>& view, const std::vector<uint>& order); // reorder the axes


    // i will implement these later lol (will i tho aaaaaa)

        // template <typename dtype>
        // TensorView<dtype> slice(const TensorView<dtype>& view, const std::vector<std::pair<int, int>>& indices);

        
        // template <typename dtype_old, typename dtype_new>
        // TensorView<dtype_new> as_type(const TensorView<dtype_old>& view);


}