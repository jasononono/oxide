#include <iostream>
#include "oxide.hpp"

namespace ox = oxide;


void run(ox::Backend& backend, ox::Dispatcher& dispatcher) {

    auto a = ox::ones<ox::int32>(backend, {10, 4});
    auto b = ox::ones<ox::int32>(backend, {4, 1});
    a = ox::transpose<ox::int32>(a, {1, 0});
    std::cout << a.get_string() << std::endl;
    a = ox::reshape<ox::int32>(dispatcher, a, {4, 10}, ox::FORCED);

    // std::cout << a.contiguous() << std::endl;
    // for (int i : a.get_shape()) {
    //     std::cout << i << " ";
    // } std::cout << '\n';
    // for (int i : a.get_strides()) {
    //     std::cout << i << " ";
    // } std::cout << '\n';

    std::cout << ox::sub<ox::int32>(dispatcher, a, b).get_string() << std::endl;
    ox::usub<ox::int32>(dispatcher, a, b);
    std::cout << a.get_string() << std::endl;
}


OXIDE_MAIN(src)