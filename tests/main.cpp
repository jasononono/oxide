#include <iostream>
#include "oxide.hpp"

namespace ox = oxide;


void run(ox::Backend& backend, ox::Dispatcher& dispatcher) {

    auto a = ox::random<ox::float32>(dispatcher, {4, 4}, 1, 10);
    auto b = ox::random<ox::float32>(dispatcher, {}, 1, 10);

    std::cout << a.get_string() << std::endl;
    std::cout << b.get_string() << std::endl;

    std::cout << ox::step<ox::float32>(dispatcher, a, b).get_string() << std::endl;
}


OXIDE_MAIN(src)