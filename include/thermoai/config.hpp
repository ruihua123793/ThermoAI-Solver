#pragma once
#include <cstddef>
#include <string>

namespace thermoai {
struct SolverConfig {
    std::string solver = "jacobi";
    double atol = 1e-8;
    double rtol = 0.0;
    std::size_t max_iterations = 200000;
    std::size_t check_every = 25;
    void validate() const;
};
} // namespace thermoai
