#pragma once
#include "thermoai/solver.hpp"
namespace thermoai {
// Optional ThermoAI::cuda component for constant-k Dirichlet problems.
// Build requires nvcc plus a compatible host C++ compiler.
SolverResult solve_cuda(const HeatProblem &, const SolverConfig & = SolverConfig(),
                        int block_x = 16, int block_y = 16, bool shared = false,
                        const std::vector<double> &initial_temperature = {});
int cuda_device_count();
} // namespace thermoai
