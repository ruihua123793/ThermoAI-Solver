#pragma once
#include <cstddef>
#include <string>
#include <vector>

namespace thermoai {
struct SolveStatus {
    std::size_t iterations = 0;
    double residual_linf = 0;
    double residual_rms = 0;
    double initial_residual_linf = 0;
    double stopping_threshold = 0;
    double elapsed_seconds = 0;
    bool converged = false;
    // converged, max_iterations, or breakdown; input errors remain exceptions.
    std::string termination_reason = "max_iterations";
};
struct LinearSolveResult : SolveStatus {
    std::vector<double> solution;
};
struct SolverResult : SolveStatus {
    std::vector<double> temperature;
};
} // namespace thermoai
