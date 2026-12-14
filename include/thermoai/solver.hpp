#pragma once
#include "thermoai/config.hpp"
#include "thermoai/operator.hpp"
#include "thermoai/problem.hpp"
#include "thermoai/result.hpp"
#include <memory>
#include <utility>

namespace thermoai {
SolverResult solve(const HeatProblem &, const SolverConfig & = SolverConfig(),
                   const std::vector<double> &initial_temperature = {});
SolverResult solve_jacobi(const HeatProblem &, const SolverConfig & = SolverConfig(),
                          const std::vector<double> &initial_temperature = {});
SolverResult solve_cg(const HeatProblem &, const SolverConfig & = SolverConfig(),
                      const std::vector<double> &initial_temperature = {});
// Interior RMS and Linf of Q + k*Delta_h T after boundary elimination.
std::pair<double, double> residual_norms(const HeatProblem &, const std::vector<double> &);

// Reuse an operator and working buffers for fixed geometry, k and boundary types.
// Source, boundary values and normal gradients may change between calls.
// Inputs are borrowed only during solve() and must stay fixed until it returns.
// Warm starts use the last finite iterate, including a result that hit its
// iteration limit. An explicit initial field takes priority. Concurrent calls
// to solve()/reset() are rejected; use a separate session for each worker.
class SolverSession {
    struct Impl;
    std::unique_ptr<Impl> impl_;

  public:
    explicit SolverSession(const HeatProblem &prototype);
    ~SolverSession();
    SolverSession(const SolverSession &) = delete;
    SolverSession &operator=(const SolverSession &) = delete;
    SolverResult solve(const HeatProblem &, const SolverConfig & = SolverConfig(),
                       const std::vector<double> &initial_temperature = {},
                       bool warm_start = false);
    void reset();
};
} // namespace thermoai
