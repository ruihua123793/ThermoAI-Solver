#include "linear_internal.hpp"
#include <chrono>

namespace thermoai {
LinearSolveResult solve_linear_jacobi(const LinearOperator &op, const std::vector<double> &rhs,
                                      const SolverConfig &config, LinearWorkspace &workspace,
                                      const std::vector<double> *initial_guess) {
    const auto started = std::chrono::steady_clock::now();
    detail::prepare(op, rhs, config, workspace, initial_guess);
    op.diagonal(workspace.diagonal);
    detail::validate_vector(workspace.diagonal, op.size(), "Operator diagonal");
    for (double value : workspace.diagonal)
        if (value == 0)
            throw std::invalid_argument("Jacobi requires a nonzero diagonal");
    LinearSolveResult result;
    auto norms = linear_residual_norms(op, rhs, workspace.x, workspace, &workspace.residual);
    detail::set_initial_status(result, norms, config);
    for (std::size_t step = 0; !result.converged && step < config.max_iterations; ++step) {
        const auto iteration = step + 1;
        // x + D^-1(b-Ax) works for any operator exposing a diagonal.
        for (std::size_t n = 0; n < op.size(); ++n) {
            workspace.next[n] = workspace.x[n] + workspace.residual[n] / workspace.diagonal[n];
            if (!std::isfinite(workspace.next[n]))
                throw std::runtime_error("Nonfinite Jacobi update");
        }
        workspace.x.swap(workspace.next);
        result.iterations = iteration;
        // All exit paths have norms for the last iterate. Unchecked iterations
        // still need the residual vector for the next Jacobi update.
        if (iteration == 1 || iteration % config.check_every == 0 ||
            iteration == config.max_iterations) {
            norms = linear_residual_norms(op, rhs, workspace.x, workspace, &workspace.residual);
            result.converged = norms.second <= result.stopping_threshold;
        } else {
            op.residual(rhs, workspace.x, workspace.residual);
            detail::validate_vector(workspace.residual, op.size(), "Jacobi residual");
        }
    }
    detail::finish_status(result, norms);
    result.solution = workspace.x;
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
} // namespace thermoai
