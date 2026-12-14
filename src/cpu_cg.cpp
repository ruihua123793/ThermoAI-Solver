#include "linear_internal.hpp"
#include <chrono>

namespace thermoai {
LinearSolveResult solve_linear_cg(const LinearOperator &op, const std::vector<double> &rhs,
                                  const SolverConfig &config, LinearWorkspace &workspace,
                                  const std::vector<double> *initial_guess,
                                  const Preconditioner *preconditioner) {
    const auto started = std::chrono::steady_clock::now();
    detail::prepare(op, rhs, config, workspace, initial_guess);
    auto apply_preconditioner = [&]() {
        if (preconditioner)
            preconditioner->apply(workspace.residual, workspace.auxiliary);
        else
            workspace.auxiliary = workspace.residual;
        detail::validate_vector(workspace.auxiliary, op.size(), "Preconditioned residual");
    };
    LinearSolveResult result;
    auto norms = linear_residual_norms(op, rhs, workspace.x, workspace, &workspace.residual);
    std::size_t checked_iteration = 0;
    detail::set_initial_status(result, norms, config);
    detail::ScaledDot rz;
    if (!result.converged) {
        apply_preconditioner();
        workspace.direction = workspace.auxiliary;
        rz = detail::dot(workspace.residual, workspace.auxiliary);
    }
    for (std::size_t step = 0; !result.converged && step < config.max_iterations; ++step) {
        const auto iteration = step + 1;
        // A finite A and search direction may still give an underflowed or
        // overflowing A*p before the scaled dot product can help. Apply A to
        // a power-of-two-scaled direction, retaining its scale in the step.
        int direction_exponent = 0;
        std::frexp(detail::linf(workspace.direction), &direction_exponent);
        for (std::size_t n = 0; n < op.size(); ++n)
            workspace.next[n] = std::scalbn(workspace.direction[n], -direction_exponent);
        op.apply(workspace.next, workspace.product);
        detail::validate_vector(workspace.product, op.size(), "Operator product");
        const auto pap = detail::dot(workspace.next, workspace.product);
        if (pap.fraction <= 0 || rz.fraction <= 0) {
            result.termination_reason = "breakdown";
            break;
        }
        auto step_numerator = rz;
        step_numerator.exponent -= direction_exponent;
        for (std::size_t n = 0; n < op.size(); ++n) {
            workspace.x[n] += detail::ratio_product(step_numerator, pap, workspace.next[n]);
            workspace.residual[n] -=
                detail::ratio_product(step_numerator, pap, workspace.product[n]);
        }
        result.iterations = iteration;
        const bool candidate = detail::linf(workspace.residual) <= result.stopping_threshold;
        if (candidate || iteration % config.check_every == 0 ||
            iteration == config.max_iterations) {
            norms = linear_residual_norms(op, rhs, workspace.x, workspace,
                                          candidate ? &workspace.residual : nullptr);
            checked_iteration = iteration;
            result.converged = norms.second <= result.stopping_threshold;
            if (result.converged)
                break;
            if (iteration == config.max_iterations)
                break;
            if (candidate) {
                // Restart when recursive roundoff falsely indicated convergence.
                apply_preconditioner();
                workspace.direction = workspace.auxiliary;
                rz = detail::dot(workspace.residual, workspace.auxiliary);
                continue;
            }
        }
        apply_preconditioner();
        const auto rz_next = detail::dot(workspace.residual, workspace.auxiliary);
        if (rz_next.fraction <= 0) {
            result.termination_reason = "breakdown";
            break;
        }
        for (std::size_t n = 0; n < op.size(); ++n)
            workspace.direction[n] =
                workspace.auxiliary[n] + detail::ratio_product(rz_next, rz, workspace.direction[n]);
        rz = rz_next;
    }
    // Breakdown can end the loop between scheduled true-residual checks.
    if (checked_iteration != result.iterations)
        norms = linear_residual_norms(op, rhs, workspace.x, workspace);
    detail::finish_status(result, norms);
    result.solution = workspace.x;
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
} // namespace thermoai
