#include "thermoai/operator.hpp"
#include "linear_internal.hpp"
#include <cmath>
#include <stdexcept>

namespace thermoai {
void SolverConfig::validate() const {
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0 ||
        (atol == 0 && rtol == 0))
        throw std::invalid_argument("At least one positive finite tolerance is required");
    if (max_iterations == 0 || check_every == 0)
        throw std::invalid_argument("Iteration and check counts must be positive");
}
void LinearOperator::diagonal(std::vector<double> &) const {
    throw std::invalid_argument("This operator does not expose a diagonal for Jacobi");
}
void LinearWorkspace::resize(std::size_t size) {
    for (auto *values : {&x, &residual, &direction, &product, &auxiliary, &next, &diagonal})
        values->resize(size);
}
DiagonalPreconditioner::DiagonalPreconditioner(const LinearOperator &op) {
    op.diagonal(inverse_);
    detail::validate_vector(inverse_, op.size(), "Operator diagonal");
    for (double &value : inverse_) {
        if (value <= 0)
            throw std::invalid_argument("CG diagonal preconditioner requires a positive diagonal");
        value = 1.0 / value;
        if (!std::isfinite(value))
            throw std::invalid_argument("Preconditioner coefficients overflow");
    }
}
void DiagonalPreconditioner::apply(const std::vector<double> &residual,
                                   std::vector<double> &out) const {
    detail::validate_vector(residual, inverse_.size(), "Preconditioner residual");
    out.resize(inverse_.size());
    for (std::size_t n = 0; n < inverse_.size(); ++n)
        out[n] = residual[n] * inverse_[n];
}
std::pair<double, double> linear_residual_norms(const LinearOperator &op,
                                                const std::vector<double> &rhs,
                                                const std::vector<double> &x,
                                                LinearWorkspace &workspace,
                                                std::vector<double> *residual) {
    detail::validate_vector(rhs, op.size(), "Right-hand side");
    detail::validate_vector(x, op.size(), "Solution");
    if (op.size() == 0)
        throw std::invalid_argument("Linear operator must not be empty");
    workspace.product.resize(op.size());
    op.apply(x, workspace.product);
    detail::validate_vector(workspace.product, op.size(), "Operator product");
    if (residual)
        residual->resize(op.size());
    detail::ScaledSquares squares;
    for (std::size_t n = 0; n < op.size(); ++n) {
        const double value = rhs[n] - workspace.product[n];
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite true residual");
        if (residual)
            (*residual)[n] = value;
        squares.add(value);
    }
    const double rms = squares.rms(op.size());
    if (!std::isfinite(rms))
        throw std::runtime_error("True residual RMS overflows");
    return {rms, squares.scale};
}
LinearSolveResult solve_linear(const LinearOperator &op, const std::vector<double> &rhs,
                               const SolverConfig &config, LinearWorkspace &workspace,
                               const std::vector<double> *initial_guess,
                               const Preconditioner *preconditioner) {
    if (config.solver == "cg")
        return solve_linear_cg(op, rhs, config, workspace, initial_guess, preconditioner);
    if (config.solver == "jacobi") {
        if (preconditioner)
            throw std::invalid_argument("Jacobi does not accept a CG preconditioner");
        return solve_linear_jacobi(op, rhs, config, workspace, initial_guess);
    }
    throw std::invalid_argument("Unknown solver: " + config.solver);
}
} // namespace thermoai
