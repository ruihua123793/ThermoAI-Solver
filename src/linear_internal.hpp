#pragma once
#include "thermoai/operator.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace thermoai::detail {
inline void validate_vector(const std::vector<double> &values, std::size_t size, const char *name) {
    if (values.size() != size)
        throw std::invalid_argument(std::string(name) + " has the wrong size");
    for (double value : values)
        if (!std::isfinite(value))
            throw std::invalid_argument(std::string(name) + " contains a nonfinite value");
}
// CG needs ratios of dot products, not necessarily representable dot products.
// Separating the power of two also works where long double equals double.
struct ScaledDot {
    double fraction = 0;
    int exponent = 0;
};
inline ScaledDot dot(const std::vector<double> &x, const std::vector<double> &y) {
    int maximum_exponent = std::numeric_limits<int>::min();
    for (std::size_t n = 0; n < x.size(); ++n) {
        if (x[n] == 0 || y[n] == 0)
            continue;
        int x_exponent = 0, y_exponent = 0;
        std::frexp(x[n], &x_exponent);
        std::frexp(y[n], &y_exponent);
        maximum_exponent = std::max(maximum_exponent, x_exponent + y_exponent);
    }
    if (maximum_exponent == std::numeric_limits<int>::min())
        return {};
    double sum = 0, correction = 0;
    for (std::size_t n = 0; n < x.size(); ++n) {
        if (x[n] == 0 || y[n] == 0)
            continue;
        int x_exponent = 0, y_exponent = 0;
        const double x_fraction = std::frexp(x[n], &x_exponent);
        const double y_fraction = std::frexp(y[n], &y_exponent);
        const double product =
            std::scalbn(x_fraction * y_fraction, x_exponent + y_exponent - maximum_exponent);
        const double adjusted = product - correction;
        const double next = sum + adjusted;
        correction = (next - sum) - adjusted;
        sum = next;
    }
    if (!std::isfinite(sum))
        throw std::runtime_error("Nonfinite iterative dot product");
    int sum_exponent = 0;
    const double fraction = std::frexp(sum, &sum_exponent);
    return {fraction, maximum_exponent + sum_exponent};
}
// Form (numerator / denominator) * value without first materializing a
// possibly unrepresentable ratio. The final vector increment must be finite.
inline double ratio_product(ScaledDot numerator, ScaledDot denominator, double value) {
    if (value == 0)
        return 0;
    int exponent = 0;
    const double fraction = std::frexp(value, &exponent);
    return std::scalbn((numerator.fraction / denominator.fraction) * fraction,
                       numerator.exponent - denominator.exponent + exponent);
}
struct ScaledSquares {
    double scale = 0;
    double sum = 0;
    void add(double value) {
        const double absolute = std::abs(value);
        if (absolute > scale) {
            const double relative = scale / absolute;
            sum = 1 + sum * relative * relative;
            scale = absolute;
        } else if (absolute > 0) {
            const double relative = absolute / scale;
            sum += relative * relative;
        }
    }
    double rms(std::size_t count) const {
        return scale * std::sqrt(sum / static_cast<double>(count));
    }
};
inline double linf(const std::vector<double> &values) {
    double maximum = 0;
    for (double value : values) {
        if (!std::isfinite(value))
            throw std::runtime_error("Nonfinite iteration vector");
        maximum = std::max(maximum, std::abs(value));
    }
    return maximum;
}
inline void prepare(const LinearOperator &op, const std::vector<double> &rhs,
                    const SolverConfig &config, LinearWorkspace &workspace,
                    const std::vector<double> *initial_guess) {
    config.validate();
    if (op.size() == 0)
        throw std::invalid_argument("Linear operator must not be empty");
    validate_vector(rhs, op.size(), "Right-hand side");
    if (initial_guess)
        validate_vector(*initial_guess, op.size(), "Initial guess");
    workspace.resize(op.size());
    if (initial_guess)
        workspace.x = *initial_guess;
    else
        std::fill(workspace.x.begin(), workspace.x.end(), 0.0);
}
inline void set_initial_status(LinearSolveResult &result, std::pair<double, double> norms,
                               const SolverConfig &config) {
    result.initial_residual_linf = norms.second;
    result.stopping_threshold = config.atol + config.rtol * norms.second;
    if (!std::isfinite(result.stopping_threshold))
        throw std::invalid_argument("Stopping threshold overflows");
    result.converged = norms.second <= result.stopping_threshold;
}
inline void finish_status(LinearSolveResult &result, std::pair<double, double> norms) {
    result.residual_rms = norms.first;
    result.residual_linf = norms.second;
    result.converged = norms.second <= result.stopping_threshold;
    if (result.converged)
        result.termination_reason = "converged";
}
} // namespace thermoai::detail
