#include <thermoai/solver.hpp>
#ifdef CHECK_CUDA
#include <thermoai/cuda/cuda_solver.hpp>
#endif
#include <algorithm>
#include <cmath>

struct Identity : thermoai::LinearOperator {
    mutable int calls = 0;
    std::size_t size() const override { return 2; }
    void apply(const std::vector<double> &x, std::vector<double> &out) const override {
        ++calls;
        out = x;
    }
    void diagonal(std::vector<double> &out) const override { out.assign(2, 1.0); }
};

int main() {
    thermoai::HeatProblem problem(thermoai::Grid2D(9, 9));
    std::fill(problem.boundary.begin(), problem.boundary.end(), 1.0);
    thermoai::SolverConfig config;
    config.solver = "cg";
    const auto result = thermoai::solve(problem, config);
    if (!result.converged)
        return 1;
    for (const auto value : result.temperature)
        if (!std::isfinite(value) || std::abs(value - 1.0) > 1e-8)
            return 2;

    // Count operator applications independently from the built-in heat stencil.
    thermoai::LinearWorkspace workspace;
    const std::vector<double> rhs{1.0, 1.0};
    for (const char *method : {"cg", "jacobi"}) {
        Identity op;
        config.solver = method;
        const auto initial = thermoai::solve_linear(op, rhs, config, workspace, &rhs);
        if (!initial.converged || initial.iterations != 0 || op.calls != 1)
            return 3;
        op.calls = 0;
        const auto solved = thermoai::solve_linear(op, rhs, config, workspace);
        if (!solved.converged || solved.iterations != 1 || solved.solution != rhs ||
            op.calls != (config.solver == "cg" ? 3 : 2))
            return 4;
    }
#ifdef CHECK_CUDA
    if (thermoai::cuda_device_count() < 1)
        return 5;
#endif
    return 0;
}
