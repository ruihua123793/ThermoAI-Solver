#include "thermoai/solver.hpp"
#include "linear_internal.hpp"
#include "system.hpp"
#include <chrono>
#include <mutex>

namespace thermoai {
namespace {
void pack_initial(const HeatProblem &p, const std::vector<double> &full,
                  std::vector<double> &interior) {
    detail::validate_vector(full, p.grid.size(), "Initial temperature");
    const auto nx = p.grid.nx - 2, ny = p.grid.ny - 2;
    interior.resize(nx * ny);
    for (std::size_t j = 0; j < ny; ++j)
        for (std::size_t i = 0; i < nx; ++i)
            interior[j * nx + i] = full[p.grid.index(i + 1, j + 1)];
}
SolverResult thermal_result(const detail::System &system, const LinearSolveResult &linear) {
    SolverResult result;
    static_cast<SolveStatus &>(result) = static_cast<const SolveStatus &>(linear);
    result.temperature = system.unpack(linear.solution);
    return result;
}
} // namespace
std::pair<double, double> residual_norms(const HeatProblem &p, const std::vector<double> &field) {
    detail::ThermalWorkspace storage(p);
    detail::System system(p, storage);
    std::vector<double> interior;
    pack_initial(p, field, interior);
    LinearWorkspace workspace;
    return linear_residual_norms(system, system.rhs, interior, workspace);
}
SolverResult solve(const HeatProblem &p, const SolverConfig &config,
                   const std::vector<double> &initial_temperature) {
    const auto started = std::chrono::steady_clock::now();
    detail::ThermalWorkspace storage(p);
    detail::System system(p, storage);
    LinearWorkspace workspace;
    std::vector<double> initial;
    if (!initial_temperature.empty())
        pack_initial(p, initial_temperature, initial);
    auto result = thermal_result(system, solve_linear(system, system.rhs, config, workspace,
                                                      initial.empty() ? nullptr : &initial));
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
SolverResult solve_jacobi(const HeatProblem &p, const SolverConfig &config,
                          const std::vector<double> &initial_temperature) {
    auto selected = config;
    selected.solver = "jacobi";
    return solve(p, selected, initial_temperature);
}
SolverResult solve_cg(const HeatProblem &p, const SolverConfig &config,
                      const std::vector<double> &initial_temperature) {
    auto selected = config;
    selected.solver = "cg";
    return solve(p, selected, initial_temperature);
}
struct SolverSession::Impl {
    detail::ThermalWorkspace storage;
    LinearWorkspace workspace;
    std::vector<double> initial, previous;
    bool has_previous = false;
    std::mutex mutex;
    explicit Impl(const HeatProblem &prototype) : storage(prototype) {
        workspace.resize(storage.rhs.size());
    }
};
SolverSession::SolverSession(const HeatProblem &prototype) : impl_(new Impl(prototype)) {}
SolverSession::~SolverSession() = default;
SolverResult SolverSession::solve(const HeatProblem &next, const SolverConfig &config,
                                  const std::vector<double> &initial_temperature, bool warm_start) {
    std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock())
        throw std::runtime_error(
            "SolverSession is already solving; use one session per concurrent task");
    const auto started = std::chrono::steady_clock::now();
    impl_->storage.require_compatible(next);
    detail::System system(next, impl_->storage);
    const std::vector<double> *initial = nullptr;
    if (!initial_temperature.empty()) {
        pack_initial(next, initial_temperature, impl_->initial);
        initial = &impl_->initial;
    } else if (warm_start && impl_->has_previous) {
        initial = &impl_->previous;
    }
    auto linear = solve_linear(system, system.rhs, config, impl_->workspace, initial);
    auto result = thermal_result(system, linear);
    impl_->previous = std::move(linear.solution);
    impl_->has_previous = true;
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
void SolverSession::reset() {
    std::unique_lock<std::mutex> lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock())
        throw std::runtime_error("Cannot reset an active SolverSession");
    impl_->has_previous = false;
}
} // namespace thermoai
