#include "cuda_solver.hpp"
#include "jacobi_kernels.cuh"
#include "jacobi_shared.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(status));
}
class DeviceField {
    double *pointer_ = nullptr;

  public:
    explicit DeviceField(std::size_t size) {
        check(cudaMalloc(reinterpret_cast<void **>(&pointer_), size * sizeof(double)));
    }
    ~DeviceField() {
        if (pointer_)
            cudaFree(pointer_);
    }
    DeviceField(const DeviceField &) = delete;
    DeviceField &operator=(const DeviceField &) = delete;
    double *get() const { return pointer_; }
};
} // namespace

namespace thermoai {
int cuda_device_count() {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    return count;
}
SolverResult solve_cuda(const HeatProblem &problem, const SolverConfig &config, int block_x,
                        int block_y, bool shared, const std::vector<double> &initial_temperature) {
    problem.validate();
    config.validate();
    if (config.solver != "jacobi")
        throw std::invalid_argument("Native CUDA supports Jacobi only");
    const double ax = 1.0 / problem.grid.dx() / problem.grid.dx();
    const double ay = 1.0 / problem.grid.dy() / problem.grid.dy();
    const double inverse_k = 1.0 / problem.k;
    const double diagonal = 2 * (ax + ay);
    const double inverse_diagonal = 1.0 / diagonal;
    // A zero coefficient can hide a nonzero physical residual and must never
    // be accepted as a converged discretization.
    for (double value : {ax, ay, inverse_k, diagonal, inverse_diagonal, problem.k * ax,
                         problem.k * ay, problem.k * diagonal})
        if (!std::isfinite(value) || value <= 0)
            throw std::invalid_argument("CUDA update coefficients cannot be represented safely");
    for (auto type : problem.boundary_types)
        if (type != BoundaryType::Dirichlet)
            throw std::invalid_argument("CUDA currently supports Dirichlet boundaries only");
    if (block_x <= 0 || block_y <= 0 || static_cast<long long>(block_x) * block_y > 1024)
        throw std::invalid_argument("Invalid CUDA block dimensions");
    if (problem.grid.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("CUDA grid exceeds integer indexing");
    int device = 0;
    check(cudaGetDevice(&device));
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device));
    if (block_x > properties.maxThreadsDim[0] || block_y > properties.maxThreadsDim[1] ||
        block_x * block_y > properties.maxThreadsPerBlock)
        throw std::invalid_argument("CUDA block exceeds device limits");
    const std::size_t shared_bytes = shared ? (block_x + 2) * (block_y + 2) * sizeof(double) : 0;
    if (shared_bytes > properties.sharedMemPerBlock)
        throw std::invalid_argument("CUDA shared tile exceeds device limit");
    const dim3 block(block_x, block_y),
        grid((problem.grid.nx - 1) / static_cast<std::size_t>(block_x) + 1,
             (problem.grid.ny - 1) / static_cast<std::size_t>(block_y) + 1);
    if (grid.x > static_cast<unsigned int>(properties.maxGridSize[0]) ||
        grid.y > static_cast<unsigned int>(properties.maxGridSize[1]))
        throw std::invalid_argument("CUDA grid exceeds device launch limits");
    const auto started = std::chrono::steady_clock::now();
    const int nx = static_cast<int>(problem.grid.nx), ny = static_cast<int>(problem.grid.ny);
    const std::size_t count = problem.grid.size(), bytes = count * sizeof(double);
    SolverResult result;
    result.temperature.assign(count, 0.0);
    if (!initial_temperature.empty()) {
        if (initial_temperature.size() != count)
            throw std::invalid_argument("Initial temperature has the wrong size");
        for (double value : initial_temperature)
            if (!std::isfinite(value))
                throw std::invalid_argument("Initial temperature contains a nonfinite value");
        result.temperature = initial_temperature;
    }
    for (int j = 0; j < ny; ++j)
        for (int i = 0; i < nx; ++i)
            if (i == 0 || i == nx - 1 || j == 0 || j == ny - 1)
                result.temperature[j * nx + i] = problem.boundary[j * nx + i];
    DeviceField first(count), second(count), q(count), residual(count);
    check(cudaMemcpy(first.get(), result.temperature.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(second.get(), result.temperature.data(), bytes, cudaMemcpyHostToDevice));
    check(cudaMemcpy(q.get(), problem.source.data(), bytes, cudaMemcpyHostToDevice));
    double *old_t = first.get();
    double *new_t = second.get();
    std::vector<double> host_residual(count);
    auto norms = [&]() {
        residual_field<<<(count + 255) / 256, 256>>>(old_t, q.get(), residual.get(), nx, ny, ax, ay,
                                                     problem.k);
        check(cudaGetLastError());
        // The native library evaluates residual norms on the host; the Python
        // NVRTC interface uses the shared device reduction kernel.
        check(cudaMemcpy(host_residual.data(), residual.get(), bytes, cudaMemcpyDeviceToHost));
        double maximum = 0.0;
        for (int j = 1; j < ny - 1; ++j)
            for (int i = 1; i < nx - 1; ++i) {
                const double r = host_residual[j * nx + i];
                if (!std::isfinite(r))
                    throw std::runtime_error("Non-finite CUDA residual");
                maximum = std::max(maximum, std::abs(r));
            }
        double scaled_sum = 0;
        if (maximum > 0)
            for (int j = 1; j < ny - 1; ++j)
                for (int i = 1; i < nx - 1; ++i) {
                    const double relative = host_residual[j * nx + i] / maximum;
                    scaled_sum += relative * relative;
                }
        result.residual_linf = maximum;
        result.residual_rms = maximum * std::sqrt(scaled_sum / ((nx - 2.0) * (ny - 2.0)));
        if (!std::isfinite(result.residual_rms))
            throw std::runtime_error("CUDA residual norm overflow");
    };
    norms();
    result.initial_residual_linf = result.residual_linf;
    result.stopping_threshold = config.atol + config.rtol * result.initial_residual_linf;
    if (!std::isfinite(result.stopping_threshold))
        throw std::invalid_argument("CUDA stopping threshold overflow");
    if (result.residual_linf > result.stopping_threshold)
        for (std::size_t step = 0; step < config.max_iterations; ++step) {
            const auto iteration = step + 1;
            if (shared)
                jacobi_shared<<<grid, block, shared_bytes>>>(old_t, new_t, q.get(), nx, ny, ax, ay,
                                                             inverse_k, inverse_diagonal);
            else
                jacobi_naive<<<grid, block>>>(old_t, new_t, q.get(), nx, ny, ax, ay, inverse_k,
                                              inverse_diagonal);
            check(cudaGetLastError());
            std::swap(old_t, new_t);
            result.iterations = iteration;
            if (iteration % config.check_every == 0 || iteration == config.max_iterations) {
                norms();
                if (result.residual_linf <= result.stopping_threshold)
                    break;
            }
        }
    norms();
    result.converged = result.residual_linf <= result.stopping_threshold;
    result.termination_reason = result.converged ? "converged" : "max_iterations";
    check(cudaMemcpy(result.temperature.data(), old_t, bytes, cudaMemcpyDeviceToHost));
    result.elapsed_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return result;
}
} // namespace thermoai
