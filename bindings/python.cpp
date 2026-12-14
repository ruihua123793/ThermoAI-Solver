#include "thermoai/solver.hpp"
#if defined(THERMOAI_HAS_NATIVE_CUDA) && THERMOAI_HAS_NATIVE_CUDA
#include "thermoai/cuda/cuda_solver.hpp"
#endif
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdexcept>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

namespace {
Array real_field(const py::handle &value, const char *name) {
    auto raw = py::array::ensure(value);
    if (!raw)
        throw std::invalid_argument(std::string(name) + " must be a real numeric array");
    const char kind = raw.dtype().kind();
    if (kind != 'f' && kind != 'i' && kind != 'u')
        throw std::invalid_argument(std::string(name) + " must contain real numeric values");
    auto result = Array::ensure(raw);
    if (!result)
        throw std::invalid_argument(std::string(name) + " cannot be converted to float64");
    return result;
}
std::array<thermoai::BoundaryType, 4> parse_types(const std::vector<std::string> &values) {
    if (values.size() != 4)
        throw std::invalid_argument("Four boundary types are required");
    std::array<thermoai::BoundaryType, 4> result;
    for (std::size_t side = 0; side < 4; ++side) {
        if (values[side] == "dirichlet")
            result[side] = thermoai::BoundaryType::Dirichlet;
        else if (values[side] == "neumann")
            result[side] = thermoai::BoundaryType::Neumann;
        else
            throw std::invalid_argument("Unknown boundary type");
    }
    return result;
}
void require_shape(const Array &array, const thermoai::Grid2D &grid, const char *name) {
    if (array.ndim() != 2 || array.shape(0) != static_cast<py::ssize_t>(grid.ny) ||
        array.shape(1) != static_cast<py::ssize_t>(grid.nx))
        throw std::invalid_argument(std::string(name) + " must have shape (ny,nx)");
}
struct InputFields {
    Array source, boundary;
    std::array<double, 4> gradients;
    static void validate(const Array &field, const thermoai::Grid2D &grid, const char *name) {
        if (field.ndim() != 0)
            require_shape(field, grid, name);
        else if (!std::isfinite(*field.data()))
            throw std::invalid_argument(std::string(name) + " scalar must be finite");
    }
    static void copy_field(const Array &field, std::vector<double> &out) {
        if (field.ndim() == 0)
            std::fill(out.begin(), out.end(), *field.data());
        else
            std::copy_n(field.data(), out.size(), out.begin());
    }
    InputFields(const thermoai::Grid2D &grid, const py::object &source_value,
                const py::object &boundary_value, const std::vector<double> &normal_gradients)
        : source(real_field(source_value, "Source")),
          boundary(real_field(boundary_value, "Boundary")) {
        validate(source, grid, "Source");
        validate(boundary, grid, "Boundary");
        if (normal_gradients.size() != gradients.size())
            throw std::invalid_argument("Four normal gradients are required");
        std::copy(normal_gradients.begin(), normal_gradients.end(), gradients.begin());
    }
    void snapshot(thermoai::HeatProblem &problem) const {
        copy_field(source, problem.source);
        copy_field(boundary, problem.boundary);
        problem.normal_gradients = gradients;
    }
};
thermoai::HeatProblem make_problem(const thermoai::Grid2D &grid, double k,
                                   const py::object &source_value, const py::object &boundary_value,
                                   const std::array<thermoai::BoundaryType, 4> &types,
                                   const std::vector<double> &gradients) {
    InputFields fields(grid, source_value, boundary_value, gradients);
    thermoai::HeatProblem problem(grid, k);
    fields.snapshot(problem);
    problem.boundary_types = types;
    return problem;
}
std::vector<double> initial_field(const py::object &value, const thermoai::Grid2D &grid) {
    if (value.is_none())
        return {};
    auto array = real_field(value, "Initial temperature");
    require_shape(array, grid, "Initial temperature");
    return {array.data(), array.data() + grid.size()};
}
thermoai::SolverConfig configuration(const std::string &method, double atol, double rtol,
                                     std::size_t maximum, std::size_t period) {
    thermoai::SolverConfig config;
    config.solver = method;
    config.atol = atol;
    config.rtol = rtol;
    config.max_iterations = maximum;
    config.check_every = period;
    return config;
}
py::dict output(const thermoai::SolverResult &result, const thermoai::Grid2D &grid,
                const std::string &backend) {
    Array temperature({static_cast<py::ssize_t>(grid.ny), static_cast<py::ssize_t>(grid.nx)});
    std::copy(result.temperature.begin(), result.temperature.end(), temperature.mutable_data());
    py::dict values;
    values["temperature"] = std::move(temperature);
    values["iterations"] = result.iterations;
    values["residual_linf"] = result.residual_linf;
    values["residual_rms"] = result.residual_rms;
    values["initial_residual_linf"] = result.initial_residual_linf;
    values["stopping_threshold"] = result.stopping_threshold;
    values["elapsed_seconds"] = result.elapsed_seconds;
    values["converged"] = result.converged;
    values["termination_reason"] = result.termination_reason;
    values["backend"] = backend;
    values["timing_scope"] = "native solve including setup, excludes binding array copies";
    return values;
}
class NativeSession {
    thermoai::HeatProblem problem_;
    std::unique_ptr<thermoai::SolverSession> session_;
    std::mutex mutex_;
    std::unique_lock<std::mutex> lock_session() {
        std::unique_lock<std::mutex> lock(mutex_, std::try_to_lock);
        if (!lock.owns_lock())
            throw std::runtime_error("SolverSession is already solving");
        return lock;
    }

  public:
    NativeSession(std::size_t nx, std::size_t ny, double lx, double ly, double k,
                  const std::vector<std::string> &types)
        : problem_(thermoai::Grid2D(nx, ny, lx, ly), k) {
        problem_.boundary_types = parse_types(types);
        session_ = std::make_unique<thermoai::SolverSession>(problem_);
    }
    py::dict solve(const py::object &source, const py::object &boundary, const std::string &method,
                   double atol, double rtol, std::size_t maximum, std::size_t period,
                   const std::vector<double> &gradients, const py::object &initial,
                   bool warm_start) {
        auto start = initial_field(initial, problem_.grid);
        auto config = configuration(method, atol, rtol, maximum, period);
        InputFields fields(problem_.grid, source, boundary, gradients);
        thermoai::SolverResult result;
        {
            // Protect the reusable snapshot even for direct native callers.
            // No Python-owned buffer is accessed while the GIL is released.
            auto lock = lock_session();
            fields.snapshot(problem_);
            py::gil_scoped_release release;
            result = session_->solve(problem_, config, start, warm_start);
        }
        return output(result, problem_.grid, "cpp_" + method);
    }
    void reset() {
        auto lock = lock_session();
        session_->reset();
    }
};
} // namespace

PYBIND11_MODULE(_thermoai, module) {
    module.doc() = "Reusable matrix-free thermal solvers";
    module.def(
        "solve",
        [](std::size_t nx, std::size_t ny, double lx, double ly, double k, const py::object &source,
           const py::object &boundary, const std::string &method, double atol, double rtol,
           std::size_t maximum, std::size_t period, const std::vector<std::string> &types,
           const std::vector<double> &gradients, const py::object &initial) {
            thermoai::Grid2D grid(nx, ny, lx, ly);
            auto problem = make_problem(grid, k, source, boundary, parse_types(types), gradients);
            auto start = initial_field(initial, grid);
            auto config = configuration(method, atol, rtol, maximum, period);
            thermoai::SolverResult result;
            {
                py::gil_scoped_release release;
                result = thermoai::solve(problem, config, start);
            }
            return output(result, grid, "cpp_" + method);
        },
        py::arg("nx"), py::arg("ny"), py::arg("lx"), py::arg("ly"), py::arg("k"), py::arg("source"),
        py::arg("boundary"), py::arg("solver") = "cg", py::arg("atol") = 1e-8,
        py::arg("rtol") = 0.0, py::arg("max_iterations") = 200000, py::arg("check_every") = 25,
        py::arg("boundary_types") = std::vector<std::string>(4, "dirichlet"),
        py::arg("normal_gradients") = std::vector<double>(4, 0.0),
        py::arg("initial_temperature") = py::none());

    py::class_<NativeSession>(module, "SolverSession")
        .def(py::init<std::size_t, std::size_t, double, double, double,
                      const std::vector<std::string> &>(),
             py::arg("nx"), py::arg("ny"), py::arg("lx") = 1.0, py::arg("ly") = 1.0,
             py::arg("k") = 1.0,
             py::arg("boundary_types") = std::vector<std::string>(4, "dirichlet"))
        .def("solve", &NativeSession::solve, py::arg("source"), py::arg("boundary"),
             py::arg("solver") = "cg", py::arg("atol") = 1e-8, py::arg("rtol") = 0.0,
             py::arg("max_iterations") = 200000, py::arg("check_every") = 25,
             py::arg("normal_gradients") = std::vector<double>(4, 0.0),
             py::arg("initial_temperature") = py::none(), py::arg("warm_start") = false)
        .def("reset", &NativeSession::reset);

#if defined(THERMOAI_HAS_NATIVE_CUDA) && THERMOAI_HAS_NATIVE_CUDA
    module.attr("native_cuda_available") = true;
    module.def("cuda_device_count", &thermoai::cuda_device_count);
    module.def(
        "solve_cuda",
        [](std::size_t nx, std::size_t ny, double lx, double ly, double k, const py::object &source,
           const py::object &boundary, const std::string &method, double atol, double rtol,
           std::size_t maximum, std::size_t period, const std::vector<std::string> &types,
           const std::vector<double> &gradients, int block_x, int block_y, bool shared,
           const py::object &initial) {
            if (method != "jacobi")
                throw std::invalid_argument("Native CUDA currently supports Jacobi only");
            thermoai::Grid2D grid(nx, ny, lx, ly);
            if (grid.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                throw std::invalid_argument("CUDA grid exceeds the 32-bit index range");
            auto problem = make_problem(grid, k, source, boundary, parse_types(types), gradients);
            auto start = initial_field(initial, grid);
            auto config = configuration(method, atol, rtol, maximum, period);
            thermoai::SolverResult result;
            {
                py::gil_scoped_release release;
                result = thermoai::solve_cuda(problem, config, block_x, block_y, shared, start);
            }
            return output(result, grid, shared ? "cuda_native_shared" : "cuda_native_global");
        },
        py::arg("nx"), py::arg("ny"), py::arg("lx"), py::arg("ly"), py::arg("k"), py::arg("source"),
        py::arg("boundary"), py::arg("solver") = "jacobi", py::arg("atol") = 1e-8,
        py::arg("rtol") = 0.0, py::arg("max_iterations") = 200000, py::arg("check_every") = 25,
        py::arg("boundary_types") = std::vector<std::string>(4, "dirichlet"),
        py::arg("normal_gradients") = std::vector<double>(4, 0.0), py::arg("block_x") = 16,
        py::arg("block_y") = 16, py::arg("shared") = false,
        py::arg("initial_temperature") = py::none());
#else
    module.attr("native_cuda_available") = false;
    module.def("cuda_device_count", []() { return 0; });
#endif
}
