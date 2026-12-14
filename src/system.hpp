#pragma once
#include "thermoai/operator.hpp"
#include "thermoai/problem.hpp"
#include <cmath>
#include <stdexcept>

namespace thermoai::detail {
// Persist the stencil and RHS storage, never references to a caller's fields.
struct ThermalWorkspace {
    Grid2D grid;
    double k;
    std::array<BoundaryType, 4> boundary_types;
    double cx, cy;
    std::vector<double> diagonal_values, rhs;
    explicit ThermalWorkspace(const HeatProblem &p)
        : grid(p.grid), k(p.k), boundary_types(p.boundary_types) {
        p.validate();
        cx = k / grid.dx() / grid.dx();
        cy = k / grid.dy() / grid.dy();
        const auto nx = grid.nx - 2, ny = grid.ny - 2;
        diagonal_values.resize(nx * ny);
        rhs.resize(nx * ny);
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i) {
                const auto n = j * nx + i;
                // Count each axis's surviving faces before combining scales.
                // Adding a tiny axis and then subtracting the large Neumann
                // terms can erase a valid diagonal on a thin, single-cell axis.
                const int x_faces = 2 - (i == 0 && p.boundary_types[0] == BoundaryType::Neumann) -
                                    (i + 1 == nx && p.boundary_types[1] == BoundaryType::Neumann);
                const int y_faces = 2 - (j == 0 && p.boundary_types[2] == BoundaryType::Neumann) -
                                    (j + 1 == ny && p.boundary_types[3] == BoundaryType::Neumann);
                diagonal_values[n] = x_faces * cx + y_faces * cy;
                if (!std::isfinite(diagonal_values[n]) || diagonal_values[n] <= 0)
                    throw std::invalid_argument("Eliminated operator diagonal is invalid");
            }
    }
    void require_compatible(const HeatProblem &next) const {
        next.validate();
        const auto &b = next.grid;
        if (grid.nx != b.nx || grid.ny != b.ny || grid.lx != b.lx || grid.ly != b.ly ||
            k != next.k || boundary_types != next.boundary_types)
            throw std::invalid_argument(
                "SolverSession requires unchanged geometry, conductivity and boundary types");
    }
};

struct FaceSum {
    double sum = 0, correction = 0;
    void add(double value) {
        const double next = sum + value;
        correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                       : (value - next) + sum;
        sum = next;
    }
    void add_difference(double c, double neighbor, double center) {
        const double delta = neighbor - center;
        if (!std::isfinite(delta)) {
            // Opposite extreme temperatures can still have a finite weighted flux.
            add(c * neighbor);
            add(-c * center);
            return;
        }
        // Preserve the low part of the subtraction when large opposing
        // neighbors would otherwise hide a much smaller center temperature.
        const double error = std::abs(neighbor) >= std::abs(center)
                                 ? (neighbor - delta) - center
                                 : (-center - delta) + neighbor;
        add(c * delta);
        correction += c * error;
    }
    double value() const { return sum + correction; }
};

// A solve-scoped view. The caller keeps the validated fields alive and fixed.
struct System final : LinearOperator {
    const HeatProblem &p;
    std::size_t nx, ny;
    double cx, cy;
    const std::vector<double> &diagonal_values;
    std::vector<double> &rhs;
    System(const HeatProblem &problem, ThermalWorkspace &storage)
        : p(problem), nx(p.grid.nx - 2), ny(p.grid.ny - 2), cx(storage.cx), cy(storage.cy),
          diagonal_values(storage.diagonal_values), rhs(storage.rhs) {
        refresh_rhs();
    }
    std::size_t size() const override { return nx * ny; }
    void diagonal(std::vector<double> &out) const override { out = diagonal_values; }
    void refresh_rhs() {
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i) {
                const auto n = j * nx + i;
                FaceSum sum;
                sum.add(p.source[p.grid.index(i + 1, j + 1)]);
                auto boundary_term = [&](std::size_t side, std::size_t index, double c, double h) {
                    sum.add(p.boundary_types[side] == BoundaryType::Dirichlet
                                ? c * p.boundary[index]
                                : c * h * p.normal_gradients[side]);
                };
                if (i == 0)
                    boundary_term(0, p.grid.index(0, j + 1), cx, p.grid.dx());
                if (i + 1 == nx)
                    boundary_term(1, p.grid.index(p.grid.nx - 1, j + 1), cx, p.grid.dx());
                if (j == 0)
                    boundary_term(2, p.grid.index(i + 1, 0), cy, p.grid.dy());
                if (j + 1 == ny)
                    boundary_term(3, p.grid.index(i + 1, p.grid.ny - 1), cy, p.grid.dy());
                rhs[n] = sum.value();
                if (!std::isfinite(rhs[n]))
                    throw std::invalid_argument("Eliminated right-hand side overflows");
            }
    }
    // Accumulate individual fluxes. Folding both axes into a single diagonal
    // can drop an entire direction even for a constant temperature field.
    template <bool physical>
    void evaluate(const std::vector<double> &x, std::vector<double> &out) const {
        if (x.size() != size())
            throw std::invalid_argument("Thermal operator input has the wrong size");
        out.resize(size());
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i) {
                const auto n = j * nx + i;
                const auto node = p.grid.index(i + 1, j + 1);
                FaceSum sum;
                if constexpr (physical)
                    sum.add(p.source[node]);
                auto face = [&](std::size_t side, std::size_t other, std::size_t boundary,
                                double c, double h) {
                    if (other != n)
                        sum.add_difference(c, x[other], x[n]);
                    else if (p.boundary_types[side] == BoundaryType::Dirichlet)
                        sum.add_difference(c, physical ? p.boundary[boundary] : 0.0, x[n]);
                    else if constexpr (physical)
                        sum.add(c * h * p.normal_gradients[side]);
                };
                face(0, i > 0 ? n - 1 : n, node - 1, cx, p.grid.dx());
                face(1, i + 1 < nx ? n + 1 : n, node + 1, cx, p.grid.dx());
                face(2, j > 0 ? n - nx : n, node - p.grid.nx, cy, p.grid.dy());
                face(3, j + 1 < ny ? n + nx : n, node + p.grid.nx, cy, p.grid.dy());
                out[n] = physical ? sum.value() : -sum.value();
            }
    }
    void apply(const std::vector<double> &x, std::vector<double> &out) const override {
        evaluate<false>(x, out);
    }
    void residual(const std::vector<double> &b, const std::vector<double> &x,
                  std::vector<double> &out) const override {
        // Only the assembled thermal RHS has the unrounded source/boundary data.
        if (&b == &rhs)
            evaluate<true>(x, out);
        else
            LinearOperator::residual(b, x, out);
    }
    std::vector<double> unpack(const std::vector<double> &x) const {
        auto field = p.boundary;
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i)
                field[p.grid.index(i + 1, j + 1)] = x[j * nx + i];
        for (std::size_t j = 1; j + 1 < p.grid.ny; ++j) {
            if (p.boundary_types[0] == BoundaryType::Neumann)
                field[p.grid.index(0, j)] =
                    field[p.grid.index(1, j)] + p.grid.dx() * p.normal_gradients[0];
            if (p.boundary_types[1] == BoundaryType::Neumann)
                field[p.grid.index(p.grid.nx - 1, j)] =
                    field[p.grid.index(p.grid.nx - 2, j)] + p.grid.dx() * p.normal_gradients[1];
        }
        for (std::size_t i = 1; i + 1 < p.grid.nx; ++i) {
            if (p.boundary_types[2] == BoundaryType::Neumann)
                field[p.grid.index(i, 0)] =
                    field[p.grid.index(i, 1)] + p.grid.dy() * p.normal_gradients[2];
            if (p.boundary_types[3] == BoundaryType::Neumann)
                field[p.grid.index(i, p.grid.ny - 1)] =
                    field[p.grid.index(i, p.grid.ny - 2)] + p.grid.dy() * p.normal_gradients[3];
        }
        // Corners never enter a five-point interior stencil. A touching Dirichlet
        // side wins; at a Neumann/Neumann corner average both extrapolations.
        for (std::size_t sx = 0; sx < 2; ++sx)
            for (std::size_t sy = 0; sy < 2; ++sy) {
                if (p.boundary_types[sx] != BoundaryType::Neumann ||
                    p.boundary_types[sy + 2] != BoundaryType::Neumann)
                    continue;
                auto i = sx ? p.grid.nx - 1 : 0;
                auto j = sy ? p.grid.ny - 1 : 0;
                auto ii = sx ? i - 1 : 1;
                auto jj = sy ? j - 1 : 1;
                const double x_extrapolation =
                    field[p.grid.index(ii, j)] + p.grid.dx() * p.normal_gradients[sx];
                const double y_extrapolation =
                    field[p.grid.index(i, jj)] + p.grid.dy() * p.normal_gradients[sy + 2];
                // Equal-sign extrapolations can each be finite while their sum
                // overflows. The difference form also preserves tiny constants.
                field[p.grid.index(i, j)] =
                    std::signbit(x_extrapolation) == std::signbit(y_extrapolation)
                        ? x_extrapolation + 0.5 * (y_extrapolation - x_extrapolation)
                        : 0.5 * (x_extrapolation + y_extrapolation);
            }
        for (auto value : field)
            if (!std::isfinite(value))
                throw std::runtime_error("Nonfinite solution value");
        return field;
    }
};
} // namespace thermoai::detail
