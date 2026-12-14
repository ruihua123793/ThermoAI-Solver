#pragma once
#include "thermoai/operator.hpp"
#include "thermoai/problem.hpp"
#include <cmath>
#include <stdexcept>

namespace thermoai::detail {
// Thermal adapter: the geometry/diagonal are immutable during a session,
// while the boundary/source-dependent right-hand side can be refreshed.
struct System final : LinearOperator {
    const HeatProblem &p;
    std::size_t nx, ny;
    double cx, cy;
    std::vector<double> diagonal_values, rhs;
    static const HeatProblem &checked(const HeatProblem &problem) {
        problem.validate();
        return problem;
    }
    explicit System(const HeatProblem &problem)
        : p(checked(problem)), nx(p.grid.nx - 2), ny(p.grid.ny - 2),
          cx(p.k / p.grid.dx() / p.grid.dx()), cy(p.k / p.grid.dy() / p.grid.dy()),
          diagonal_values(nx * ny), rhs(nx * ny) {
        if (!std::isfinite(cx) || !std::isfinite(cy) || cx <= 0 || cy <= 0)
            throw std::invalid_argument(
                "Thermal stencil coefficients cannot be represented safely");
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
        refresh_rhs();
    }
    std::size_t size() const override { return nx * ny; }
    void diagonal(std::vector<double> &out) const override { out = diagonal_values; }
    void refresh_rhs() {
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i) {
                const auto n = j * nx + i;
                double sum = p.source[p.grid.index(i + 1, j + 1)], correction = 0;
                auto add = [&](double value) {
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Eliminated boundary contribution overflows");
                    const double next = sum + value;
                    if (!std::isfinite(next))
                        throw std::invalid_argument("Eliminated right-hand side overflows");
                    // Neumaier summation preserves the source when large,
                    // opposing boundary contributions cancel each other.
                    correction += std::abs(sum) >= std::abs(value) ? (sum - next) + value
                                                                   : (value - next) + sum;
                    sum = next;
                };
                auto boundary_term = [&](std::size_t side, std::size_t index, double c, double h) {
                    add(p.boundary_types[side] == BoundaryType::Dirichlet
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
                rhs[n] = sum + correction;
                if (!std::isfinite(rhs[n]))
                    throw std::invalid_argument("Eliminated right-hand side overflows");
            }
    }
    double neighbors(const std::vector<double> &x, std::size_t i, std::size_t j) const {
        const auto n = j * nx + i;
        double value = 0;
        if (i > 0)
            value += cx * x[n - 1];
        if (i + 1 < nx)
            value += cx * x[n + 1];
        if (j > 0)
            value += cy * x[n - nx];
        if (j + 1 < ny)
            value += cy * x[n + nx];
        return value;
    }
    void apply(const std::vector<double> &x, std::vector<double> &ax) const override {
        if (x.size() != size())
            throw std::invalid_argument("Thermal operator input has the wrong size");
        ax.resize(size());
        for (std::size_t j = 0; j < ny; ++j)
            for (std::size_t i = 0; i < nx; ++i) {
                const auto n = j * nx + i;
                ax[n] = diagonal_values[n] * x[n] - neighbors(x, i, j);
            }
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
