#include "thermoai/problem.hpp"
#include <cmath>
#include <stdexcept>

namespace thermoai {
HeatProblem::HeatProblem(Grid2D grid_, double k_)
    : grid(grid_), k(k_), source(grid.size(), 0), boundary(grid.size(), 0),
      boundary_types{BoundaryType::Dirichlet, BoundaryType::Dirichlet, BoundaryType::Dirichlet,
                     BoundaryType::Dirichlet},
      normal_gradients{0, 0, 0, 0} {}
void HeatProblem::validate() const {
    grid.validate();
    if (!std::isfinite(k) || k <= 0)
        throw std::invalid_argument("Thermal conductivity must be positive and finite");
    const double cx = k / grid.dx() / grid.dx();
    const double cy = k / grid.dy() / grid.dy();
    // The actual diagonal depends on Neumann elimination. A very large axis
    // may vanish entirely on a one-cell interior axis; System checks each
    // surviving diagonal after applying that layout.
    if (!std::isfinite(cx) || !std::isfinite(cy) || cx <= 0 || cy <= 0)
        throw std::invalid_argument("Stencil coefficients cannot be represented safely");
    if (source.size() != grid.size() || boundary.size() != grid.size())
        throw std::invalid_argument("Source and boundary arrays must match the full grid size");
    for (const auto value : source)
        if (!std::isfinite(value))
            throw std::invalid_argument("Source contains a nonfinite value");
    for (const auto value : boundary)
        if (!std::isfinite(value))
            throw std::invalid_argument("Boundary contains a nonfinite value");
    bool anchored = false;
    for (std::size_t side = 0; side < 4; ++side) {
        if (boundary_types[side] != BoundaryType::Dirichlet &&
            boundary_types[side] != BoundaryType::Neumann)
            throw std::invalid_argument("Invalid boundary type");
        if (!std::isfinite(normal_gradients[side]))
            throw std::invalid_argument("Normal gradient contains a nonfinite value");
        anchored = anchored || boundary_types[side] == BoundaryType::Dirichlet;
    }
    if (!anchored)
        throw std::invalid_argument(
            "Pure Neumann problems are singular; prescribe at least one Dirichlet side");
}
} // namespace thermoai
