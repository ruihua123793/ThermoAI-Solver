#include "thermoai/grid.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

namespace thermoai {
Grid2D::Grid2D(std::size_t nx_, std::size_t ny_, double lx_, double ly_)
    : nx(nx_), ny(ny_), lx(lx_), ly(ly_) {
    validate();
}
void Grid2D::validate() const {
    if (nx < 3 || ny < 3)
        throw std::invalid_argument("Each grid dimension must include at least 3 nodes");
    if (!std::isfinite(lx) || !std::isfinite(ly) || lx <= 0 || ly <= 0)
        throw std::invalid_argument("Domain lengths must be positive and finite");
    if (nx > std::numeric_limits<std::size_t>::max() / ny)
        throw std::invalid_argument("Grid size overflows size_t");
    // Geometry validation must not impose a unit-conductivity stencil. A tiny
    // spacing can still give representable k/dx/dx for a small conductivity.
    // Physical and backend-specific coefficient checks belong to the problem.
    if (!std::isfinite(dx()) || !std::isfinite(dy()) || dx() <= 0 || dy() <= 0)
        throw std::invalid_argument("Grid spacing cannot be represented safely");
}
} // namespace thermoai
