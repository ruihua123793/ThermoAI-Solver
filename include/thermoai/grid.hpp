#pragma once
#include <cstddef>

namespace thermoai {
struct Grid2D {
    std::size_t nx, ny;
    double lx, ly;
    explicit Grid2D(std::size_t nx_ = 33, std::size_t ny_ = 33, double lx_ = 1.0, double ly_ = 1.0);
    double dx() const { return lx / static_cast<double>(nx - 1); }
    double dy() const { return ly / static_cast<double>(ny - 1); }
    std::size_t size() const { return nx * ny; }
    std::size_t index(std::size_t i, std::size_t j) const { return j * nx + i; }
    void validate() const;
};
} // namespace thermoai
