#pragma once
#include "thermoai/grid.hpp"
#include <array>
#include <vector>

namespace thermoai {
enum class BoundaryType { Dirichlet, Neumann };
enum class Side : std::size_t { Left = 0, Right = 1, Bottom = 2, Top = 3 };
struct HeatProblem {
    Grid2D grid;
    double k;
    std::vector<double> source;
    std::vector<double> boundary;
    std::array<BoundaryType, 4> boundary_types;
    // Constant outward dT/dn on each Neumann side; not heat flux.
    std::array<double, 4> normal_gradients;
    explicit HeatProblem(Grid2D grid_ = Grid2D(), double k_ = 1.0);
    void validate() const;
};
} // namespace thermoai
