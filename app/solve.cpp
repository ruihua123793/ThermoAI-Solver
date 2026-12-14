#include "thermoai/solver.hpp"
#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

namespace {
std::size_t positive_count(const std::string &value) {
    if (value.empty())
        throw std::invalid_argument("Empty count");
    for (unsigned char character : value)
        if (!std::isdigit(character))
            throw std::invalid_argument("Counts must be positive decimal integers");
    const auto parsed = std::stoull(value);
    if (parsed == 0 ||
        parsed > static_cast<unsigned long long>(std::numeric_limits<std::size_t>::max()))
        throw std::invalid_argument("Count out of range");
    return static_cast<std::size_t>(parsed);
}

double real_value(const std::string &value) {
    std::size_t consumed = 0;
    const auto parsed = std::stod(value, &consumed);
    if (consumed != value.size())
        throw std::invalid_argument("Trailing characters in numeric value");
    return parsed;
}
} // namespace

int main(int argc, char **argv) {
    try {
        std::size_t nx = 33, ny = 33;
        double lx = 1, ly = 1, k = 1, source = 0;
        double left = 120, right = 0, bottom = 0, top = 0;
        thermoai::SolverConfig config;
        config.solver = "cg";
        std::string output;
        for (int argument = 1; argument < argc; ++argument) {
            const std::string key = argv[argument];
            if (key == "--help") {
                std::cout << "thermoai_cli [--nx N --ny N --lx L --ly L --k K] "
                             "[--source Q --left T --right T --bottom T --top T] "
                             "[--solver jacobi|cg --atol T --rtol T --max-iter N "
                             "--check-every N --output temperature.csv]\n"
                             "Solves -k*Delta(T)=Q with constant Q and fixed edge temperatures.\n"
                             "Defaults: 33x33 unit domain, k=1, Q=0, left=120, other edges=0, CG.\n"
                             "Bottom/top edge values own the four corner nodes.\n";
                return 0;
            }
            if (argument + 1 == argc)
                throw std::invalid_argument("Missing value for " + key);
            const std::string value = argv[++argument];
            if (key == "--nx")
                nx = positive_count(value);
            else if (key == "--ny")
                ny = positive_count(value);
            else if (key == "--lx")
                lx = real_value(value);
            else if (key == "--ly")
                ly = real_value(value);
            else if (key == "--k")
                k = real_value(value);
            else if (key == "--source")
                source = real_value(value);
            else if (key == "--left")
                left = real_value(value);
            else if (key == "--right")
                right = real_value(value);
            else if (key == "--bottom")
                bottom = real_value(value);
            else if (key == "--top")
                top = real_value(value);
            else if (key == "--solver")
                config.solver = value;
            else if (key == "--atol")
                config.atol = real_value(value);
            else if (key == "--rtol")
                config.rtol = real_value(value);
            else if (key == "--max-iter")
                config.max_iterations = positive_count(value);
            else if (key == "--check-every")
                config.check_every = positive_count(value);
            else if (key == "--output")
                output = value;
            else
                throw std::invalid_argument("Unknown option: " + key);
        }

        thermoai::HeatProblem problem(thermoai::Grid2D(nx, ny, lx, ly), k);
        std::fill(problem.source.begin(), problem.source.end(), source);
        for (std::size_t j = 0; j < ny; ++j) {
            problem.boundary[problem.grid.index(0, j)] = left;
            problem.boundary[problem.grid.index(nx - 1, j)] = right;
        }
        for (std::size_t i = 0; i < nx; ++i) {
            problem.boundary[problem.grid.index(i, 0)] = bottom;
            problem.boundary[problem.grid.index(i, ny - 1)] = top;
        }
        const auto result = thermoai::solve(problem, config);
        if (!output.empty()) {
            std::ofstream stream(output);
            if (!stream)
                throw std::runtime_error("Cannot create CSV: " + output);
            stream << "x,y,T\n" << std::setprecision(17);
            for (std::size_t j = 0; j < ny; ++j)
                for (std::size_t i = 0; i < nx; ++i)
                    stream << i * problem.grid.dx() << ',' << j * problem.grid.dy() << ','
                           << result.temperature[problem.grid.index(i, j)] << '\n';
            stream.close();
            if (!stream)
                throw std::runtime_error("Failed to write CSV: " + output);
        }
        std::cout << std::setprecision(17) << std::boolalpha << "{\"nx\":" << nx << ",\"ny\":" << ny
                  << ",\"solver\":\"" << config.solver << "\",\"iterations\":" << result.iterations
                  << ",\"converged\":" << result.converged << ",\"termination_reason\":\""
                  << result.termination_reason << "\""
                  << ",\"residual_linf\":" << result.residual_linf
                  << ",\"residual_rms\":" << result.residual_rms
                  << ",\"initial_residual_linf\":" << result.initial_residual_linf
                  << ",\"stopping_threshold\":" << result.stopping_threshold
                  << ",\"elapsed_seconds\":" << result.elapsed_seconds << "}\n";
        return result.converged ? 0 : 2;
    } catch (const std::exception &error) {
        std::cerr << "ThermoAI error: " << error.what() << '\n';
        return 1;
    }
}
