#pragma once
#include "thermoai/config.hpp"
#include "thermoai/result.hpp"
#include <cstddef>
#include <utility>
#include <vector>

namespace thermoai {
// CG needs a symmetric positive definite operator. Jacobi also needs diagonal().
// apply() must resize its output to size(); input and output never alias during
// a solve. Operator and preconditioner instances must stay fixed during a solve.
class LinearOperator {
  public:
    virtual ~LinearOperator() = default;
    virtual std::size_t size() const = 0;
    virtual void apply(const std::vector<double> &x, std::vector<double> &out) const = 0;
    // Default b-Ax. Structured operators can evaluate the same residual before
    // large, nearly equal contributions have been rounded into b and Ax.
    virtual void residual(const std::vector<double> &rhs, const std::vector<double> &x,
                          std::vector<double> &out) const;
    virtual void diagonal(std::vector<double> &out) const;
};

// CG requires a fixed symmetric positive definite preconditioner. apply()
// computes M^-1 r and resizes its output to the residual's size.
class Preconditioner {
  public:
    virtual ~Preconditioner() = default;
    virtual void apply(const std::vector<double> &residual, std::vector<double> &out) const = 0;
};

class DiagonalPreconditioner final : public Preconditioner {
    std::vector<double> inverse_;

  public:
    explicit DiagonalPreconditioner(const LinearOperator &);
    void apply(const std::vector<double> &residual, std::vector<double> &out) const override;
};

// A workspace belongs to one active solve. Reusing it preserves buffer capacity.
// The right-hand side and initial guess must not alias its scratch vectors.
struct LinearWorkspace {
    std::vector<double> x, residual, direction, product, auxiliary, next, diagonal;
    void resize(std::size_t size);
};

// Computes true b-Ax (RMS, Linf); optionally writes the true residual.
// Linear solvers stop when Linf <= atol + rtol * initial_Linf.
std::pair<double, double> linear_residual_norms(const LinearOperator &,
                                                const std::vector<double> &rhs,
                                                const std::vector<double> &x, LinearWorkspace &,
                                                std::vector<double> *residual = nullptr);

LinearSolveResult solve_linear_jacobi(const LinearOperator &, const std::vector<double> &rhs,
                                      const SolverConfig &, LinearWorkspace &,
                                      const std::vector<double> *initial_guess = nullptr);
LinearSolveResult solve_linear_cg(const LinearOperator &, const std::vector<double> &rhs,
                                  const SolverConfig &, LinearWorkspace &,
                                  const std::vector<double> *initial_guess = nullptr,
                                  const Preconditioner *preconditioner = nullptr);
LinearSolveResult solve_linear(const LinearOperator &, const std::vector<double> &rhs,
                               const SolverConfig &, LinearWorkspace &,
                               const std::vector<double> *initial_guess = nullptr,
                               const Preconditioner *preconditioner = nullptr);
} // namespace thermoai
