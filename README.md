# ThermoAI-Solver

**English** · [简体中文](README.zh-CN.md) · [Quick start](#quick-start) · [CPU and CUDA](#cpu-and-cuda) · [Neural surrogate](#neural-surrogate) · [C++ and CLI](#native-library-and-cli)

ThermoAI-Solver computes the **steady-state temperature field of a 2D plate** from its thermal conductivity, internal heat source and edge conditions. Use the C++17 solver directly or describe a problem with NumPy arrays and solve it on a CPU or NVIDIA GPU.

For repeated studies, you can reuse solver memory, generate reference fields and train a Fourier neural operator (FNO) to predict temperatures for new inputs. **The numerical solver works without a GPU, PyTorch or model weights.**

![Analytical reference for a heated square plate. Temperature is zero at the corners, one at the edge midpoints and two at the center. The right plot shows the parabolic centerline profile.](docs/plate-reference.svg)

*Analytical reference for the [quick start](#quick-start). The dashed line marks the horizontal slice through the hottest point.*

## What makes it useful

- **Check convergence against the heat equation.** The solver applies a five-point stencil directly to the grid, avoiding an assembled matrix. It evaluates the physical residual from face-by-face temperature differences with compensated summation.
- **Sweep heat loads on a fixed grid.** `SolverSession` reuses work buffers and can start each solve from the previous temperature field. Each returned array stays independent of later solves.
- **Keep residual calculations on the GPU.** Native CUDA and CuPy/NVRTC compile the same [kernel sources](python/thermoai/kernels/). Both reduce residuals on the device and transfer at most **16 KiB** of statistics per check. The final temperature field is copied back in full.
- **Trace predictions to their inputs.** The optional ML workflow records the dataset fingerprint, physical input specification and model configuration. Prediction files identify the checkpoints used by their SHA-256 hashes.

## Quick start

You need **Python 3.11+** and a **C++17 compiler**. Run the following in a virtual environment. The installation builds the native Python extension with CMake and pybind11.

```bash
git clone https://github.com/ruihua123793/ThermoAI-Solver.git
cd ThermoAI-Solver
python -m pip install .
```

### Solve a plate with a known answer

Consider a unit square with conductivity $k=1$, uniform heat generation $Q=16$ and prescribed temperatures along all four edges. The exact solution is

$$
T(x,y) = 4x(1-x) + 4y(1-y).
$$

Only the **edge values** of `boundary` enter the solve. The example keeps the exact interior values for an independent check.

```python
import numpy as np
from thermoai import HeatProblem, solve

nx, ny = 65, 33
x, y = np.meshgrid(np.linspace(0, 1, nx), np.linspace(0, 1, ny))
exact = 4 * x * (1 - x) + 4 * y * (1 - y)

plate = HeatProblem(nx=nx, ny=ny, k=1.0, source=16.0, boundary=exact)
result = solve(plate, method="cg", backend="cpu", atol=1e-8)

print(result.temperature.shape)                         # (33, 65)
print(round(result.temperature[ny // 2, nx // 2], 6))  # 2.0
print(result.iterations, result.residual_linf)
np.testing.assert_allclose(result.temperature, exact, rtol=0, atol=1e-8)
```

The center reaches **2.0** and each edge midpoint is **1.0**. This quadratic is a useful check because the centered second difference reproduces its second derivative exactly, even with different grid spacings along the two axes.

### Repeat a solve with a different heat source

Keep the grid, conductivity and boundary types fixed. Change the source, edge temperatures or prescribed gradients between calls.

```python
from dataclasses import replace
from thermoai import SolverSession

with SolverSession(plate, method="cg", warm_start=True) as session:
    for heat in (16.0, 17.0, 18.0):
        field = session.solve(replace(plate, source=heat))
        print(heat, field.temperature.max(), field.iterations)
```

Use one session per concurrent task. An explicit `initial_temperature` takes precedence over the previous solution.

## CPU and CUDA

The solver discretizes $-k \nabla^2 T = Q$ on a uniform rectangular grid with a positive, constant $k$ per problem. The domain lengths are `lx` and `ly`. Both node counts include the boundary and must be at least three. Supply `source` and `boundary` as scalars or finite arrays of shape **`(ny, nx)`**.

| Python backend | Methods | Boundary conditions | Reusable session |
| --- | --- | --- | --- |
| `cpu` (default) | Conjugate gradient (`cg`), `jacobi` | Dirichlet or mixed Dirichlet/Neumann | Yes |
| `cuda_nvrtc` | `jacobi` | Dirichlet | Yes |
| `cuda_native` | `jacobi` | Dirichlet | No |

On CPU, `boundary_types` and `normal_gradients` follow **left, right, bottom, top** order. A Neumann value specifies the outward normal temperature derivative $\partial T/\partial n$. Set it to zero for an insulated edge. At least one edge must have a fixed temperature.

### Select a GPU backend

Both CUDA backends require a compatible NVIDIA GPU and driver. Choose an installation path from the repository root.

| Backend | Installation | Kernel compilation |
| --- | --- | --- |
| `cuda_nvrtc` | `python -m pip install ".[gpu]"` | CuPy compiles the packaged kernels at runtime with NVRTC |
| `cuda_native` | `python -m pip install . -Ccmake.define.THERMOAI_ENABLE_CUDA=ON` | Requires the CUDA Toolkit and a compatible host compiler |

```python
from thermoai import capabilities

print(capabilities(check_runtime=True))
gpu_result = solve(plate, method="jacobi", backend="cuda_nvrtc", kernel="shared")
```

Use `kernel="global"` for the global-memory implementation or `"shared"` for shared-memory tiles. The API rejects unsupported combinations and reports unavailable backends explicitly.

### Read the diagnostics

The stopping criterion uses the maximum absolute residual over interior nodes.

```text
residual_linf <= atol + rtol * initial_residual_linf
```

`SolverResult` also reports the RMS residual, iteration count, termination reason and timing. By default, a failed solve raises `SolverConvergenceError` with the last result in `.result`. Set `allow_nonconvergence=True` to inspect the last iterate directly, and check `result.converged` before using it.

For timing comparisons, use `result.metadata["total_elapsed_seconds"]`. Account separately for session creation and first-use compilation.

## Neural surrogate

The optional [PyTorch FNO](python/thermoai/ml/models.py) learns a mapping from physical fields to a temperature grid. The numerical solver supplies the training labels. This path supports Dirichlet boundaries and constant conductivity within each sample.

```mermaid
flowchart LR
    A[Training inputs] --> B[CPU solver]
    A --> C[FNO training]
    B -->|Reference fields| C
    C -->|Checkpoints| D[Ensemble]
    E[New inputs] --> D
    D --> F[Mean and spread]
```

Each input batch has shape `(N, 6, H, W)`. The six channels are conductivity, heat source, boundary temperature, boundary mask, x and y, in that order. The [input specification](python/thermoai/contracts.py) checks the grid, mask, physical ranges and coordinate domain. The predicted temperature and ensemble spread each have shape `(N, 1, H, W)`.

<details>
<summary><strong>Generate a dataset, train two models and predict on the validation split</strong></summary>

The repository ships without datasets or pretrained weights. These commands generate samples on a 33 × 33 grid and explicitly start training. Skip training if you already have compatible checkpoints.

```bash
python -m pip install ".[ml]"
thermoai-data --n 33 --train 512 --val 128 --seed 1729 --output data/thermal.npz
thermoai-train --data data/thermal.npz --members 2 --seed 1729 --output models
thermoai-predict --input data/thermal.npz --key x_val \
    --checkpoint models/fno_seed1729.pt --checkpoint models/fno_seed1830.pt \
    --output prediction.npz
```

Compare the predicted mean with the numerical reference on the same validation samples.

```python
import numpy as np

with np.load("data/thermal.npz") as data, np.load("prediction.npz") as pred:
    error = pred["temperature"].astype(np.float64) - data["y_val"]
    print("Validation RMSE", np.sqrt(np.mean(error**2)))
```

For larger datasets, generate a directory of memory-mapped NPY files with `--format directory`. For inference with limited device memory, use `--memory-policy sequential` to load one ensemble member at a time.

</details>

> [!NOTE]
> The output `std` is the population standard deviation across ensemble members. It measures disagreement and has no confidence calibration. A single model gives zero spread. Check predictions against numerical solutions when changing the range of physical inputs.

## Native library and CLI

The standalone C++ build requires CMake 3.20+ and a C++17 compiler. It works independently of Python. This example uses Ninja.

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTHERMOAI_BUILD_PYTHON=OFF
cmake --build build --parallel
cmake --install build --prefix install
./install/bin/thermoai_cli --nx 65 --ny 33 --solver cg --left 100 --right 0 --output temperature.csv
```

The CLI prints JSON diagnostics and writes `x,y,T` columns to the requested CSV. It accepts a constant source and one fixed temperature per edge.

To use the library from another CMake project, pass the installation prefix through `CMAKE_PREFIX_PATH` and link the exported target.

```cmake
find_package(ThermoAI 0.5 CONFIG REQUIRED COMPONENTS core)
target_link_libraries(your_target PRIVATE ThermoAI::core)
```

The optional `ThermoAI::cuda` target is available from CUDA-enabled installations through `COMPONENTS core cuda`. Rebuild native consumers when upgrading from 0.4.x to 0.5 because the C++ operator interface changed.

## Explore the implementation

| Area | Entry points |
| --- | --- |
| Numerical methods | [C++ public API](include/thermoai/) · [Thermal stencil](src/system.hpp) · [CG](src/cpu_cg.cpp) · [Jacobi](src/cpu_jacobi.cpp) |
| Python interface | [Problem and session API](python/thermoai/solver.py) · [Native bindings](bindings/python.cpp) |
| GPU execution | [Native CUDA](cuda/cuda_solver.cu) · [CuPy workspace](python/thermoai/gpu.py) |
| Data and models | [Dataset tools](python/thermoai/data/) · [Training](python/thermoai/ml/training.py) · [Inference](python/thermoai/ml/inference.py) |
| Validation | [Regression checks](.github/checks/) · [GitHub Actions](https://github.com/ruihua123793/ThermoAI-Solver/actions/workflows/ci.yml) |

The default workflow covers packaging on Ubuntu and Windows, the C++ installation, numerical reference cases and model inference without training. GPU checks run separately on a CUDA runner through the manual `check_cuda` option.

## Support and contributions

Maintained by [@ruihua123793](https://github.com/ruihua123793). For a reproducible bug report, [open an issue](https://github.com/ruihua123793/ThermoAI-Solver/issues) with your grid dimensions, boundary conditions, backend, tolerance and a minimal example. For a numerical change, include a reference solution or a regression case with your pull request.
