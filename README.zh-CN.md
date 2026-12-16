# ThermoAI-Solver

[English](README.md) · **简体中文**

二维稳态热传导数值求解器，以及可选的 Fourier Neural Operator（FNO）温度场代理模型。数值部分使用 C++17，Python 提供经过校验的数组接口；GPU 求解和机器学习依赖按需加载。

求解方程为 `-k · Laplacian(T) = Q`。每个问题的热导率 `k` 为正常数，网格为包含边界节点的二维规则矩形网格，允许 `dx != dy`。CPU 支持固定温度和 Dirichlet/Neumann 混合边界，GPU 与 FNO 当前只支持 Dirichlet。纯 Neumann、变系数材料、非结构网格、分布式求解及在线服务不在当前实现范围内。

仓库仅保留正式源码、构建配置和使用说明，不包含运行环境、编译产物、训练数据或模型权重。使用数值求解器不需要训练模型。

## 安装与快速使用

需要 Python >=3.11 和可用的 C++17 编译器。建议在独立 Python 环境中安装：

```powershell
python -m pip install .
```

安装通过 `scikit-build-core` 调用 CMake，自动编译并安装 `thermoai._thermoai` 原生扩展，同时分发共享 CUDA 内核。构建隔离环境安装 pybind11 等构建依赖，并按需提供满足版本要求的 CMake/Ninja。编译器需要预先配置；Windows 可使用 MSVC 或 MSYS2 UCRT64 G++。正常安装后直接 `import thermoai`，无需手动设置 `PYTHONPATH` 或另行编译扩展。

```python
import numpy as np
from thermoai import HeatProblem, solve

x, y = np.meshgrid(np.linspace(0, 2, 65), np.linspace(0, 1, 33))
problem = HeatProblem(nx=65, ny=33, lx=2.0, ly=1.0,
                      k=1.3, source=0.0, boundary=x + 2 * y)
result = solve(problem, method="cg", backend="cpu", atol=1e-8)
print(result.termination_reason, result.residual_linf)
print(result.temperature.shape)  # (33, 65)
```

`source`、`boundary` 接受实数标量或有限的 `(ny, nx)` 实数数组；初始温度同样必须为实数数组。Python 与原生绑定均在转换前拒绝复数、对象和字符串数组，不会丢弃虚部继续求解。`nx`、`ny` 包括边界节点，均至少为 3。边界数组的内部值不参与固定边界约束。

可选依赖分别安装：

```powershell
python -m pip install ".[gpu]"   # CuPy / CUDA 运行依赖，用于 NVRTC 数值求解
python -m pip install ".[ml]"    # PyTorch，用于已有模型的推理或正式训练接口
python -m pip install ".[dev]"   # Ruff 检查与格式工具
```

`requirements*.txt` 为依赖安装清单；推荐以上包安装入口，以确保 Python 代码和原生扩展一起安装。`scripts/*.py` 是已安装 CLI 的薄入口，同样要求先安装项目。

## 模块职责与依赖方向

```text
include/thermoai/          C++ 公共类型、算子、预条件器、求解器及会话接口
src/                      通用迭代算法、热传导离散适配器和内部工作缓冲区
app/solve.cpp             C++ 数值求解命令行
bindings/                 C++ 与 NumPy 之间的数据转换和 GIL 管理
cuda/                     可选的原生 CUDA Jacobi 实现
python/thermoai/
  _validation.py          实数、布尔开关、容差和迭代次数的公共校验
  solver.py               物理输入、统一求解结果和 SolverSession
  backends.py             后端能力查询、选择规则及后端异常
  gpu.py                  CuPy/NVRTC 工作区、设备校验及执行
  contracts.py            不依赖 PyTorch 的 InputSpec / ModelSpec
  dataset.py              保留原有数据集导入路径和模块入口
  data/encoding.py        按物理区域编码六通道输入
  data/generation.py      生成样本并调用 CPU 求解器计算标签
  data/validation.py      检查数据协议和固定温度边界
  data/storage.py         读写 NPZ、管理 NPY 映射、计算指纹
  cli.py                  安装后的数据、训练和预测命令
  kernels/                原生 CUDA 和 NVRTC 共同使用的内核源码
  ml/models.py            FNO 网络与频域层
  ml/runtime.py           归一化、设备选择和物理单位预测包装
  ml/checkpoint.py        版本化权重文件的保存、校验和加载
  ml/inference.py         批量预测、PredictorSession 和流式输出
  ml/ensemble.py          集成预测与在线均值/标准差计算
  ml/training.py          可选的训练编排、优化和最佳模型保存
scripts/                  PowerShell 构建入口及三个 Python CLI 薄入口
cmake/                    C++ 安装包的 find_package 配置
.github/workflows/        编排持续集成任务
.github/checks/           安装包、数值、数据和推理回归检查，仅供 CI 使用
```

C++ 的 `LinearOperator` 提供 `apply()` 和 `residual()`。后者默认计算 `b - Ax`，热传导算子覆写它，直接按各面温差计算物理残差。CG 要求对称正定算子，支持固定的对称正定预条件器，包括 `DiagonalPreconditioner`。Jacobi 还要求算子提供对角线。`LinearWorkspace` 由调用方独占。

从 0.4.x 升级到 0.5.0 时，已有算子可沿用默认残差实现。由于 C++ 虚函数表和绑定输入处理已变化，须重新编译原生扩展以及依赖本库的 C++ 程序，避免混用旧二进制文件。

Python 的依赖方向为 CLI → 数值或 ML 用例 → 契约及运行时。数值模块不依赖 PyTorch；推理模块不导入训练编排和优化器。底层求解与预测模块不会反向依赖 CLI。新增物理离散、后端或模型时，应分别扩展对应边界，保持输入协议和公共结果类型一致。

## 方法、后端与边界约束

| `backend` | `method` | `kernel` | 边界 | 复用会话 | 前置条件 |
| --- | --- | --- | --- | --- | --- |
| `cpu` | `cg`、`jacobi` | 不指定 | Dirichlet、混合 Neumann | 支持 | 已安装原生扩展 |
| `cuda_nvrtc` | `jacobi` | `global`、`shared` | Dirichlet | 支持 | CuPy、兼容 NVIDIA 驱动和 GPU |
| `cuda_native` | `jacobi` | `global`、`shared` | Dirichlet | 暂不支持 | 编译时启用原生 CUDA，并有可用 GPU |

默认使用 `method="cg", backend="cpu"`。GPU 默认 `kernel="shared"`；`block=(16, 16)` 可调整线程块。算法、后端和内核分别配置，例如：

```python
result = solve(problem, method="jacobi", backend="cuda_nvrtc",
               kernel="shared", block=(32, 8), atol=1e-8)
```

GPU 不支持 CG；CPU 不接受 CUDA 内核配置。旧入口 `solver="cg"`、`"jacobi"`、`"cuda_naive"`、`"cuda_shared"` 保留兼容，不应与新的 `method` 参数混用。后端不可用会抛出 `BackendUnavailableError`；不支持的组合会抛出 `UnsupportedConfigurationError`，不会自动切换算法或设备。

```python
from thermoai import capabilities

print(capabilities())                     # 不导入 CuPy，不初始化 CUDA
print(capabilities(check_runtime=True))   # 探测 GPU；NVRTC 路径还会编译并缓存内核
```

能力结果中的 `available=None` 表示尚未探测运行时。原生 CUDA 的“编译时启用”与“运行时设备可用”是两个条件。

CPU 混合边界通过 `boundary_types` 和 `normal_gradients` 指定，顺序均为左、右、下、上。Neumann 值表示外法向 `dT/dn`，不是热流，使用一阶边界近似。至少需要一个 Dirichlet 边。显式初值只作为迭代起点，最终边界仍由当前问题约束确定。

## 求解会话、结果与异常

同一几何、材料和边界类型下的连续求解可复用会话：

```python
from thermoai import SolverSession

with SolverSession(problem, method="cg", backend="cpu", warm_start=True) as session:
    first = session.solve(atol=1e-8)
    problem.source = 0.5
    second = session.solve(atol=1e-8)
```

`SolverSession` 固定节点数、区域尺寸、`k`、边界类型以及后端配置，缓存算子和缓冲区；热源、边界温度和 Neumann 梯度可以更新。修改固定项需要新建会话。默认 `warm_start=True`，使用上一次返回的有限迭代解，即使上次达到迭代上限也可继续；`initial_temperature` 显式初值优先于缓存，`warm_start=False` 则跳过缓存。

会话保存几何和材料参数的独立数值快照。在展开字段前先检查固定参数、边界支持及 CUDA 索引和启动布局。即使原参数是可变的 NumPy 零维数组，原地修改后也会要求重新创建会话。可表示的网格仍需满足实际内存和显存容量。

`solve()` 和 `SolverSession` 可将标量热源、边界值直接传入后端。CPU 绑定在释放 GIL 前写入自有缓冲区，C++ 核心仅在本次求解期间借用字段。直接使用 C++ 会话时，调用返回前应保持输入不变。显式调用 `HeatProblem.arrays()` 仍会生成两个完整的连续 float64 数组。传入 `expand_scalars=False` 时，标量保留为零维数组，便于直接广播到目标字段。

同一数值会话拒绝并发 `solve()`；每个并发任务应使用独立会话。返回的温度数组独立于内部工作区，不会被下一次求解覆盖。`close()` 等待当前调用完成并释放会话引用，之后不能继续求解；推荐使用 `with` 管理生命周期。

停止准则使用边界消元后的真实离散残差 `r = Q + k·Delta_h(T)`：

```text
residual_linf <= atol + rtol * initial_residual_linf
```

`residual_rms` 为内部未知节点的残差均方根。CG 会重新计算真实残差确认收敛，`check_every` 控制周期性检查；两种容差必须为有限实数、非负，且不能同时为零。迭代次数必须为正整数；布尔开关只接受 `True` 或 `False`，不会将字符串 `"false"` 当成启用。

CG 用二进制幂缩放方向向量，并用尾数和指数计算点积与步长。CPU 热算子逐面累加温差和补偿项，单独处理已消元的 Neumann 面。两条 CUDA 路径共用差值补偿和分块归约，每次残差检查最多传回 1024 组缩放平方和与最大值，共 16 KiB。最终温度场仍需完整传回。各求解器复用与当前迭代解对应的残差，CG 提前中断时会按需补算。

极端长宽比仍可能使 Jacobi 的更新小于浮点分辨率。此时应检查 `converged` 和残差，必要时调整网格或预条件器。对不具备有限浮点表示的离散系数，求解器会拒绝计算。

`SolverResult` 提供温度、迭代次数、残差、计时、`converged` 和 `termination_reason`。停止原因为 `converged`、`max_iterations` 或 `breakdown`。默认未收敛抛出 `SolverConvergenceError`，其 `.result` 保留诊断结果；需要自行处理状态时使用 `allow_nonconvergence=True`。非法输入、不可用设备和计算中的非有限值仍会作为异常报告。

`metadata` 包含方法、后端、内核、初始残差、停止阈值等诊断信息。`elapsed_seconds` 的范围由 `metadata["timing_scope"]` 声明：原生路径不含绑定层数组复制，NVRTC 单次求解包含工作区分配/JIT，而会话调用不含构造成本。跨后端比较端到端耗时时应使用 `metadata["total_elapsed_seconds"]`，并另行考虑会话构造和首次运行开销。

## C++ 构建、安装与包消费

仅使用 C++ 时不需要 Python 依赖：

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTHERMOAI_BUILD_PYTHON=OFF
cmake --build build --parallel 4
cmake --install build --prefix install
```

安装提供公共头文件、库、CLI 和可迁移的 CMake 配置。消费项目使用：

```cmake
find_package(ThermoAI 0.5 CONFIG REQUIRED COMPONENTS core)
target_link_libraries(your_target PRIVATE ThermoAI::core)
```

配置消费项目时将安装前缀传入 `CMAKE_PREFIX_PATH`。Windows 也可使用 `scripts/build.ps1 -CppOnly`；该入口默认将开发产物写入项目的 `build/`。

CMake 默认只加载 `core`，即使安装包构建时启用了 CUDA，纯 CPU 消费方也不需要 CUDA Toolkit。显式请求 `COMPONENTS cuda` 时才加载 CUDA 目标和依赖；`OPTIONAL_COMPONENTS cuda` 在依赖不可用时仍允许使用核心库。

Windows MinGW/Ninja 的下游消费项目若位于中文路径，绝对静态库路径可能受到命令行编码影响。配置消费项目时可加 `-DCMAKE_NINJA_FORCE_RESPONSE_FILE=ON`，让 Ninja 通过响应文件传递链接参数。

`thermoai_cli --help` 列出参数。CLI 接受常量热源和四边固定温度，输出 JSON 求解状态，可用 `--output temperature.csv` 写出 `x,y,T`。底边和顶边拥有四个角点。未收敛退出码为 2，输入或运行错误为 1。

原生 CUDA 需要兼容的宿主编译器和 CUDA 工具链。配置 `-DTHERMOAI_ENABLE_CUDA=ON` 并按目标设备设置 `CMAKE_CUDA_ARCHITECTURES`，或在 Python 安装时传入 `-Ccmake.define.THERMOAI_ENABLE_CUDA=ON`。消费项目请求 `COMPONENTS core cuda` 并链接 `ThermoAI::cuda`。开发树和安装树统一使用 `#include <thermoai/cuda/cuda_solver.hpp>`。NVRTC 直接编译包内的内核，无需安装原生 `nvcc` 工具链。

`Dockerfile` 构建已安装的 CPU Python 包和 C++ CLI，以 `thermoai_cli` 为默认入口。

## 物理输入、模型与文件协议

FNO 输入为 `N6HW`，输出温度为 `N1HW`。输入六通道顺序固定为 `[k, Q, boundary_T, boundary_mask, x, y]`，坐标表示物理区域中的规则网格。`encode_problem(problem)` 可以将 Dirichlet `HeatProblem` 编码为单个 `6HW` 数组。

`contracts.py` 中的两个不可变配置类统一约束数据生成、文件加载与推理：

- `InputSpec` 记录 schema 版本、通道顺序、区域、材料和边界类型、单位声明及数值适用范围。校验正的样本内常数 `k`、四边掩码、内部为零的边界温度通道、坐标、形状和有限值。单位字段是协议声明，不执行自动单位换算。
- `ModelSpec` 完整记录 `kind`、`architecture_version`、`in_channels`、`width`、`modes`、`depth` 和 `padding`，加载时不能依赖隐式网络默认值。

使用 `encode_problem(problem, input_spec=spec)` 时，`lx`、`ly` 需要与 `spec.domain` 的两个跨度匹配。编码器从协议给出的原点生成坐标，校验容差按物理跨度计算。每个轴的坐标都要能以有限 float32 严格递增地表示。

热导率、热源和边界温度按模型的 float32 精度检查闭区间。非零范围端点转换后如溢出或下溢为零，协议会被拒绝。固定温度边界的输入与标签转换为 float32 后须逐点一致。旧数据中曾因固定绝对容差而通过的越界值需要重新核对。

新模型默认 `architecture_version=2`，小网格裁剪负频率时始终从靠近零频率的一端匹配权重。版本 1 的已有权重可在补边后高度至少为 `2*modes` 的网格上继续使用；更小网格会明确报错，需要显式迁移模型，避免悄悄改变旧权重的含义。

默认数据协议为单位方形区域，`k` 范围 `[0.5, 2]`、热源 `[-20, 20]`、边界温度 `[-1, 1]`。实际推理以权重文件保存的 `InputSpec` 为准。`allow_extrapolation=True` 只放宽数值范围检查，不跳过网格、通道、掩码和物理结构校验，也不保证外推精度。

数据协议 `dataset_schema_version=1` 支持两个存储形式：

| 形式 | 内容 | 内存特征 |
| --- | --- | --- |
| NPZ | `x_train`、`y_train`、`x_val`、`y_val`、`metadata_json` | 加载时解压数组进入内存，适合较小数据 |
| NPY 目录 | 四个同名 `.npy` 和 `metadata.json` | 通过只读内存映射分批读取，适合较大数据 |

数据加载器核对协议、样本数、网格、温度范围和标签边界。`load_dataset()` 保持数组与元数据的两项返回值，`load_dataset_snapshot()` 另返回同次加载的 SHA-256。需要自动释放 NPY 映射时建议使用上下文管理器。

```python
from thermoai.dataset import open_dataset

with open_dataset("data/thermal.npz") as (arrays, metadata, fingerprint):
    print(arrays["x_train"].shape, fingerprint)
```

映射及其视图只在上下文内有效，退出后仍需保留的值请提前复制。NPZ 在同一文件句柄上计算指纹和加载，NPY 目录在哈希、映射和校验时核对文件状态。使用映射期间须保持源文件不变。`thermoai-data` 使用 CPU CG 生成标签，`--format directory` 选择 NPY 目录。生成器在刷新并关闭暂存映射后发布结果。

权重协议 `schema_version=1` 保存完整 `ModelSpec`、`InputSpec`、归一化统计、模型参数、数据 SHA-256、软件版本及训练信息。保存和读取共用参数契约检查，核对键、形状、类型、布局与有限值，避免发布无法加载的文件。实数参数固定为 float32，频域参数为 complex64，不受进程全局默认浮点类型影响。加载时拒绝未知 schema/架构版本、缺失配置、非法归一化以及不匹配权重。未版本化的历史权重不会自动推断配置，必须显式离线迁移后使用。

`contract_sha256` 校验模型配置、物理协议、归一化和来源等元数据的一致性，**不是覆盖权重内容的签名**，也不提供来源认证。数据指纹用于追溯数据文件，不代表模型质量或可信度。

模型加载另外计算完整 checkpoint 文件的 SHA-256，并从计算摘要的同一份临时快照反序列化。快照超过 8 MiB 时转入临时文件，避免整份模型字节常驻内存。文件摘要用于固定会话内的模型版本，同样不提供来源认证。

## 已有模型的推理与内存管理

安装 ML 可选依赖并准备符合协议的已有权重后，可以执行：

```powershell
thermoai-predict --input fields.npy --checkpoint member1.pt --checkpoint member2.pt --output prediction.npz --device cpu --batch-size 16 --memory-policy resident
```

预测输入接受 NPY 或 NPZ；NPZ 默认查找 `input`，其次 `x`，也可用 `--key` 指定数组。NPY 使用内存映射，CLI 在成功和失败时均关闭映射；NPZ 输入会完整解压选定数组到内存，因此调整 `batch-size` 不能消除 NPZ 输入自身的内存占用。输出 NPZ 包含 `temperature`、`std` 和 `metadata_json`；`std` 是集成成员的总体标准差，未经置信区间校准。

```python
import numpy as np
from thermoai.ml import PredictorSession

fields = np.load("fields.npy", mmap_mode="r", allow_pickle=False)
with PredictorSession(["member1.pt", "member2.pt"], device="cpu",
                      batch_size=16, memory_policy="resident") as predictor:
    predictor.predict_to_file(fields, "prediction.npz")
```

`memory_policy="resident"` 一次加载全部成员并复用，适合重复预测；`"sequential"` 在每批中依次加载成员，限制设备上的活跃模型数量，代价是重复磁盘读取和模型加载。所有成员必须声明相同的 `InputSpec`。集成使用 float64 在线均值与方差，再转回预测输出类型，避免有限 float32 温度因方差平方而溢出，不堆叠全部成员输出。

会话在创建时固定各模型的完整文件摘要；顺序模式每次重新加载都核对摘要，即使架构和归一化未变，也会拒绝被替换的权重。更新模型后应新建会话。预测元数据 `prediction_schema_version=2` 同时记录 `checkpoint_contracts` 和 `checkpoint_files_sha256`，分别标识协议和实际使用的模型文件。

`predict()` 返回完整结果，内存随样本数增长。`iter_predict()` 逐批返回均值和标准差，首次迭代后独占会话，须消费完毕或显式关闭迭代器。`predict_to_file()` 从创建临时映射到压缩、关闭、替换目标文件全程独占会话。输出不得覆盖当前会话使用的 checkpoint。写出时需预留暂存磁盘空间。

同一会话忙碌时，再次预测或调用 `close()` 会立即报错。关闭后无法继续预测。不同会话之间没有路径锁，并行任务应使用不同的输出文件。

正式训练能力保留在独立的 `ml/training.py`，通过 `thermoai-train` 或 `train_ensemble()` 显式调用。其职责是训练集归一化、成员种子管理、验证集选优、早停和版本化保存；使用同次数据加载返回的指纹，并在每个成员开始和发布 checkpoint 前核对源数据未变。流程在成功或异常退出时均关闭自己加载的数据映射。推理不调用此流程。各 CLI 的完整参数见 `--help`。仓库不附带已训练模型，也不将训练作为安装或验证步骤。

## 代码规范与持续集成

`pyproject.toml` 是项目版本与 Python 构建元数据的来源，同时配置 Ruff；CMake 从同一版本源生成 C++ 包配置。`.editorconfig` 统一 UTF-8、换行和缩进，`.clang-format` 定义 C++ 格式。C++ 核心开启编译器警告。

```powershell
ruff check python scripts
ruff format --check python scripts
```

CI 在 Ubuntu 和 Windows 上使用 Python 3.11、3.13，从源码分发包构建 wheel，检查安装后的 API、解析解、极薄网格、浮点抵消、内存分配顺序、偏移坐标、数据边界和映射释放。C++ 消费项目验证安装迁移、算子调用次数以及 CMake 精确版本。推理检查使用未训练的临时模型，覆盖文件替换、并发互斥与异常恢复。默认任务不训练模型，不要求 GPU。

项目版本统一写在 `pyproject.toml`。发布标签应使用 `vX.Y.Z`，标签构建会核对安装版本。CI 不会自动创建标签或发布软件包。

在 GitHub Actions 手动触发 `Build and validate` 并勾选 `check_cuda`，可在带 `linux`、`x64`、`cuda` 标签的自托管运行器上验证原生 CUDA 和 NVRTC。仅对可信代码启用此选项。运行器需要可用的 NVIDIA GPU、驱动、CUDA 12 工具链及兼容的 C++ 编译器。
