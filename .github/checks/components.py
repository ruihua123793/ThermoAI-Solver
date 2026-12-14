import os
import subprocess
from pathlib import Path

temporary = Path(os.environ["RUNNER_TEMP"])
prefix = temporary / "relocated"
config = next(prefix.rglob("ThermoAIConfig.cmake"))
text = config.read_text(encoding="utf-8")
assert "set(ThermoAI_WITH_CUDA OFF)" in text
config.write_text(text.replace("set(ThermoAI_WITH_CUDA OFF)",
                               "set(ThermoAI_WITH_CUDA ON)"), encoding="utf-8")
(config.parent / "ThermoAICudaTargets.cmake").write_text(
    'message(FATAL_ERROR "A core-only consumer loaded CUDA targets")\n',
    encoding="utf-8")
for name, components in (("default", ""), ("core", "COMPONENTS core"),
                         ("optional", "COMPONENTS core OPTIONAL_COMPONENTS cuda")):
    source = temporary / f"isolated-{name}"
    source.mkdir()
    (source / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(CoreConsumer LANGUAGES CXX)\n"
        f"find_package(ThermoAI CONFIG REQUIRED {components})\n"
        "if(NOT TARGET ThermoAI::core OR TARGET ThermoAI::cuda)\n"
        '  message(FATAL_ERROR "Incorrect component targets")\nendif()\n',
        encoding="utf-8")
    subprocess.run(["cmake", "-S", str(source), "-B", str(source / "build"),
                    f"-DCMAKE_PREFIX_PATH={prefix}",
                    "-DCMAKE_DISABLE_FIND_PACKAGE_CUDAToolkit=TRUE"], check=True)
