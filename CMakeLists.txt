cmake_minimum_required(VERSION 3.20)

# pyproject.toml is the single version source for both Python and C++ users.
if(DEFINED SKBUILD_PROJECT_VERSION)
  set(THERMOAI_VERSION "${SKBUILD_PROJECT_VERSION}")
else()
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/pyproject.toml" version_line
       REGEX "^version[ \t]*=[ \t]*\"[0-9]+\\.[0-9]+\\.[0-9]+\"")
  string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" THERMOAI_VERSION "${version_line}")
  if(NOT THERMOAI_VERSION)
    message(FATAL_ERROR "Cannot read the project version from pyproject.toml")
  endif()
endif()
project(ThermoAI VERSION "${THERMOAI_VERSION}" LANGUAGES CXX)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
find_package(Threads REQUIRED)

if(SKBUILD)
  set(_python_default ON)
  set(_cli_default OFF)
else()
  set(_python_default OFF)
  set(_cli_default ON)
endif()
option(THERMOAI_BUILD_PYTHON "Build the pybind11 Python extension" ${_python_default})
option(THERMOAI_BUILD_CLI "Build the standalone CPU command line application" ${_cli_default})
option(THERMOAI_ENABLE_CUDA "Build the native CUDA library" OFF)

add_library(thermoai_core STATIC
  src/grid.cpp
  src/problem.cpp
  src/operator.cpp
  src/solver.cpp
  src/cpu_jacobi.cpp
  src/cpu_cg.cpp)
add_library(ThermoAI::core ALIAS thermoai_core)
target_compile_features(thermoai_core PUBLIC cxx_std_17)
target_link_libraries(thermoai_core PUBLIC Threads::Threads)
target_include_directories(thermoai_core
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
set_target_properties(thermoai_core PROPERTIES
  EXPORT_NAME core
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
if(MSVC)
  target_compile_options(thermoai_core PRIVATE /W4)
else()
  target_compile_options(thermoai_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(THERMOAI_BUILD_CLI)
  add_executable(thermoai_cli app/solve.cpp)
  target_link_libraries(thermoai_cli PRIVATE ThermoAI::core)
  set_target_properties(thermoai_cli PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  install(TARGETS thermoai_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}"
          COMPONENT runtime)
endif()

install(TARGETS thermoai_core EXPORT ThermoAICoreTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT runtime)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" COMPONENT development
        PATTERN "cuda" EXCLUDE)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/thermoai/kernels/"
        DESTINATION "${CMAKE_INSTALL_DATADIR}/thermoai/kernels"
        COMPONENT development FILES_MATCHING PATTERN "*.cuh")

if(THERMOAI_ENABLE_CUDA)
  enable_language(CUDA)
  add_subdirectory(cuda)
endif()

if(THERMOAI_BUILD_PYTHON)
  add_subdirectory(bindings)
endif()

set(THERMOAI_CONFIG_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/ThermoAI")
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ThermoAIConfig.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/ThermoAIConfig.cmake"
  INSTALL_DESTINATION "${THERMOAI_CONFIG_INSTALL_DIR}")
if(PROJECT_VERSION_MAJOR EQUAL 0)
  set(_thermoai_version_compatibility SameMinorVersion)
else()
  set(_thermoai_version_compatibility SameMajorVersion)
endif()
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/ThermoAIConfigVersion.cmake"
  VERSION "${PROJECT_VERSION}" COMPATIBILITY ${_thermoai_version_compatibility})
install(EXPORT ThermoAICoreTargets FILE ThermoAICoreTargets.cmake NAMESPACE ThermoAI::
        DESTINATION "${THERMOAI_CONFIG_INSTALL_DIR}" COMPONENT development)
if(THERMOAI_ENABLE_CUDA)
  install(EXPORT ThermoAICudaTargets FILE ThermoAICudaTargets.cmake NAMESPACE ThermoAI::
          DESTINATION "${THERMOAI_CONFIG_INSTALL_DIR}" COMPONENT development)
endif()
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/ThermoAIConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/ThermoAIConfigVersion.cmake"
        DESTINATION "${THERMOAI_CONFIG_INSTALL_DIR}" COMPONENT development)
