add_library(thermoai_cuda STATIC cuda_solver.cu)
add_library(ThermoAI::cuda ALIAS thermoai_cuda)
find_package(CUDAToolkit REQUIRED)
target_include_directories(thermoai_cuda
  PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>"
  PRIVATE "${PROJECT_SOURCE_DIR}/python/thermoai/kernels")
target_link_libraries(thermoai_cuda PUBLIC thermoai_core CUDA::cudart)
set_target_properties(thermoai_cuda PROPERTIES
  EXPORT_NAME cuda
  POSITION_INDEPENDENT_CODE ON
  CUDA_STANDARD 17
  CUDA_STANDARD_REQUIRED ON)
# Set CMAKE_CUDA_ARCHITECTURES to the deployment GPU's compute capability.
install(TARGETS thermoai_cuda EXPORT ThermoAICudaTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}" COMPONENT development
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}" COMPONENT runtime)
install(FILES cuda_solver.hpp DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/thermoai/cuda"
        COMPONENT development)
