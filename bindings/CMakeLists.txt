find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
# Keep Python output and CMake decoding consistent for Unicode checkout paths.
execute_process(COMMAND "${CMAKE_COMMAND}" -E env "PYTHONIOENCODING=utf-8"
                        "${Python_EXECUTABLE}" -m pybind11 --cmakedir
                OUTPUT_VARIABLE pybind11_cmake_dir OUTPUT_STRIP_TRAILING_WHITESPACE
                RESULT_VARIABLE pybind11_query_status ENCODING UTF-8)
if(pybind11_query_status EQUAL 0)
    file(TO_CMAKE_PATH "${pybind11_cmake_dir}" pybind11_cmake_dir)
    list(PREPEND CMAKE_PREFIX_PATH "${pybind11_cmake_dir}")
endif()
find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(_thermoai NO_EXTRAS python.cpp)
target_link_libraries(_thermoai PRIVATE thermoai_core)
if(TARGET thermoai_cuda)
    target_link_libraries(_thermoai PRIVATE thermoai_cuda)
    target_compile_definitions(_thermoai PRIVATE THERMOAI_HAS_NATIVE_CUDA=1)
endif()
set_target_properties(_thermoai PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/python")
if(MINGW)
    # CPython distributions can already load an older libwinpthread-1.dll.
    # Keep all MinGW runtime code local to this extension to avoid resolving
    # new symbols (e.g. clock_gettime64) against that older process-wide DLL.
    target_link_options(_thermoai PRIVATE -static -static-libgcc -static-libstdc++)
endif()

# scikit-build-core installs this into site-packages/thermoai. A standalone
# CMake build keeps build/python/_thermoai available for source development.
install(TARGETS _thermoai
    LIBRARY DESTINATION thermoai COMPONENT python
    RUNTIME DESTINATION thermoai COMPONENT python)
