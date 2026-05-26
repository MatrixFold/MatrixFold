cmake_minimum_required(VERSION 3.18)
project(kblas_op LANGUAGES CXX)


# Source files
set(SOURCES
    kblas_op.cpp
    mpi_comm.cpp
    comm_lib.cpp
)

# Compiler flags
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8-a+sve+sme+sve2 -O3 -fopenmp -g")

add_library(kblas_op_impl SHARED kblas_op_impl.cpp)
# Add library
pybind11_add_module(kblas_op MODULE ${SOURCES})
target_link_libraries(kblas_op PRIVATE pybind11::module)
target_link_libraries(kblas_op PUBLIC kblas_op_impl)

set_target_properties(kblas_op PROPERTIES PREFIX "" SUFFIX ".so")

target_include_directories(kblas_op PRIVATE ${TORCH_INCLUDE_DIRS})
if(DEFINED TORCH_PYTHON_LIB)
    message(STATUS "Linking to libtorch_python: ${TORCH_PYTHON_LIB}")
    target_link_libraries(kblas_op PRIVATE ${TORCH_PYTHON_LIB})
else()
    message(FATAL_ERROR "TORCH_PYTHON_LIB not set. Please pass -DTORCH_PYTHON_LIB via setup.py.")
endif()
# Link with Torch and custom libs
target_link_libraries(kblas_op
    PRIVATE
        ${TORCH_LIBRARIES}
        OpenMP::OpenMP_CXX
        mpi
        kblas
        ksvml
        torch_wrapper
)



# Link directories
target_link_directories(kblas_op PRIVATE
    ${KMPI_LIBRARY_DIRS}
    ${KBLAS_LIBRARY_DIRS}
    ${KML_LIBRARY_DIRS}
)

# Position-independent code
set_target_properties(kblas_op PROPERTIES POSITION_INDEPENDENT_CODE ON)
set_target_properties(kblas_op_impl PROPERTIES POSITION_INDEPENDENT_CODE ON)
# target_compile_options(kblas_op_impl PRIVATE -fsanitize=address -fno-sanitize-address-use-after-scope)
# target_compile_options(kblas_op PRIVATE -fsanitize=address -fno-sanitize-address-use-after-scope)
install(TARGETS kblas_op DESTINATION .)
install(TARGETS kblas_op_impl DESTINATION .)
