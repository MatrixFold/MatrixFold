cmake_minimum_required(VERSION 3.18)
project(r3_op LANGUAGES CXX)

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
)

set(SOURCES r3_op)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8-a+sve+sme+sve2 -O3 -fopenmp -g")

# Add library
pybind11_add_module(r3_op MODULE ${SOURCES})
target_link_libraries(r3_op PRIVATE pybind11::module)
set_target_properties(r3_op PROPERTIES PREFIX "" SUFFIX ".so")

target_include_directories(r3_op PRIVATE ${TORCH_INCLUDE_DIRS} ${COMMON_DIR})

if(DEFINED TORCH_PYTHON_LIB)
    message(STATUS "Linking to libtorch_python: ${TORCH_PYTHON_LIB}")
    target_link_libraries(r3_op PRIVATE ${TORCH_PYTHON_LIB})
else()
    message(FATAL_ERROR "TORCH_PYTHON_LIB not set. Please pass -DTORCH_PYTHON_LIB via setup.py.")
endif()

# Link with Torch and custom libs
target_link_libraries(r3_op
    PRIVATE
        ${TORCH_LIBRARIES}
        kblas
)

# Link directories
target_link_directories(r3_op PRIVATE
    ${KBLAS_LIBRARY_DIRS}
)

# Position-independent code
set_target_properties(r3_op PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS r3_op DESTINATION .)
