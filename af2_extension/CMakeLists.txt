cmake_minimum_required(VERSION 3.18)
project(af2_extension)

set(CMAKE_CXX_STANDARD 20)

find_package(pybind11 REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(Torch REQUIRED)
find_package(OpenMP REQUIRED) # OpenMP

set(COMMON_DIR ${CMAKE_CURRENT_SOURCE_DIR}/common)

include_directories(${Python3_INCLUDE_DIRS})
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${KMPI_INCLUDE_DIRS}
    ${KML_INCLUDE_DIRS}
    ${COMMON_DIR}
)
# set(CMAKE_INTERPROCEDURAL_OPTIMIZATION OFF)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv8-a+sve+sme+sve2 -O3 -g")
# ------------------------------
# 构建 torch_wrapper 动态库
# ------------------------------
add_library(torch_wrapper SHARED common/torch_wrapper.cpp)
set_target_properties(torch_wrapper PROPERTIES PREFIX "" SUFFIX ".so")
target_include_directories(torch_wrapper PRIVATE ${TORCH_INCLUDE_DIRS})
install(TARGETS torch_wrapper DESTINATION .)

set(CMAKE_INSTALL_RPATH "$ORIGIN")
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)


if(DEFINED TORCH_PYTHON_LIB)
    message(STATUS "Linking to libtorch_python: ${TORCH_PYTHON_LIB}")
    target_link_libraries(torch_wrapper PRIVATE ${TORCH_PYTHON_LIB})
else()
    message(FATAL_ERROR "TORCH_PYTHON_LIB not set. Please pass -DTORCH_PYTHON_LIB via setup.py.")
endif()


target_link_libraries(torch_wrapper PRIVATE ${TORCH_LIBRARIES})

install(TARGETS torch_wrapper DESTINATION .)


add_subdirectory(kblas_op)
add_subdirectory(r3_op)
# add_subdirectory(quan_attn)