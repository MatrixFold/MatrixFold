
cmake_minimum_required(VERSION 3.18)
project(quan_attn LANGUAGES C CXX ASM)

option(ENABLE_FSAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(ENABLE_TIMER "Enable timing instrumentation" OFF)
option(ENABLE_HEAP_ALLOC "Enable HEAP ALLOC in kernel" ON)

if(ENABLE_FSAN)
  message(STATUS ">>> FSAN enabled: adding -fsanitize=address,undefined")
  set(SANITIZE_CXX_FLAGS
      -fsanitize=address,undefined
      -fno-omit-frame-pointer
  )
  set(SANITIZE_LINK_FLAGS
      -fsanitize=address,undefined
  )
else()
  set(SANITIZE_CXX_FLAGS "")
  set(SANITIZE_LINK_FLAGS "")
endif()

if(ENABLE_TIMER)
  set(s8s8s32_opt_time ENABLE_TIMER)
else()
  set(s8s8s32_opt_time "")
endif()

if(ENABLE_HEAP_ALLOC)
  set(quan_kernel_heap_alloc ENABLE_HEAP_ALLOC)
else()
  set(quan_kernel_heap_alloc "")
endif() 

set(SOURCES pybind11_interface.cpp quan_attn.cpp quan_attn_trans.cpp quan_utils.cpp kernel_s8s8s32/utils.cpp sme_kernel.cpp sme_quan_pack.cpp)
# set(SOURCES pybind11_interface.cpp quan_attn.cpp quan_attn_trans.cpp quan_utils.cpp kernel_s8s8s32/utils.cpp)

set(MARCH_FLAGS "-march=armv9-a+sve+sme+sve2+f32mm")
set(OPT_FLAGS "-O3" "-funroll-loops" "-fno-schedule-insns")
set(INFO_FLAGS "-Wno-psabi")

add_library(s8s8s32_opt SHARED
    kernel_s8s8s32/utils.cpp
    kernel_s8s8s32/gemm.cpp
    kernel_s8s8s32/quan_kernel.cpp
    kernel_s8s8s32/kernel.s
)
set_source_files_properties(
    kernel_s8s8s32/kernel.s
    PROPERTIES LANGUAGE ASM
)
target_compile_options(s8s8s32_opt PRIVATE
    ${MARCH_FLAGS}
    ${OPT_FLAGS}
    ${SANITIZE_CXX_FLAGS}
    ${INFO_FLAGS}
    # -g          # Compiler Debug
    # -O0         # Compiler Debug
)
target_compile_definitions(s8s8s32_opt PRIVATE 
    s8s8s32_opt_time
    quan_kernel_heap_alloc
)


target_link_options(s8s8s32_opt PRIVATE
    ${SANITIZE_LINK_FLAGS}
)
target_include_directories(s8s8s32_opt PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_s8s8s32
)
set_target_properties(s8s8s32_opt PROPERTIES            
    POSITION_INDEPENDENT_CODE ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=armv9-a+sve+sme+sve2 -O3 -fopenmp -g")

# Add library
pybind11_add_module(quan_attn MODULE ${SOURCES})
target_link_libraries(quan_attn PRIVATE 
    pybind11::module
    ${TORCH_PYTHON_LIB}
    ${TORCH_LIBRARIES}
    OpenMP::OpenMP_CXX
    kblas
    s8s8s32_opt   
    # -g 
    # -O0  
)

target_compile_definitions(quan_attn PRIVATE 
    ENABLE_TIMER
)

target_compile_options(quan_attn PRIVATE
    ${SANITIZE_CXX_FLAGS}
    ${INFO_FLAGS}
)
target_link_options(quan_attn PRIVATE
    ${SANITIZE_LINK_FLAGS}
)

target_link_directories(quan_attn PRIVATE
    ${KMPI_LIBRARY_DIRS}
    ${KML_LIBRARY_DIRS}
    ${KBLAS_LIBRARY_DIRS}
    ${CMAKE_CURRENT_SOURCE_DIR}     # libs8s8s32_opt.so
)
target_include_directories(quan_attn PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel_s8s8s32  # libs8s8s32_opt.so
)

set_target_properties(quan_attn PROPERTIES PREFIX "" SUFFIX ".so")
set_target_properties(quan_attn PROPERTIES POSITION_INDEPENDENT_CODE ON)    # Position-independent code

install(TARGETS s8s8s32_opt DESTINATION .)
install(TARGETS quan_attn DESTINATION .)
