# CC=/home/dsk/gcc-14.2.0/bin/g++
CC=g++
# MARCH=-march=armv9-a+sme+sve2+sve+f32mm+sme-f64f64
MARCH=-march=armv9-a+sve+sme+sve2+f32mm
OPT=-O3 -funroll-loops -fno-schedule-insns
NOOPT=-O0
# FSAN=--fsanitize=memory -fsanitize-memory-track-origins=2 -fno-omit-frame-pointer

CXX_INCLUDE=-I/opt/HPCKit/latest/kml/bisheng/include/
CXX_LINK=-L/opt/HPCKit/latest/kml/bisheng/lib/kblas/nolocking -lkblas
# CXXFLAGS_CBLAS = -g ${MARCH} ${OPT} ${CXX_INCLUDE} ${CXX_LINK}  
TILE_ARGS=-DUSER_DEFINE_L2_M_TILE=256 -DUSER_DEFINE_L2_K_TILE=128 -DUSER_DEFINE_L2_N_TILE=32 \
          -DUSER_DEFINE_L1_M_TILE=64 -DUSER_DEFINE_L1_K_TILE=32 -DUSER_DEFINE_L1_N_TILE=32

OBJS = utils.cpp gemm.cpp kernel.s quan_kernel.cpp
MAIN_OBJS = main.cpp utils.cpp gemm.cpp kernel.s 
# test_16x4x16: $(OBJS)
# 	g++ $(OBJS) $(CXXFLAGS) -o test_16x4x16

# all: test_16x4x16 dsk_gemm
TARGET=test_s8s8s32
LIB_TARGET=libs8s8s32_opt.so

build: ${MAIN_OBJS}
	${CC} ${MAIN_OBJS} -g ${MARCH} ${OPT} ${CXX_INCLUDE} ${CXX_LINK}  ${TILE_ARGS} -o ${TARGET} 

build_debug: ${MAIN_OBJS}
	${CC} ${MAIN_OBJS} -g ${MARCH} ${NOOPT} ${CXX_INCLUDE} ${CXX_LINK}  ${TILE_ARGS} -o ${TARGET} 

build_lib: ${OBJS}
	${CC} -shared -fPIC -g ${OBJS} ${MARCH} ${OPT} -o ../${LIB_TARGET} 

build_lib_fsan: ${OBJS}
	${CC} -shared -fPIC -g ${OBJS} ${MARCH} ${OPT} ${FSAN} -o ../${LIB_TARGET}

build_test_lib: test_lib_main.cpp
	${CC} test_lib_main.cpp -g ${MARCH} ${OPT} ${CXX_INCLUDE} ${CXX_LINK} -I. -ls8s8s32_opt -L.. -o test_lib 

build_perf: ${OBJS} perf_main.cpp
	${CC} perf_main.cpp ${OBJS} -g ${MARCH} ${OPT} -I. -o test_perf 

build_test_pack: test_pack.cpp
	${CC} test_pack.cpp ${OBJS} -g ${MARCH} -O0 -I. -o test_pack 

build_test_trn: test_trn.cpp 
	${CC} test_trn.cpp utils.cpp kernel.s gemm.cpp -g ${MARCH} -O0 -I. -o test_trn 

build_test_freq: 
	${CC} freq_test.cpp utils.cpp kernel.s -g ${MARCH} -O3 -I. -o test_freq 

# TIMER=-DENABLE_TIMER
TIMER= 
FSAN=-fsanitize=address,undefined
# FSAN= 
# MEM=-DUSE_STACK_ALLOC
MEM= 
20250418_build:
	${CC} new.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp  -g ${MARCH} -O0 ${TIMER} ${MEM}  ${FSAN} -Wno-psabi  -I. -o 20250418

20250418_remove:
	@rm ./new

smooth:
	${CC} smooth.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp  -g ${MARCH} -O3 -DENABLE_TIMER -DUSE_STACK_ALLOC -I. -o smooth_single

omp_opt=-O3
# omp_opt=-O3 ${FSAN}
omp_opt=-O2
omp_opt=-O1
omp_opt=-O0 ${FSAN}
omp_opt=-O0 
omp_opt=-O3

omp_test:
	${CC} kernel_omp.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp ${MARCH} -Wno-psabi ${TIMER} -fopenmp ${omp_opt}  -g -I. -o omp_test
    
	# ${CC} kernel_omp.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp ${MARCH}  -Wno-psabi -fopenmp ${omp_opt} -DENABLE_TIMER -g -I. -o omp_test
# ${CC} kernel_omp.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp ${MARCH}  -fopenmp -O0 ${FSAN} -g -I. -o omp_test	
# ${CC} kernel_omp.cpp utils.cpp kernel.s gemm.cpp quan_kernel.cpp ${MARCH} -DUSE_STACK_ALLOC -fopenmp -O2 -g -I. -o omp_test
20250418: 20250418_remove 20250418_build

clean:
	@rm ${TARGET}

run:
	@./${TARGET}

test: build run
debug: build_debug run