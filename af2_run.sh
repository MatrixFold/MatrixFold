# export LD_PRELOAD=$LD_PRELOAD:/home/dsk/anaconda3/envs/psi/lib/libstdc++.so.6:/home/dsk/anaconda3/envs/psi/lib/libgcc_s.so.1
# export LD_PRELOAD=/root/BiShengCompiler-3.2.0.1-aarch64-linux/lib/libjemalloc.so:$LD_PRELOAD    # use dsk bf16 code Required Env

# # ============== ASAN DEBUG ==================
# # ASAN_LIB=$(gcc -print-file-name=libasan.so)
# # export LD_PRELOAD=$ASAN_LIB:$LD_PRELOADl

# #export OMP_NUM_THREADS=288
# export OMP_NUM_THREADS=72
# #export USE_TPP=1
# # export AF2_BF16=0
# export AF2_BF16=1
# export USE_BGEMM=1
# # export USE_BGEMM=0
# # export AF2_INT8=0
# export AF2_INT8=1

# # numa=0-143
# numa=144-287
# # numa=288-431
# # numa=432-575

# # data=T1024 # seq_len = 408
# # data=T1050 # seq_len = 779
# # data=T1058
# # data=T1055  # seq_len = 148
# # data=T1044  # bug
# data=T1084 # seq_len = 73
# # data=T1053  #nan

# # numactl -C 0-287 python run_af2.py test38
# # numactl -C 288-431 python run_af2.py test38
# # numactl -C ${numa} gdb --args python run_af2.py ${data} ${data}
# # /usr/bin/time -v numactl -C ${numa} python run_af2.py ${data} ${data}
# numactl -C ${numa} python run_af2.py ${data} ${data}
# # numactl -C 288-359 uftrace record run_af2.py 2``
# #numactl -C 0-287 python run_af2.py 2
# #numactl -C 344-415 uftrace record run_af2.py 2

#set -u

export LD_PRELOAD=/root/BiShengCompiler-3.2.0.1-aarch64-linux/lib/libjemalloc.so:$LD_PRELOAD
export LD_PRELOAD=/home/lutao/anaconda3/envs/psi/lib/libnuma.so:$LD_PRELOAD

export MALLOC_CONF="oversize_threshold:1,background_thread:true,metadata_thp:auto,dirty_decay_ms:-1,muzzy_decay_ms:-1"

# export LD_LIBRARY_PATH=/opt/HPCKit/latest/kml/gcc/lib/kblas/omp:$LD_LIBRARY_PATH
#export LD_PRELOAD=/opt/HPCKit/latest/kml/gcc/lib/kblas/omp/libkblas_armv9p_v2.4.0.so:$LD_PRELOAD
# export LD_PRELOAD=/home/dsk/hgemm/libkblas_armv9p_v25.0.0.so
# export LD_PRELOAD=/home/lutao/open-omics-alphafold/af2_extension/kernel/kernel_hgemm_widen/hgemm_test_32x2x32/hgemm_test/libkblas.so:$LD_PRELOAD
export TORCH_STRUCT=1
#export OMP_NUM_THREADS=288
export OMP_NUM_THREADS=72
#export USE_TPP=1
export AF2_FP16=1
export USE_BGEMM=1
if [ "$1" == "T1044_dist4" ]; then
    echo "Detected T1044_dist4, exiting."
    exit 0
fi
#numactl -C 144-215 python run_af2.py test_sparse afdb/processed_features.npz
# numactl -C 144-215 python run_af2.py  $1 $2
#numactl -C 360-503 python run_af2.py  $1 $2
#numactl -C 0-71,288-359 python run_af2.py  $1 $2
#numactl -C 288-359 uftrace record run_af2.py 2 
#numactl -C 0-287 python run_af2.py 2
#numactl -C 344-415 uftrace record run_af2.py 2
python3  bind_launch.py --nproc_per_node $3 --start_numa $4  run_af2.py $1 $2 
#  mpirun --map-by rankfile:file=rankfile -np 2 --report-bindings python3  run_af2.py   $1 $2
#  /usr/bin/time -v numactl -C 288-359 python3  run_af2.py   $1 $2
# numactl -C 144-215 gdb --args python run_af2.py  $1 $2
# numactl -C 144-215 python -m memory_profiler  run_af2.py  $1 $2

