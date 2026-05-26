#!/usr/bin/env python3
import random
import string

def random_str():
    return ''.join(random.choice(string.ascii_letters + string.digits) for _ in range(8))

# 生成8位随机字符串
import os
import subprocess
import sys
from argparse import ArgumentParser, REMAINDER
import torch


def parse_args():
    """
    Helper function parsing the command line options
    @retval ArgumentParser
    """
    parser = ArgumentParser(description="PyTorch distributed training launch "
                                        "helper utilty that will spawn up "
                                        "multiple distributed processes")

    # Optional arguments for the launch helper
    parser.add_argument("--nnodes", type=int, default=1,
                        help="The number of nodes to use for distributed "
                             "training")
    parser.add_argument("--node_rank", type=int, default=0,
                        help="The rank of the node for multi-node distributed "
                             "training")
    parser.add_argument("--nproc_per_node", type=int, default=1,
                        help="The number of processes to launch on each node, "
                             "for GPU training, this is recommended to be set "
                             "to the number of GPUs in your system so that "
                             "each process can be bound to a single GPU.")
    parser.add_argument("--master_addr", default="127.0.0.1", type=str,
                        help="Master node (rank 0)'s address, should be either "
                             "the IP address or the hostname of node 0, for "
                             "single node multi-proc training, the "
                             "--master_addr can simply be 127.0.0.1")
    parser.add_argument("--master_port", default=29501, type=int,
                        help="Master node (rank 0)'s free port that needs to "
                             "be used for communciation during distributed "
                             "training")
    parser.add_argument('--no_hyperthreads', action='store_true',
                        help='Flag to disable binding to hyperthreads')
    parser.add_argument('--no_membind', action='store_true',
                        help='Flag to disable memory binding')
    parser.add_argument('--start_numa', type=int, default=0)

    # non-optional arguments for binding
    # parser.add_argument("--nsockets_per_node", type=int, required=True,
    #                     help="Number of CPU sockets on a node")
    # parser.add_argument("--ncores_per_socket", type=int, required=True,
    #                     help="Number of CPU cores per socket")

    # positional
    parser.add_argument("training_script", type=str,
                        help="The full path to the single GPU training "
                             "program/script to be launched in parallel, "
                             "followed by all the arguments for the "
                             "training script")

    # rest from the training program
    parser.add_argument('training_script_args', nargs=REMAINDER)
    return parser.parse_args()

def main():
    args = parse_args()

    # variables for numactrl binding
    NGPUS_PER_SOCKET = args.nproc_per_node 

    # world size in terms of number of processes
    dist_world_size = args.nproc_per_node * args.nnodes
    print(dist_world_size)

    # set PyTorch distributed related environmental variables
    current_env = os.environ.copy()
    current_env["MASTER_ADDR"] = args.master_addr
    if 'MASTER_PORT' not in current_env:
        current_env["MASTER_PORT"] = str(args.master_port)
    current_env["WORLD_SIZE"] = str(dist_world_size)
    current_env['OMPI_COMM_WORLD_SIZE'] = str(dist_world_size)
    shm_prefix = '/' + random_str()
    current_env['SHM_PREFIX'] = shm_prefix

    processes = []
    files = []
    # subprocess.call([f'rm -rf /dev/shm{shm_prefix}*' ], shell=True)
    try:
        for local_rank in range(0, args.nproc_per_node):
            # each process's rank
            # if args.logname:
            #     f = open(f'output_dir/dis_logs/{args.training_script_args[0]}-{sys.argv[1]}-rank{local_rank}.log', 'w')
            # else:
            #     f = open(f'output_dir/dis_logs/{args.training_script_args[0]}-rank{local_rank}.log', 'w')
            f = open(f'output_dir/dis_logs/{args.training_script_args[0]}-rank{local_rank}.log', 'w')
            dist_rank = args.nproc_per_node * args.node_rank + local_rank
            current_env["RANK"] = str(dist_rank)
            current_env['OMPI_COMM_WORLD_RANK'] = str(dist_rank)
            # current_env['LD_PRELOAD'] = f"/home/leikelun/.local/spack/opt/spack/linux-openeuler22-aarch64/gcc-12.3.1/gcc-14.2.0-nvcsl2g4akppc3y6uiazyclowk2egt5f/lib64/libasan.so.8:{current_env['LD_PRELOAD']}"


            # Instead of binding to a set of cores which this task has exclusive access to,
            #   bind to all cores on the local NUMA node (may share them with other ranks)
            local_node = local_rank
            numactlargs = ["--cpunodebind={}".format(local_node + args.start_numa)]

            ## form numactrl binding command
            #cpu_ranges = [local_rank * NCORES_PER_GPU,
            #             (local_rank + 1) * NCORES_PER_GPU - 1,
            #             local_rank * NCORES_PER_GPU + (NCORES_PER_GPU * NGPUS_PER_SOCKET * NSOCKETS),
            #             (local_rank + 1) * NCORES_PER_GPU + (NCORES_PER_GPU * NGPUS_PER_SOCKET * NSOCKETS) - 1]
            #
            #numactlargs = []
            #if args.no_hyperthreads:
            #    numactlargs += [ "--physcpubind={}-{}".format(*cpu_ranges[0:2]) ]
            #else:
            #    numactlargs += [ "--physcpubind={}-{},{}-{}".format(*cpu_ranges) ]

            if not args.no_membind:
                memnode = local_rank 
                numactlargs += [ "--membind={}".format(memnode + args.start_numa) ]
            use_uftrace = 'USE_UFTRACE' in os.environ
            use_perf = False
            use_time = False
            if use_uftrace and local_rank == 0:
                print("uftrace enabled")
                prefix = ["uftrace", "record"]
            elif use_perf and local_rank == 0:
                prefix = ["perf", "record", "-g", "python3"]
            elif use_time:
                prefix = ["/usr/bin/time", "-v", sys.executable, "-u"]
            else:
                prefix = [sys.executable]
            # spawn the processes
            cmd = [ "/usr/bin/numactl" ] \
                + numactlargs \
                + prefix \
                + [ 
                    args.training_script,
                  ] \
                + args.training_script_args
            print(cmd)

            process = subprocess.Popen(cmd, env=current_env, stdout=f, stderr=f)
            processes.append(process)
            files.append(f)

        for i, process in enumerate(processes):
            code = process.wait()
            if code != 0:
                print(f'rank {i} return {code}')
        for f in files:
            f.close()
    except :
        pass
    finally:
    
        subprocess.call([f'rm -rf /dev/shm{shm_prefix}*' ], shell=True)


if __name__ == "__main__":
    main()
