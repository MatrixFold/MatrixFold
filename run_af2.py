#!/usr/bin/env python3

import kblas_op
kblas_op.init_comm()
import os
# print(os.environ['LD_PRELOAD'])
import torch.distributed as dist
import torch.multiprocessing as mp
from alphafold_pytorch_jit.distributed import get_rank
from alphafold_pytorch_jit import net as model
from alphafold.model import config
import jax
import torch
import numpy as np
import os
import time
import pickle
import sys
from runners.timmer import Timmers
from alphafold_pytorch_jit.check import check_tensor, check_enabled

import r3_op
from alphafold.model import r3
from alphafold.model.r3 import Rots, Vecs

def trace_handler(p):
    # 保存 trace 到文件，可以在 Google Chrome 的 about:tracing 或 Perfetto 中打开
    p.export_chrome_trace("cpu_memory_trace.json") 
    # 打印内存统计信息到控制台
    print(p.key_averages().table(sort_by="cpu_memory_usage", row_limit=10))
    # 也可以导出内存时间线
    p.export_memory_timeline("cpu_memory_timeline.html")


def rots_mul_rots_op(a: Rots, b: Rots) -> Rots:
  return r3_op.r3_cal.rots_mul_rots(r3_op.Rot(a), r3_op.Rot(b)).ret_namedtuple()

def rots_mul_vecs_op(m: Rots, v: Vecs) -> Vecs:
  return r3_op.r3_cal.rots_mul_vecs(r3_op.Rot(m), r3_op.Vec(v)).ret_namedtuple()

r3.rots_mul_rots = rots_mul_rots_op
r3.rots_mul_vecs = rots_mul_vecs_op

jax.config.update("jax_disable_jit", True)

try:
    use_tpp = (os.environ.get('USE_TPP') == '1')
    if use_tpp:
        from alphafold_pytorch_jit.basics import GatingAttention
        from tpp_pytorch_extension.alphafold.Alpha_Attention import GatingAttentionOpti_forward

        def GAU_wrapper(*args, **kwargs):
            st = time.time()
            res = GatingAttentionOpti_forward(*args, **kwargs)
            ed = time.time()
            print(f'TPP GAU: {ed-st}',flush=True)
            return res

        GatingAttention.forward = GAU_wrapper
        from alphafold_pytorch_jit.backbones import TriangleMultiplication
        from tpp_pytorch_extension.alphafold.Alpha_TriangleMultiplication import TriangleMultiplicationOpti_forward

        TriangleMultiplication.forward = TriangleMultiplicationOpti_forward
        is_tpp = True
        print('Running with Intel Optimizations. TPP extension detected !!!!!!!!!!!!!!!!!!!!!!')
except:
    is_tpp = False
    print('[warning] No TPP extension detected, will fallback to imperative mode !!!!!!!!!!!!!!!!!!!!!!')

try:
    use_bgemm = (os.environ.get('USE_BGEMM') == '1')
    use_int8 = (os.environ.get('AF2_INT8') == '1')
    if use_bgemm:
        from kblas_op import gating_attention
        def GatingAttentionOpti_forward_(
            self, q_data, m_data, bias, nonbatched_bias=torch.Tensor()
        ):
            if (
                q_data.dtype == torch.float16
                or m_data.dtype == torch.float16
                or bias.dtype == torch.float16
                or nonbatched_bias.dtype == torch.float16
                or self.query_w.dtype == torch.float16
                or self.key_w.dtype == torch.float16
                or self.value_w.dtype == torch.float16
                or self.gating_w.dtype == torch.float16
                or self.gating_b.dtype == torch.float16
                or self.output_w.dtype == torch.float16
                or self.output_b.dtype == torch.float16
            ):
                # print('using gating attention bgemm',flush=True)
                if check_enabled():
                    q_data_nan_num = q_data.isnan().sum()
                    if q_data_nan_num != 0:
                        print(f'[ERROR] nan {q_data_nan_num} found in input of gating attention q_data', file=sys.stderr)
                    bias_nan_num = bias.isnan().sum()
                    if bias_nan_num != 0:
                        print(f'[ERROR] nan {bias_nan_num} found in input of gating attention bias', file=sys.stderr)
                        oijioe
                    bias_inf_num = bias.isinf().sum()
                    if bias_inf_num != 0:
                        print(f'[ERROR] inf {bias_inf_num} found in input of gating attention bias {bias.dtype}', file=sys.stderr)
                        oijioe
                    nonbatched_bias_nan_num = nonbatched_bias.isnan().sum()
                    if nonbatched_bias_nan_num != 0:
                        print(f'[ERROR] nan {nonbatched_bias_nan_num} found in input of gating attention nonbatched_bias', file=sys.stderr)
                print(nonbatched_bias.shape, flush=True)
                print(self.gating_w.shape, flush=True)
                print(self.gating_b.shape, flush=True)
                print(self.output_w.shape, flush=True)
                print(self.output_b.shape, flush=True)
                st = time.time()
                output = gating_attention(
                    q_data.type(torch.float16),
                    m_data.type(torch.float16),
                    bias.type(torch.float32),
                    nonbatched_bias.type(torch.float32),
                    self.query_w.type(torch.float16),
                    self.key_w.type(torch.float16),
                    self.value_w.type(torch.float16),
                    self.gating_w.type(torch.float16),
                    self.gating_b.type(torch.float16),
                    self.output_w.type(torch.float16),
                    self.output_b.type(torch.float16),
                    self.key_dim,
                    self.value_dim,
                    True,
                    use_int8
                )
                ed = time.time()
                if check_enabled():
                    nan_num = output.isnan().sum()
                    if nan_num != 0:
                        print(f'[ERROR] nan {nan_num} found in gating attention', flush=True, file=sys.stderr)
                        fefaef
                print(f'bgemm gating attention: {ed-st}',flush=True)
                # sys.exit("finish first GatingAttentionOpti_forward_")
                return output
            else:
                st = time.time()
                output = gating_attention(
                    q_data,
                    m_data,
                    bias,
                    nonbatched_bias,
                    self.query_w,
                    self.key_w,
                    self.value_w,
                    self.gating_w,
                    self.gating_b,
                    self.output_w,
                    self.output_b,
                    self.key_dim,
                    self.value_dim,
                    True,
                    use_int8
                )
                ed = time.time()
                print(f'bgemm gating attention(fp32): {ed-st}',flush=True)
                return output
        def NoGatingAttentionOpti_forward(
            self, q_data, m_data, bias, nonbatched_bias=torch.Tensor()
        ):
            # if (
            #     q_data.dtype == torch.float16
            #     or m_data.dtype == torch.float16
            #     or bias.dtype == torch.float16
            #     or nonbatched_bias.dtype == torch.float16
            #     or self.query_w.dtype == torch.float16
            #     or self.key_w.dtype == torch.float16
            #     or self.value_w.dtype == torch.float16
            #     or self.output_w.dtype == torch.float16
            #     or self.output_b.dtype == torch.float16
            # ):
            if False:
                print(q_data.isnan().any())
                print(m_data.isnan().any())
                print(bias.isnan().any())
                print(nonbatched_bias.isnan().any())
                print(self.query_w.isnan().any())
                print(self.key_w.isnan().any())
                print(self.value_w.isnan().any())
                print(self.output_w.isnan().any())
                print(self.output_b.isnan().any())

                # print('using gating attention bgemm',flush=True)
                st = time.time()
                output = gating_attention(
                    q_data.type(torch.float16),
                    m_data.type(torch.float16),
                    bias.type(torch.float32),
                    nonbatched_bias.type(torch.float32),
                    self.query_w.type(torch.float16),
                    self.key_w.type(torch.float16),
                    self.value_w.type(torch.float16),
                    torch.empty((0,0,0), dtype=torch.float16),
                    torch.empty((0), dtype=torch.float16),
                    self.output_w.type(torch.float16),
                    self.output_b.type(torch.float16),
                    self.key_dim,
                    self.value_dim,
                    False,
                    use_int8
                )
                ed = time.time()
                print(q_data.shape, self.query_w.shape)
                print(bias)
                # torch.save(bias, 'bias.pt')
                # torch.save(bias.to(torch.float16), 'bias16.pt')
                print(output.shape)
                print(output)
                print(output.isnan().sum())
                print(nonbatched_bias)
                print(output.max())
                if check_enabled() and output.isnan().any():
                    fefaef
                print(f'bgemm no gating attention: {ed-st}',flush=True)
                return output
            else:
                if check_enabled():
                    print(q_data.isnan().any())
                    print(m_data.isnan().any())
                    print(bias.isnan().any(), flush=True)
                    print(nonbatched_bias.isnan().any())
                    print(self.query_w.isnan().any())
                    print(self.key_w.isnan().any())
                    print(self.value_w.isnan().any())
                    print(self.output_w.isnan().any())
                    print(self.output_b.isnan().any())
                print(q_data.shape)
                print(m_data.shape)
                print(bias.shape, flush=True)
                print(nonbatched_bias.shape)
                print(self.query_w.shape)
                print(self.key_w.shape)
                print(self.value_w.shape)
                print(self.output_w.shape)
                print(self.output_b.shape, flush=True)
                check_tensor(bias)
                st = time.time()
                output = gating_attention(
                    q_data.type(torch.float32),
                    m_data.type(torch.float32),
                    bias.type(torch.float32),
                    nonbatched_bias.type(torch.float32),
                    self.query_w.type(torch.float32),
                    self.key_w.type(torch.float32),
                    self.value_w.type(torch.float32),
                    torch.empty((0,0,0), dtype=torch.float32),
                    torch.empty((0), dtype=torch.float32),
                    self.output_w.type(torch.float32),
                    self.output_b.type(torch.float32),
                    self.key_dim,
                    self.value_dim,
                    False,
                    use_int8
                )
                ed = time.time()
                print(f'bgemm no gating attention(fp32): {ed-st}',flush=True)
                return output
        # from alphafold_pytorch_jit.basics import GatingAttention
        # GatingAttention.forward = GatingAttentionOpti_forward_
        if os.environ.get('AF2_INT8') != '1':
            from alphafold_pytorch_jit.basics import GatingAttention
            GatingAttention.forward = GatingAttentionOpti_forward_
        from alphafold_pytorch_jit.basics import NoGatingAttention
        NoGatingAttention.forward = NoGatingAttentionOpti_forward

        from kblas_op import linear
        bf16 = (os.environ.get('AF2_BF16') == '1')
        def linear_opt(self, input):
            # print('linear shape: ', input.shape, self.weight.shape, self.bias.shape)
            # print('linear dtype: ', input.dtype, self.weight.dtype, self.bias.dtype)
            st = time.time()
            if bf16 or (torch.float16 in [input.dtype, self.weight.dtype, self.bias.dtype]):
                res = linear(input.to(torch.float16), self.weight.to(torch.float16), self.bias.to(torch.float16), use_int8)
            else:
                res = linear(input, self.weight, self.bias, use_int8)
            # try:
            #     check_tensor(input, 'linear input')
            #     check_tensor(res, 'linear outupt')
            # except:
            #     if get_rank() == 0:
            #         torch.save( input,"T1058_except_input.pt")
            #         torch.save(self.bias,"T1058_except_bias.pt")
            #         torch.save( self.weight,"T1058_except_weight.pt")
            #         torch.save( res,"T1058_except_output.pt")
            #     sys.exit("save end")
            if check_enabled() and res.isnan().any():
                print(f'check input of linear: {input.isnan().sum()}')
                print(f'[ERROR] nan found in linear', flush=True, file=sys.stderr)
                res = torch.nan_to_num(res)
            ed = time.time()
            print(f'LINEAR: {ed-st} {res.dtype}', flush=True)
            return res
        torch.nn.Linear.forward = linear_opt
except:
    is_bgemm = False
    print('[warning] No BGEMM extension detected, will fallback to imperative mode !!!!!!!!!!!!!!!!!!!!!!')

# # @profile
def main():
    bf16 = (os.environ.get('AF2_BF16') == '1')
    int8 = (os.environ.get('AF2_INT8') == '1')
    print("bf16 variable: ", bf16)
    print("int8 variable: ", int8)
    # data = np.load('afdb/processed_features.npz', allow_pickle=True)
    # data = np.load(f'{sys.argv[2]}', allow_pickle=True)
    print(f"======================= loading data {sys.argv[2]} =========================")
    data = np.load(f'{sys.argv[2]}', allow_pickle=True)
    processed_feature_dict = {}
    for k in data.files:
        processed_feature_dict[k] = data[k]
    processed_feature_dict.keys()

    plddts = {}

    processed_feature_dict = jax.tree_map(
        lambda x: torch.tensor(x), processed_feature_dict)

    from runners.timmer import Timmers
    h_timmer = Timmers(f'output_dir/timers/{sys.argv[1]}-time-920f.txt')

    num_ensemble = 1
    random_seed = 0

    model_runners = {}
    model_list = ['model_1']
    print("List of models:", model_list)
    for model_name in model_list:
        model_config = config.model_config(model_name)
        model_config['data']['eval']['num_ensemble'] = num_ensemble
        root_params = 'afdb/weights/extracted/' + model_name
        # if os.environ.get('AF2_INT8') == '1':
        #     print("======================= opt weight loaded =========================")
        #     root_params = 'afdb/weights/extracted/' + model_name + '_opt'
        #     # root_params = 'afdb/weights/extracted/' + model_name
        # else:
        #     print("======================= ori weight loaded =========================")
        #     root_params = 'afdb/weights/extracted/' + model_name
        model_runner = model.RunModel(
            model_config,
            root_params,
            h_timmer,
            random_seed)
        model_runners[model_name] = model_runner
    h_timmer.add_timmer('model_1 infer')

    # tp = TraceProfiler(output=open('./bf16_pytracing.json', 'wb'))
    with torch.no_grad():
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,  # 启用CPU活动分析
            ],
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=2, repeat=1), # 等待1步，预热1步，记录2步
            on_trace_ready=trace_handler, # 记录完成后调用 trace_handler
            record_shapes=True, # 记录操作的输入形状
            profile_memory=True, # 追踪内存分配/释放
            with_stack=True # 记录调用栈信息，帮助定位代码位置
        ) as prof:
        # with torch.cpu.amp.autocast(enabled=bf16):
            # with torch.autograd.profiler.profile(enabled=True, use_cuda=False, record_shapes=False, profile_memory=False) as prof:
            # with tp.traced():
            prediction_result = model_runner(processed_feature_dict)
    # prof.export_chrome_trace('./af2_profile.json')

    print('### [INFO] post-assessment: plddt', flush=True)
    timmer_name = f'post-assessment by plddt: {model_name}'
    # timmer.add_timmer(timmer_name)
    plddts[model_name] = np.mean(prediction_result['plddt'])
    print("plddts score = ", plddts[model_name], flush=True)
    
    from alphafold.common import protein
    from alphafold.common import residue_constants

    b_factors = np.repeat(
            prediction_result['plddt'][:,None],residue_constants.atom_type_num,axis=-1)
    unrelaxed_protein = protein.from_prediction(
            jax.tree_map(lambda x:x.detach().numpy(),processed_feature_dict),
            prediction_result,
            b_factors)
    if get_rank() == 0:
        with open(f'output_dir/pdb/{sys.argv[1]}.pdb','w') as h:
        # with open(f'{sys.argv[1]}.pdb','w') as h:
            h.write(protein.to_pdb(unrelaxed_protein))
    
        if 'sidechains' in prediction_result['structure_module']:
            del prediction_result['structure_module']['sidechains']
        
        # with open(f'{sys.argv[1]}.pkl', 'wb') as f:
        with open(f'output_dir/pkl/{sys.argv[1]}.pkl', 'wb') as f:
        #   pickle.dump(prediction_result['representations']['msa_first_row'], f, protocol=4)
        #   pickle.dump(prediction_result, f, protocol=4)
            pickle.dump(prediction_result, f, protocol=4)



def init_process( fn, backend='gloo'):
    """
    为每个进程初始化分布式环境，保证相互之间可以通信，并调用函数fn。
    """
    # os.environ['MASTER_ADDR'] = '127.0.0.1'
    # os.environ['MASTER_PORT'] = '29500'
    # os.environ['RANK'] = str(rank)
    # os.environ['WORLD_SIZE'] = str(size)
    if 'RANK' not in os.environ:
        os.environ['RANK'] = os.environ['OMPI_COMM_WORLD_RANK']
    if 'WORLD_SIZE' not in os.environ:
        os.environ['WORLD_SIZE'] = os.environ['OMPI_COMM_WORLD_SIZE']
    rank = int(os.environ['RANK'])
    size = int(os.environ['WORLD_SIZE'])
    dist.init_process_group(backend, rank=rank, world_size=size)
    cpu_available = os.sched_getaffinity(os.getpid())
    # cpu_per_process = len(cpu_available) // 2
    cpu_per_process = int(os.environ['OMP_NUM_THREADS'])
    torch.set_num_threads(cpu_per_process)
    # print(list(cpu_available)[cpu_per_process*rank:cpu_per_process*(rank+1)])
    # os.sched_setaffinity(os.getpid(), list(cpu_available)[cpu_per_process*rank:cpu_per_process*(rank+1)])	# 绑定核心
    print(list(cpu_available)[:cpu_per_process])
    os.sched_setaffinity(os.getpid(), list(cpu_available)[:cpu_per_process])	# 绑定核心
    print(dist.get_world_size(), flush=True)
    # assert(dist.get_world_size() == 2)
    fn()
    
    
def run(world_size, func):
    """
    启动world_size个进程，并执行函数func。
    """
    processes = []
    mp.set_start_method("spawn")
    for rank in range(world_size):
        p = mp.Process(target=init_process, args=(rank, world_size, func))
        p.start()
        processes.append(p)
    for p in processes:
        p.join()

if __name__ == '__main__':
    t1 = time.time();
    # run(1, main) # 这里的func随后会被替换为不同的分布式示例函数
    if 'RANK' in os.environ:
        init_process(main)
    else:
        main()
    t2 = time.time();
    print('  # [TIME] tota duration =', (t2 - t1), 'sec')

