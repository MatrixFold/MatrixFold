import os
import torch
import math
import time
import matplotlib.pyplot as plt
import sys
import re 
from tqdm import tqdm

q_u_max = 255
q_u_min = 0 
q_s_max = 127
q_s_min = -128
# ============= attn quan ==============
def quantize_per_token(x, qmin=-127, qmax=127):
    # x: [N, D]，每一行代表一个 token
    # token's scale: abs_max / qmax
    scales = torch.max(torch.abs(x), dim=1, keepdim=True)[0] / qmax
    scales[scales == 0] = 1.0  # 防止除 0
    q_x = torch.clamp(torch.round(x / scales), qmin, qmax).to(torch.int8)
    return q_x, scales

def quantize_per_channel(w, qmin=-127, qmax=127):
    # w: [in_features, out_features]
    # 对每个输出通道（每列）计算 scale
    scales = torch.max(torch.abs(w), dim=0, keepdim=True)[0] / qmax
    scales[scales == 0] = 1.0
    q_w = torch.clamp(torch.round(w / scales), qmin, qmax).to(torch.int8)
    return q_w, scales

def quantize_per_tensor(w, qmin=-127, qmax=127):
    scales = torch.max(torch.abs(w)) / qmax
    q_w = torch.clamp(torch.round(w / scales), qmin, qmax).to(torch.int8)
    return q_w, scales


def measure_fastest_time(func, iterations=100):
    func()

    fastest_time = float('inf')
    for _ in range(iterations):
        start_time = time.perf_counter()
        func()
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        if elapsed_time < fastest_time:
            fastest_time = elapsed_time

    return fastest_time

def get_smooth_py(expected_activate, expected_weight):
    K = expected_activate.size(1)

    for k in range(K):
        # 计算激活张量第 k 列的最大绝对值
        max_val_activate = expected_activate[:, k].abs().max().item()
        # 计算权重张量第 k 行的最大绝对值
        max_val_weight = expected_weight[k, :].abs().max().item()
        # 计算平滑因子
        smooth_factor = math.sqrt(max_val_activate) / math.sqrt(max_val_weight + 1e-8)
        # 更新对应列/行
        expected_activate[:, k] = expected_activate[:, k] / smooth_factor
        expected_weight[k, :] = expected_weight[k, :] * smooth_factor
    return expected_activate, expected_weight



def quantize_linear_projection_smooth_per_tensor(activate, weight):
    weight = weight.t()
    a, b = get_smooth_py(activate, weight) 
    qa, sa = quantize_per_tensor(a)
    qb, sb = quantize_per_tensor(b)
    # print(qa, qb, sep='\nqa\n')
    qc = torch.mm(qa.to(torch.int32), qb.to(torch.int32))
    return qc.to(torch.float32) * sa * sb

def attn_simple(activate, weight1, weight2, key_dim):
    q = torch.einsum('qc,ck->qk', activate, weight1) * (key_dim **(-0.5))
    k = torch.einsum('qc,ck->qk', activate, weight2)
    qk = torch.einsum('qc,ac->qa', q, k)
    # print(q.shape, k.shape, qk.shape, sep=' ')
    return qk

def attn_bmm_simple(activate, weight1, weight2, key_dim):
    q = torch.einsum('bqa,ahc->bqhc', activate, weight1) * (key_dim **(-0.5))
    k = torch.einsum('bka,ahc->bkhc', activate, weight2)
    
    qk = torch.einsum('bqhc,bkhc->bhqk', q, k)
    # print(q.shape, k.shape, qk.shape, sep=' ')
    return qk

def attn_bmm_trans_simple(activate, weight1, weight2, key_dim, verbose=True):
    q = torch.einsum('qa,ca->qc', activate, weight1) * (key_dim **(-0.5))
    k = torch.einsum('ka,ca->kc', activate, weight2)
    
    qk = torch.einsum('qc,kc->qk', q, k)
    # print(q.shape, k.shape, qk.shape, sep=' ')
    if verbose:
        print(f"q:{q}\n\nk:{k}\n\nqk:{qk}")
    return qk

def attn_bmm_trans_quan_simple(activate, weight1, weight2, key_dim, verbose=True):
    sq1, sw1 = get_smooth_py(activate, weight1)
    qq1, s1 = quantize_per_tensor(sq1)
    qw1, s2 = quantize_per_tensor(sw1)
    q = torch.einsum('qa,ca->qc', activate.to(torch.int32), weight1.to(torch.int32)).to(torch.float32) *s1 *s2* (key_dim **(-0.5))


    k = torch.einsum('ka,ca->kc', activate, weight2)
    
    qk = torch.einsum('qc,kc->qk', q, k)
    # print(q.shape, k.shape, qk.shape, sep=' ')
    if verbose:
        print(f"q:{q}\n\nk:{k}\n\nqk:{qk}")
    return qk

def attn_bmm_trans(activate, weight1, weight2, key_dim, verbose=True):
    q = torch.einsum('bqa,hca->bhqc', activate, weight1) * (key_dim **(-0.5))
    k = torch.einsum('bka,hca->bhkc', activate, weight2)
    
    qk = torch.einsum('bhqc,bhkc->bhqk', q, k)
    # print(q.shape, k.shape, qk.shape, sep=' ')
    if verbose:
        print(f"q:{q}\n\nk:{k}\n\nqk:{qk}")
    return qk

def quantize_linear_projection(activate, weight):
    x_token_max, _ = torch.max(torch.abs(activate), dim=0)
    linear_q_hidden_max, _ = torch.max(torch.abs(weight), dim=1)
    smooth_args = (x_token_max ** 0.5) / (linear_q_hidden_max ** 0.5)
    col_smooth = smooth_args.unsqueeze(0)
    row_smooth = smooth_args.unsqueeze(1)

    smoothed_x = activate / col_smooth
    smoothed_w = weight * row_smooth 

    qX, scale_X = quantize_per_token(smoothed_x)  
    qW, scale_W = quantize_per_channel(smoothed_w)
    qY = torch.mm(qX.to(torch.int32), qW.to(torch.int32))
    scale_effective = scale_X * scale_W  
    
    return qY, scale_effective