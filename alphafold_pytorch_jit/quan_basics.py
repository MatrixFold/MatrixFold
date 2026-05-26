import torch
import sys
from torch import nn
import time
import os
import quan_attn
import inspect
import psutil, threading, time
fp16_info = torch.finfo(torch.float16)
min_fp16, max_fp16 = fp16_info.min, fp16_info.max


class qGatingAttention(nn.Module):
  """Multihead attention w/ Gating"""

  def __init__(self, config, global_config, a_dim, m_dim, output_dim):
    super().__init__()
    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim
    # k,v dim
    self.key_dim = self.config.get('key_dim', int(a_dim))
    self.value_dim = self.config.get('value_dim', int(m_dim))
    self.num_head = self.config['num_head']
    assert self.key_dim % self.num_head == 0
    assert self.value_dim % self.num_head == 0
    self.key_dim = self.key_dim // self.num_head
    self.value_dim = self.value_dim // self.num_head
    # q,k,v weights
    # ============================ ahc -> hca ============================
    self.query_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.key_dim),requires_grad=False)
    self.key_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.key_dim),requires_grad=False)
    self.value_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.value_dim),requires_grad=False)
    self.gating_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.value_dim),requires_grad=False)
    self.output_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim, self.output_dim),requires_grad=False)
    # self.query_w = nn.Parameter(torch.Tensor(self.num_head,self.key_dim,a_dim),requires_grad=False)
    # self.key_w = nn.Parameter(torch.Tensor(self.num_head,self.key_dim,m_dim),requires_grad=False)
    # self.value_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim,m_dim),requires_grad=False)

    # self.gating_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim,a_dim),requires_grad=False)
    self.gating_b = nn.Parameter(torch.Tensor(self.num_head,self.value_dim),requires_grad=False)
    # self.output_w = nn.Parameter(torch.Tensor(self.num_head,self.output_dim,self.value_dim),requires_grad=False)
    self.output_b = nn.Parameter(torch.Tensor(self.output_dim),requires_grad=False)
    # softmax & act fn
    self.softmax = nn.Softmax(dim=-1)
    self.sigmoid = nn.Sigmoid()
    # self.is_distributed = is_distributed     
    bf16 = (os.environ.get('AF2_BF16') == '1')
    if bf16:
      self.half()
  
  @torch.jit.ignore
  def read_time(self) -> float:
    return time.time()

  # from memory_profiler import profile
  # @profile
  def forward(self, q_data, m_data, bias, nonbatched_bias=torch.Tensor()):
    """Builds Attention module.
    Arguments:
      q_data: A tensor of queries, shape [batch_size, N_queries, q_channels].
      m_data: A tensor of memories from which the keys and values are
        projected, shape [batch_size, N_keys, m_channels].
      bias: A bias for the attention, shape [batch_size, N_queries, N_keys].
      nonbatched_bias: Shared bias, shape [N_queries, N_keys].
    Returns:
      A float32 tensor of shape [batch_size, N_queries, output_dim].
    """
    print("----------------- qGatingAttention forward ------------------")
    print(f"q_data.shape:{q_data.shape}")
    print(f"m_data.shape:{m_data.shape}")
    print(f"linear_q.shape:{self.query_w.shape}")
    print(f"linear_k.shape:{self.key_w.shape}")
    print(f"linear_v.shape:{self.value_w.shape}")
    print(f"========== bias shape:{bias.shape}, {nonbatched_bias.shape} =============")
    # ========================= export data for paper writing =========================
    # torch.save(q_data, "activate.pt")
    # torch.save(self.query_w, "linear_q_weight.pt")
    # torch.save(self.key_w, "linear_k_weight.pt")


    # print(f"nonbatched_bias.shape={nonbatched_bias.shape}")
    
    # def print_top_n_stack(n: int):
    #     # 获取整个调用栈
    #     stack = inspect.stack()
    #     # 从第 1 个元素开始，取两个帧信息（第 0 个是当前函数）
    #     for frame_info in stack[1:n]:
    #         print(f"文件：{frame_info.filename}，行号：{frame_info.lineno}，函数：{frame_info.function}")
    # print_top_n_stack(6)
    # sys.exit("print over!!!")

    # print(f"=============== origin trans logits ==============")
    # if not torch.equal(q_data, m_data):
      # print("q_data != m_data")
      # print_top_n_stack(6)
      # sys.exit("q_data != m_data")

    # trans_query_w = (self.query_w.permute(1,2,0)).contiguous() # ahc-> hca
    # trans_key_w = (self.key_w.permute(1,2,0)).contiguous()
  
    # t1 = self.read_time()
    # if nonbatched_bias.shape[0] > 0:    #logits_bias = float32
    #   print("-----------------nonbatched_bias.dtype, nonbatched_bias.shape, bias.dtype, bias.shape ------------------")
    #   print(nonbatched_bias.dtype, nonbatched_bias.shape, bias.dtype, bias.shape, sep = '\t\t ')
    #   logits_bias = bias + torch.unsqueeze(nonbatched_bias, dim=0)
    # else:
    #   print("-----------------bias.dtype, bias.shape ------------------")
    #   print(nonbatched_bias.dtype, nonbatched_bias.shape, bias.dtype, bias.shape, sep = '\t\t ')
    #   logits_bias = bias
    # logits_bias = logits_bias.to(torch.float32).contiguous()
    # if logits_bias.dtype != torch.float32:
      # print_top_n_stack(6)
      # sys.exit("logits_bias dtype is not float32")
    # t2 = self.read_time()
    # print(f'=============== qGating_logits_bias_add_Time: {t2-t1} =================', flush=True)
    # if not torch.equal(q_data, m_data):
    #   print("q_data != m_data")
    #   torch.set_printoptions(profile='full', precision=4, sci_mode=False)
    #   print(q_data[0], m_data[0], sep='\n')
    #   print_top_n_stack(6)
    #   sys.exit("q_data != m_data")
    # if nonbatched_bias.isnan().any():
    #   print_top_n_stack(6)
    #   sys.exit("nonbatched_bias.isnan().any()")

    from kblas_op import gating_attention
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
      True
    )
    # if (
    #     q_data.dtype == torch.float16
    #     or m_data.dtype == torch.float16
    #     or bias.dtype == torch.float16
    #     or nonbatched_bias.dtype == torch.float16
    #     or self.query_w.dtype == torch.float16
    #     or self.key_w.dtype == torch.float16
    #     or self.value_w.dtype == torch.float16
    #     or self.gating_w.dtype == torch.float16
    #     or self.gating_b.dtype == torch.float16
    #     or self.output_w.dtype == torch.float16
    #     or self.output_b.dtype == torch.float16
    # ):
    #   output = gating_attention(
    #     q_data.type(torch.float16),
    #     m_data.type(torch.float16),
    #     bias.type(torch.float32),
    #     nonbatched_bias.type(torch.float32),
    #     self.query_w.type(torch.float16),
    #     self.key_w.type(torch.float16),
    #     self.value_w.type(torch.float16),
    #     self.gating_w.type(torch.float16),
    #     self.gating_b.type(torch.float16),
    #     self.output_w.type(torch.float16),
    #     self.output_b.type(torch.float16),
    #     self.key_dim,
    #     self.value_dim,
    #     True,
    #     True
    #   )
    # else:
    #   output = gating_attention(
    #     q_data.type(torch.float32),
    #     m_data.type(torch.float32),
    #     bias.type(torch.float32),
    #     nonbatched_bias.type(torch.float32),
    #     self.query_w.type(torch.float32),
    #     self.key_w.type(torch.float32),
    #     self.value_w.type(torch.float32),
    #     self.gating_w.type(torch.float32),
    #     self.gating_b.type(torch.float32),
    #     self.output_w.type(torch.float32),
    #     self.output_b.type(torch.float32),
    #     self.key_dim,
    #     self.value_dim,
    #     True,
    #     False
    #   )
    ed = time.time()
    print(f'=============== qGating_kernel_Time: {ed-st} =================', flush=True)
    return output

    if q_data.dtype == torch.float16:
      
      t1 = self.read_time()
      # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data, m_data, self.query_w.type(torch.float16), self.key_w.type(torch.float16), self.key_dim) 
      # weights = quan_attn.quan_qk_softmax(q_data, m_data, self.query_w, self.key_w, logits_bias, self.key_dim) 
      output = quan_attn.quan_gating_cblas(q_data, m_data, self.query_w, self.key_w, self.value_w, 
      self.gating_w, self.gating_b, self.output_w, self.output_b, bias.to(torch.float32), nonbatched_bias.to(torch.float32), self.key_dim) 
      t2 = self.read_time()
      # if output.isnan().any():
      #   debug_data = {
      #     'q_data':          q_data.cpu(),
      #     'm_data':          m_data.cpu(),
      #     'query_w':         self.query_w.cpu(),
      #     'key_w':           self.key_w.cpu(),
      #     'value_w':         self.value_w.cpu(),
      #     'gating_w':        self.gating_w.cpu(),
      #     'gating_b':        self.gating_b.cpu(),
      #     'output_w':        self.output_w.cpu(),
      #     'output_b':        self.output_b.cpu(),
      #     'bias':            bias.to(torch.float32).cpu(),
      #     'nonbatched_bias': nonbatched_bias.to(torch.float32).cpu(),
      #     'output':          output.cpu(),
      #   }
      #   print("output to nan")
      #   torch.set_printoptions(profile='full', precision=4, sci_mode=False)
      #   print(q_data[0], m_data[0], sep='\n')
      #   print(self.query_w[0], self.key_w[0], self.value_w[0], sep='\n')
      #   print(self.gating_w[0], self.gating_b[0], self.output_w[0], self.output_b[0], sep='\n')
      #   non_bias = nonbatched_bias.to(torch.float32)
      #   print(bias.to(torch.float32), nonbatched_bias.to(torch.float32), sep='\n')
      #   print(non_bias.numel() == 0, non_bias.numel() != 0, sep='\t')
      #   print_top_n_stack(6)
      #   torch.save(debug_data, "debug_qGating.pt")
      #   sys.exit("output to nan")
      print(f'=============== qGating_kernel_Time: {t2-t1} =================', flush=True)
      return output
      # gate_values = torch.einsum('bqa,hva->bqhv', q_data,self.gating_w) 
      # print(f"============ gate_values.shape: {gate_values.shape}, gate_values_bias.shape: {self.gating_b.shape}")
      # gate_values = gate_values + self.gating_b
      # gate_values = self.sigmoid(gate_values)
      # gate_values = gate_values.permute(0, 2, 1, 3).contiguous() # bhqv
      # print(f"============ weighted_avg.shape: {weighted_avg.shape}, gate_values,shape: {gate_values.shape}")
      # weighted_avg *= gate_values
      # output = torch.einsum('bhqv,hov->bqo', weighted_avg, self.output_w)
      # print(f"============ output.shape: {output.shape}, out_bias.shape: {self.output_b.shape}")
      # output = output + self.output_b
      # t3 = self.read_time()
      # print(f'=============== qGating Time: {t2-t1}, {t3-t2} =================', flush=True)
      # return output.to(torch.float16)

    # elif q_data.dtype == torch.float32:
    #   t1 = self.read_time()
    #   # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data, m_data, self.query_w, self.key_w, self.key_dim)
    #   # weights = quan_attn.quan_qk_softmax(q_data, m_data, self.query_w, self.key_w, logits_bias, self.key_dim) 
    #   v = torch.einsum('bka,hca->bhkc', m_data, self.value_w)
    #   # v = torch.empty(m_data.shape[0], self.value_w.shape[0], m_data.shape[1], self.value_w.shape[1], dtype=torch.float32)
    #   t2 = self.read_time()
    #   print(f'=============== quantized logits finish: {t2-t1} =================', flush=True)
    #   weighted_avg = torch.einsum('bhqk,bhkc->bqhc', weights, v) # attn matrix * value -> res
    
    #   gate_values = torch.einsum('bqc,chv->bqhv', q_data,self.gating_w) + self.gating_b # act( linear(q_data) ) * res -> res_gated
    #   gate_values = self.sigmoid(gate_values)
    #   weighted_avg *= gate_values
    #   # linear(res_gated) -> output
    #   output = torch.einsum('bqhc,hco->bqo', weighted_avg, self.output_w) + self.output_b
    #   return output.to(torch.float16)
    # logits = quan_attn.quan_smooth_attn_per_tensor(q_data, m_data, self.query_w, self.key_w, self.key_dim) + bias
    # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data, m_data, self.query_w, self.key_w, self.key_dim) + bias
    # logits = quan_attn.quan_smooth_attn(q_data, m_data, trans_query_w, trans_key_w, self.key_dim) + bias
    # logits = quan_attn.quan_smooth_attn_trans(q_data, m_data, trans_query_w, trans_key_w, self.key_dim) + bias
    # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data, m_data, self.query_w, self.key_w, self.key_dim) + bias
    # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data, m_data, self.query_w, self.key_w, self.key_dim) + logits_bias
    # logits = quan_attn.quan_smooth_attn_per_tensor_trans(q_data_fp16, m_data_fp16, query_w_fp16, key_w_fp16, self.key_dim) 
    
    # logits = logits.to(torch.float32) + logits_bias
    # logits = logits.clamp(min_fp16, max_fp16).to(torch.float16)
    
    # q = torch.einsum('bqa,hca->bhqc', q_data, self.query_w)
    # k = torch.einsum('bka,hca->bhkc', m_data, self.key_w)
    # logits_ori = torch.einsum('bhqc,bhkc->bhqk', q, k) + logits_bias
    # torch.set_printoptions(profile='full', precision=4,sci_mode=False)
    # print(logits[0], logits_ori[0], sep='\n')
    # torch.set_printoptions(profile='default')
    # sys.exit('over123')
    # torch.set_printoptions(profile="full")
    # print(logits_ori[0][0], logits[0][0], sep='\n\n')
    # logits = quan_attn.quan_smooth_attn_per_tensor_time(q_data, m_data, self.query_w, self.key_w, self.key_dim) + bias
    

    ## ========================== test val ===============================
    # logits_test = quan_attn.quan_smooth_attn_per_tensor_test00(q_data, m_data, self.query_w, self.key_w, self.key_dim)
    # q = torch.einsum('bqa,ahc->bqhc', q_data, self.query_w) * self.key_dim**(-0.5)
    # k = torch.einsum('bka,ahc->bkhc', m_data, self.key_w)
    # logits_ori = torch.einsum('bqhc,bkhc->bhqk', q, k) + bias
    # print(logits_ori[0][0], logits_test[0][0], logits_ori[0][1], logits_test[0][1], sep='\n\n')
    # sys.exit("over check")
    ## ========================== test val over ===============================
    
    # print(f"logits shape: {logits.shape}, nonbatched_bias shape: {nonbatched_bias.shape}")
    # if nonbatched_bias.shape[0] > 0:
    #   logits += torch.unsqueeze(nonbatched_bias, dim=0)
    # weights = self.softmax(logits.to(torch.float32)).to(torch.float16)

    ## ========================== weight attn ===============================
    # v = torch.einsum('bka,ahc->bkhc', m_data, self.value_w) #ori
    # from alphafold_pytorch_jit.quan_utils import quantize_linear_projection_smooth_per_tensor
    
