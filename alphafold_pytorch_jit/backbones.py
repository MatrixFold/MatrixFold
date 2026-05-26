import os
# from memory_profiler import profile

import torch.distributed
import alphafold_pytorch_jit.distributed as dist
import torch
import sys
import time
from torch import nn
from alphafold_pytorch_jit.check import check_tensor, check_enabled, is_all_zero
from alphafold_pytorch_jit.basics import (
  GatingAttention, 
  MSAColumnAttention, 
  MSARowAttentionWithPairBias, 
  MSAColumnGlobalAttention)
from typing import Mapping, Optional
import kblas_op

from alphafold_pytorch_jit.opt_nn import Linear_t

import os
bf16 = (os.environ.get('AF2_BF16') == '1')
use_kblas = (os.environ['USE_BGEMM'] == '1')
def sigmoid(*argv, **kwargs):
  if use_kblas:
    import kblas_op
    # sigmoid = kblas_op.inplace_sigmoid
    return kblas_op.inplace_sigmoid(*argv, **kwargs)
  else:
    # sigmoid = torch.sigmoid
    return torch.sigmoid(*argv, **kwargs)

class Transition(nn.Module):

  def __init__(self,config, global_config, act_dim):
    super().__init__()
    self.config = config
    self.global_config = global_config
    num_intermediate = int(act_dim * self.config['num_intermediate_factor'])
    self.input_layer_norm = nn.LayerNorm(normalized_shape=act_dim,elementwise_affine=True)
    self.transition1 = nn.Linear(act_dim,num_intermediate)
    self.relu = nn.ReLU()
    self.transition2 = nn.Linear(num_intermediate,act_dim)


  def forward(self, act, mask):
    """ Transition adaptor of MSA representation & template matching
    Arguments:
      act: Query tensor batch_size x N_res x N_channel.
      mask: mask tensor batch_size x N_res.
    Returns:
      FP32 Tensor batch_size x N_res x N_channel.
    """
    # act = self.input_layer_norm(act)
    # act = self.transition1(act)
    # act = self.relu(act)
    # act = self.transition2(act)
    # return act
    print("transition act shape: ", act.shape, flush=True)
    act = kblas_op.transition(act, 
      self.input_layer_norm.weight.to(act.dtype), 
      self.input_layer_norm.bias.to(act.dtype), 
      self.transition1.weight.to(act.dtype),
      self.transition1.bias.to(act.dtype),
      self.transition2.weight.to(act.dtype),
      self.transition2.bias.to(act.dtype))
    # return self.transition2(act)
    return act


class OuterProductMean(nn.Module):

  def __init__(self,config, global_config,act_dim,num_output_channel, is_distributed=False):
    super().__init__()    
    """Builds OuterProductMean module.

    Arguments:
      act: MSA representation, shape [N_seq, N_res, c_m].
      mask: MSA mask, shape [N_seq, N_res].
      is_training: Whether the module is in training mode.

    Returns:
      Update to pair representation, shape [N_res, N_res, c_z].
    """
    self.config = config
    self.global_config = global_config
    c = config
    gc = global_config
    self.num_output_channel = num_output_channel
    self.layer_norm_input = nn.LayerNorm(normalized_shape=act_dim,elementwise_affine=True)
    self.left_projection = nn.Linear(act_dim,self.config['num_outer_channel'])
    self.right_projection = nn.Linear(act_dim,self.config['num_outer_channel'])
    self.output_w = nn.Parameter(torch.Tensor(
                              c['num_outer_channel'], c['num_outer_channel'],self.num_output_channel))
    self.output_b = nn.Parameter(torch.Tensor(self.num_output_channel,))
    self.is_disbtributed = is_distributed

  def compute_chunk(self,left_act,right_act):
    left_act = torch.transpose(left_act, 2, 1)
    act = torch.einsum('acb,ade->dceb', left_act, right_act)
    act = torch.einsum('dceb,cef->dbf', act, self.output_w) + self.output_b
    return torch.transpose(act, 1, 0)

    'abc,ade->bdce'
    'bdce,cef->bdf'

  def forward(self, act, mask):
    st = time.time()
    mask = mask[..., None]
    # mask = mask.to(act.dtype)
    check_tensor(mask, "outer product mean mask")
    if self.is_disbtributed and False:
      mask_slice = dist.slice(mask, 1)
    else:
      mask_slice = mask
    print(f'input type: {act.dtype}, {mask.dtype}')
    print("outer product mean act shape: ", act.shape, flush=True)
    act = self.layer_norm_input(act)
    left_act = mask_slice * self.left_projection(act)
    right_act = mask_slice * self.right_projection(act)
    # if self.is_disbtributed:
      # left_act = dist.all_gather_cat(left_act, 1)
    if self.is_disbtributed:
      left_act = dist.slice(left_act, 1)
      mask1 = dist.slice(mask, 1)
    else:
      mask1 = mask
    ed = time.time()
    if check_enabled():
      check_tensor(self.output_w.to(left_act.dtype), "outer product mean output_w")
      check_tensor(self.output_b.to(left_act.dtype), "outer product mean output_b")
    print(f'outer product mean part 1: {ed-st}')
    print(left_act.dtype, act.dtype, mask.dtype, self.output_w.dtype, self.output_b.dtype, '\n')
    if use_kblas:
      from kblas_op import outer_product_mean_act
      print(left_act.shape, right_act.shape)
      st = time.time()
      if left_act.size(0) > 2000:
        act = outer_product_mean_act(left_act, right_act, mask.to(torch.float32), mask1.to(torch.float32), self.output_w.to(torch.float32), self.output_b.to(torch.float32), self.is_disbtributed);
        # act = outer_product_mean_act(left_act.to(torch.float32), right_act.to(torch.float32), mask.to(torch.float32), mask1, self.output_w.to(torch.float32), self.output_b.to(torch.float32), self.is_disbtributed);
        act = act.to(left_act.dtype)
      else:
        act = outer_product_mean_act(left_act, right_act, mask, mask1, self.output_w.to(left_act.dtype), self.output_b.to(left_act.dtype), self.is_disbtributed);
      # act = outer_product_mean_act(left_act.to(torch.float32), right_act.to(torch.float32), mask.to(torch.float32), mask1.to(torch.float32), self.output_w.to(torch.float32), self.output_b.to(torch.float32), self.is_disbtributed);
      ed = time.time()
      print(f'outer product mean core: {ed-st}',flush=True)
      if check_enabled() and act.isnan().any():
        print(f'[ERROR] nan found in outer product', flush=True, file=sys.stderr)
        raise ValueError(f'NaN found in outer product')
      if check_enabled() and act.isinf().any():
        print(f'[WARNING] nan_to_num called for outer product mean')
        act = torch.nan_to_num(act)
      # if self.is_disbtributed:
        # act = dist.all_gather_cat(act, 1)
      return act.to(torch.float16)

    print(left_act.shape, right_act.shape, mask.shape, self.output_w.shape, self.output_b.shape)
    st = time.time()
    act = self.compute_chunk(left_act,right_act)
    ed = time.time()
    print(f'outer product mean part 2: {ed-st}')
    epsilon = 1e-3
    st = time.time()
    norm = torch.einsum('abc,adc->bdc', mask, mask)
    ed = time.time()
    print(f'outer product mean part 3: {ed-st}')
    act /= epsilon + norm
    return act


class TriangleMultiplication(nn.Module):

  def __init__(self,config, global_config, act_dim, is_distributed=False, is_quan=True):
    """Builds TriangleMultiplication module.

    Arguments:
      act: Pair activations, shape [N_res, N_res, c_z]
      mask: Pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.

    Returns:
      Outputs, same shape/type as act.
    """
    super().__init__()
    self.config = config
    self.global_config = global_config
    self.c_equation = self.config['equation']
    self.layer_norm_input = nn.LayerNorm(normalized_shape=act_dim,elementwise_affine=True)
    self.left_projection = Linear_t(act_dim,self.config['num_intermediate_channel'])
    self.right_projection = Linear_t(act_dim,self.config['num_intermediate_channel'])
    self.left_gate = Linear_t(act_dim,self.config['num_intermediate_channel'])
    self.right_gate = Linear_t(act_dim,self.config['num_intermediate_channel'])
    self.center_layer_norm = nn.LayerNorm(normalized_shape=act_dim,elementwise_affine=True)
    self.output_projection = nn.Linear(act_dim,act_dim)
    self.gating_linear = nn.Linear(act_dim,act_dim)
    self.is_distributed = is_distributed
    self.is_quan = is_quan

  def forward(self, act, mask):
    print("triangle mul act shape: ", act.shape)
    print("triangle mul mask shape: ", mask.shape)
    st = time.time()
    # mask = mask[..., None]
    if self.is_distributed:
      if self.c_equation == 'ikc,jkc->ijc':
        mask = dist.slice(mask, 0)
      else:
        mask = dist.slice(mask, 1)
    # if self.is_disbtributed:
      # act = dist.all_gather_cat(act, 1)
    mask = mask[None, ...]
    # mask.unsqueeze_(0)
    _input_act = act
    if self.c_equation == 'kjc,kic->ijc':
      _input_act = _input_act.swapaxes(0, 1)
      _input_act = dist.alltoall(_input_act)
      _input_act = _input_act.swapaxes(0, 1)
    else:
      _input_act = dist.alltoall(_input_act)

    # act = self.layer_norm_input(act)
    # input_act = act # For gate
    # left_proj_act = mask * self.left_projection(act)
    # right_proj_act = mask * self.right_projection(act)
    # print("proj shape: ", left_proj_act.shape, right_proj_act.shape, flush=True)
    # left_gate_act = self.left_gate(act)
    # right_gate_act = self.right_gate(act)
    # left_gate_act = sigmoid(torch.reshape(left_gate_act, [left_gate_act.shape[2], left_gate_act.shape[0], left_gate_act.shape[1]]))
    # right_gate_act = sigmoid(torch.reshape(right_gate_act, [right_gate_act.shape[2], right_gate_act.shape[0], right_gate_act.shape[1]]))
    # left_gate_act = torch.reshape(left_gate_act, [left_gate_act.shape[1], left_gate_act.shape[2], left_gate_act.shape[0]])
    # right_gate_act = torch.reshape(right_gate_act, [right_gate_act.shape[1], right_gate_act.shape[2], right_gate_act.shape[0]])
    # left_proj_act *= (left_gate_act)
    # right_proj_act *= (right_gate_act)
    left_proj_act, right_proj_act = kblas_op.triangle_update_stage1(
      self.layer_norm_input(act),
      self.layer_norm_input.weight.to(act.dtype),
      self.layer_norm_input.bias.to(act.dtype),
      self.left_projection.weight.to(act.dtype),
      self.left_projection.bias.to(act.dtype),
      self.right_projection.weight.to(act.dtype),
      self.right_projection.bias.to(act.dtype),
      self.left_gate.weight.to(act.dtype),
      self.left_gate.bias.to(act.dtype),
      self.right_gate.weight.to(act.dtype),
      self.right_gate.bias.to(act.dtype),
      mask.to(act.dtype)
    )
    ed = time.time()
    print(f'triangle mul part 1: {ed-st}',flush=True)
    if self.is_distributed:
      if self.c_equation == 'ikc,jkc->ijc':
        left_proj_act = dist.all_gather_cat(left_proj_act, 1)
        # right_proj_act = dist.all_gather_cat(right_proj_act, 2)
        # right_proj_act = dist.slice(right_proj_act, 1)
      else:
        # right_proj_act = dist.all_gather_cat(right_proj_act, 2)
        left_proj_act = dist.all_gather_cat(left_proj_act, 2)
    print("proj shape: ", left_proj_act.shape, right_proj_act.shape, flush=True)
    # "Outgoing" edges equation: 'ikc,jkc->ijc'
    # "Incoming" edges equation: 'kjc,kic->ijc'
    # Note on the Suppl. Alg. 11 & 12 notation:
    # For the "outgoing" edges, a = left_proj_act and b = right_proj_act
    # For the "incoming" edges, it's swapped:
    #   b = left_proj_act and a = right_proj_act
    from kblas_op import triangle_multiplication_bmm, TriangleMultiplication_step2
    st = time.time()
    # left_proj_act = left_proj_act.permute(2, 0, 1)
    # right_proj_act = right_proj_act.permute(2, 0, 1)
    use_int8 = (os.environ.get('AF2_INT8') == '1')
    # use_int8 = 0
    if use_int8:
      if self.c_equation == 'ikc,jkc->ijc':
        act = TriangleMultiplication_step2(
          _input_act,
          left_proj_act, 
          right_proj_act,
          False,
          self.center_layer_norm.weight.to(act.dtype),
          self.center_layer_norm.bias.to(act.dtype),
          self.layer_norm_input.weight.to(act.dtype),
          self.layer_norm_input.bias.to(act.dtype),
          self.gating_linear.weight.to(act.dtype),
          self.gating_linear.bias.to(act.dtype),
          self.output_projection.weight.to(act.dtype),
          self.output_projection.bias.to(act.dtype),
        )
        # act = kblas_op.bmm(left_proj_act, right_proj_act, False, use_int8)
        # act = act.permute(1, 2, 0)  # cij->ijc
        # if act.isinf().any():
        #   print('[WARNING]: nan_to_num called',flush=True)
        #   act = torch.nan_to_num(act)
        # act = self.center_layer_norm(act)
        # act = self.output_projection(act)
        # act *= sigmoid(self.gating_linear(self.layer_norm_input(_input_act)))
      elif self.c_equation == 'kjc,kic->ijc':
        act = TriangleMultiplication_step2(
          _input_act,
          left_proj_act, 
          right_proj_act,
          True,
          self.center_layer_norm.weight.to(act.dtype),
          self.center_layer_norm.bias.to(act.dtype),
          self.layer_norm_input.weight.to(act.dtype),
          self.layer_norm_input.bias.to(act.dtype),
          self.gating_linear.weight.to(act.dtype),
          self.gating_linear.bias.to(act.dtype),
          self.output_projection.weight.to(act.dtype),
          self.output_projection.bias.to(act.dtype),
        )
        # act = kblas_op.bmm(left_proj_act, right_proj_act, True, use_int8)
        # act = act.permute(1, 2, 0)
        # if act.isinf().any():
        #   print('[WARNING]: nan_to_num called',flush=True)
        #   act = torch.nan_to_num(act)
        # act = self.center_layer_norm(act)
        # act = self.output_projection(act)
        # act *= sigmoid(self.gating_linear(self.layer_norm_input(_input_act)))
      else:
        print(f"[ERROR] unknwon c_equation in Triangle Mul: {self.c_equation}", flush=True)
        raise ValueError(f"Unknown c_equation in Triangle Mul: {self.c_equation}")
    else:
      if self.c_equation == 'ikc,jkc->ijc':
        act = kblas_op.bmm(left_proj_act, right_proj_act, False, use_int8)
      elif self.c_equation == 'kjc,kic->ijc':
        act = kblas_op.bmm(left_proj_act, right_proj_act, True, use_int8)
      else:
        print(f"[ERROR] unknwon c_equation in Triangle Mul: {self.c_equation}", flush=True)
        raise ValueError(f"Unknown c_equation in Triangle Mul: {self.c_equation}")
      
      act = act.permute(1, 2, 0)  # cij->ijc
      if act.isinf().any():
        print('[WARNING]: nan_to_num called',flush=True)
        act = torch.nan_to_num(act)
      act = self.center_layer_norm(act)
      act = self.output_projection(act)
      act *= sigmoid(self.gating_linear(self.layer_norm_input(_input_act)))
      
    if self.is_distributed:
      act += _input_act
      # if self.c_equation == 'kjc,kic->ijc':
      #   act = dist.all_gather_cat(act, 1)
      #   act = dist.slice(act, 0)
    return act


class TriangleAttention(nn.Module):

  def __init__(self,config, global_config, pa_dim, is_distributed=False, is_quan=False):
    """Builds TriangleAttention module.

    Arguments:
      pair_act: [N_res, N_res, c_z] pair activations tensor
      pair_mask: [N_res, N_res] mask of non-padded regions in the tensor.
      is_training: Whether the module is in training mode.

    Returns:
      Update to pair_act, shape [N_res, N_res, c_z].
    """
    super().__init__()
    self.is_quan = is_quan
    self.c = config
    self.gc = global_config
    self.c_orientation = self.c['orientation']
    assert self.c['orientation'] in ['per_row', 'per_column']
    self.query_norm = nn.LayerNorm(normalized_shape=pa_dim,elementwise_affine=True)
    self.feat_2d_weights = nn.Parameter(torch.Tensor(pa_dim,self.c['num_head']))
    # self.c['gating'] is 1, use GatingAttention
    if self.is_quan:
      from alphafold_pytorch_jit.quan_basics import qGatingAttention 
      print("----------------- TriangleAttention qGatingAttn init ------------------")
      self.attention = qGatingAttention(self.c,self.gc,pa_dim,pa_dim,pa_dim)
    else:
      self.attention = GatingAttention(self.c,self.gc,pa_dim,pa_dim,pa_dim)
    self.is_distributed = is_distributed

  def _slice_attention(self,q_data,m_data,bias,nonbatched_bias=torch.Tensor()):
    """get same result with sliced input."""
    ### avoiding huge memory cost
    ### threhold is ajustable
    threhold = 1000
    unit = 320 # unit is ajustable
    if q_data.size()[0] > threhold:
      res = torch.ones_like(q_data)
      for i in range(q_data.size()[0] // unit):
        q_sub_data = q_data[unit*i:unit*(i+1)]
        m_sub_data = m_data[unit*i:unit*(i+1)]
        bias_sub = bias[0:unit]
        res[unit*i:unit*(i+1)] = self.attention(q_sub_data,m_sub_data,bias_sub,nonbatched_bias)
        #print("slice_attention_wrapper finish exec total {} cycles".format(q_data.size()[0] // unit))
      return res
    else:
      return self.attention(q_data,m_data,bias,nonbatched_bias)

  def forward(self, pair_act, pair_mask):
    assert pair_act.dim() == 3
    assert pair_mask.dim() == 2
    if self.c_orientation == 'per_column':
      if self.is_distributed:
        # pair_act = dist.all_gather_cat(pair_act, 0)
        # pair_act = dist.slice(pair_act, 1)
        # p0 = dist.all_gather_cat(pair_act, 0)
        pair_act = dist.alltoall(pair_act)
        # p0 = dist.slice(p0, 1)
        # print(p0, pair_act, flush=True)
        # if not torch.all(p0 == pair_act):
        #   print(f'[ERROR] pair_act not match in TriangleAttention', file=sys.stderr)
        #   raise ValueError(f'pair_act not match in TriangleAttention')
      pair_act = torch.swapaxes(pair_act, -2, -3)
      pair_mask = torch.swapaxes(pair_mask, -1, -2)
    # else:
    #   if self.is_distributed:
    #     pair_act = dist.slice(pair_act, 0)
    input_pair_act = pair_act
    print(f'Triangle mask all zero: {is_all_zero(pair_mask)}')
    bias = (1e9 * (pair_mask - 1.))[:, None, None, :]
    if self.is_distributed:
      bias = dist.slice(bias, 0)
    assert bias.dim() == 4
    pair_act = self.query_norm(pair_act)
    from kblas_op import matmul_tt
    pair_act_re = pair_act.reshape([-1, pair_act.shape[2]])
    nonbatched_bias = matmul_tt( self.feat_2d_weights.to(pair_act_re.dtype),pair_act_re)
    if check_enabled() and nonbatched_bias.isnan().any():
      import sys
      print(f'check input for matmul_tt: {self.feat_2d_weights.max()} {self.feat_2d_weights.min()}', flush=True,file=sys.stderr)
      print(f'check input for matmul_tt: {self.feat_2d_weights.isinf().sum()} {self.feat_2d_weights.isnan().sum()}', flush=True,file=sys.stderr)
      print(f'check input for matmul_tt: {pair_act_re.max()} {pair_act_re.min()}', flush=True,file=sys.stderr)
      print(f'check input for matmul_tt: {pair_act_re.isinf().sum()} {pair_act_re.isnan().sum()}', flush=True,file=sys.stderr)
      print(f'check output for matmul_tt: {nonbatched_bias.max()} {nonbatched_bias.min()}', flush=True,file=sys.stderr)
      print(f'check output for matmul_tt: {nonbatched_bias.isinf().sum()} {nonbatched_bias.isnan().sum()}', flush=True,file=sys.stderr)
      print('[ERROR] nan found in matmul_tt', flush=True, file=sys.stderr)
      fefaef
    print(self.feat_2d_weights.shape, pair_act.shape, nonbatched_bias.shape)
    nonbatched_bias = nonbatched_bias.reshape([self.feat_2d_weights.shape[1], pair_act.shape[0], pair_act.shape[1]])
    if self.is_distributed:
      nonbatched_bias = dist.all_gather_cat(nonbatched_bias, 1)
    # nonbatched_bias = torch.einsum('qkc,ch->hqk', pair_act, self.feat_2d_weights.to(pair_act.dtype))
    pair_act = self._slice_attention(pair_act,pair_act,bias,nonbatched_bias)
    if self.is_distributed:
      pair_act += input_pair_act
    if self.c_orientation == 'per_column':
      # if self.is_distributed:
      #   pair_act = dist.all_gather_cat(pair_act, 0)
      #   pair_act = dist.slice(pair_act, 1)
      pair_act = dist.alltoall(pair_act)
      pair_act = torch.swapaxes(pair_act, -2, -3)

    return pair_act    



### [done] below: need rm logic branchs in __init__
# EvoformerIteration => ExtraEvoformerIteration & NoExtraEvoformerIteration


class NoExtraEvoformerIteration(nn.Module):
  
  def __init__(self, config, global_config, is_extra_msa,a_dim, m_dim, pa_dim, quan_map: Optional[Mapping] = None):
    super().__init__()
    """Builds EvoformerIteration module.

    Arguments:
      activations: Dictionary containing activations:
        * 'msa': MSA activations, shape [N_seq, N_res, c_m].
        * 'pair': pair activations, shape [N_res, N_res, c_z].
      masks: Dictionary of masks:
        * 'msa': MSA mask, shape [N_seq, N_res].
        * 'pair': pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.
      safe_key: prng.SafeKey encapsulating rng key.

    Returns:
      Outputs, same shape/type as act.
    """
    self.config = config
    self.global_config = global_config
    c = config
    gc = global_config
    self.is_extra_msa = is_extra_msa
    # a_dim = m_dim = 64, pa_dim = 128
    if quan_map:
      self.msa_row_attention_with_pair_bias = MSARowAttentionWithPairBias(c['msa_row_attention_with_pair_bias'],gc,a_dim, m_dim, pa_dim, is_distributed=True, is_quan=quan_map['msa_row_attention_with_pair_bias'])
      self.msa_column_attention = MSAColumnAttention(c['msa_column_attention'],gc,a_dim,a_dim,a_dim, is_distributed=True, is_quan = quan_map['msa_column_attention'])
      self.triangle_attention_starting_node = TriangleAttention(c['triangle_attention_starting_node'], gc,pa_dim, is_distributed=True, is_quan=quan_map['triangle_attention_starting_node'] )
      self.triangle_attention_ending_node = TriangleAttention(c['triangle_attention_ending_node'], gc,pa_dim, is_distributed=True, is_quan=quan_map['triangle_attention_ending_node'])
    else:
      self.msa_row_attention_with_pair_bias = MSARowAttentionWithPairBias(c['msa_row_attention_with_pair_bias'],gc,a_dim, m_dim, pa_dim, is_distributed=True)
      self.msa_column_attention = MSAColumnAttention(c['msa_column_attention'],gc,a_dim,a_dim,a_dim, is_distributed=True) ### this is real annoucement
      self.triangle_attention_starting_node = TriangleAttention(c['triangle_attention_starting_node'], gc,pa_dim, is_distributed=True)
      self.triangle_attention_ending_node = TriangleAttention(c['triangle_attention_ending_node'], gc,pa_dim, is_distributed=True)
      #del self.msa_column_global_attention
    
    self.msa_transition = Transition(c['msa_transition'], gc,a_dim) # a_dim=64
    # a_dim = 64, pa_dim = 128
    self.outer_product_mean = OuterProductMean(c['outer_product_mean'], gc,a_dim,pa_dim, True)
    self.triangle_multiplication_outgoing = TriangleMultiplication(c['triangle_multiplication_outgoing'], gc,pa_dim, True)
    self.triangle_multiplication_incoming = TriangleMultiplication(c['triangle_multiplication_incoming'], gc,pa_dim, True)    
    self.pair_transition = Transition(c['pair_transition'], gc, pa_dim) # pa_dim=128


  def forward(self, msa_act, pair_act, msa_mask, pair_mask):

    if bf16 == True:
      msa_act = msa_act.to(torch.float16)
      pair_act = pair_act.to(torch.float16)
      msa_mask = msa_mask.to(torch.float16)
      pair_mask = pair_mask.to(torch.float16)
    

    #msa_act, pair_act = activations['msa'], activations['pair']
    #msa_mask, pair_mask = masks['msa'], masks['pair']
    check_tensor(msa_act, "no extra evoformer msa_act 0")
    check_tensor(msa_mask, "no extra evoformer msa_mask 0")
    print('msa_act shape 1', msa_act.shape, flush=True)
    # msa_act = msa_act[:len(msa_act)//2]
    # pair_act = pair_act[:,:pair_act.size(1)//2]
    msa_act = self.msa_row_attention_with_pair_bias(msa_act, msa_mask, pair_act=pair_act)
    print('msa_act shape 2', msa_act.shape, flush=True)
    check_tensor(msa_act, "no extra evoformer msa_act 1")
    msa_act = self.msa_column_attention(msa_act,msa_mask)
    check_tensor(msa_act, "no extra evoformer msa_act 2")
    # msa_transition_input.msa_act: torch.Tensor [5120, 206, 64]
    # msa_transition_input.msa_mask: torch.Tensor [5120, 206]
    msa_act = msa_act + self.msa_transition(msa_act,msa_mask)
    check_tensor(msa_act, "no extra evoformer msa_act 3")
    # msa_act [5120, 206, 64]
    # msa_mask [5120, 206]
    # pair_act [206, 206, 128]
    check_tensor(pair_act, "no extra evoformer pair_act input")
    msa_act = dist.all_gather_cat(msa_act, 1)
    out = self.outer_product_mean(msa_act,msa_mask)
    # out = dist.slice(out, 1)
    pair_act = pair_act + out 
    # out = self.outer_product_mean(msa_act,msa_mask)
    # out = dist.slice(out, 1)
    # pair_act = dist.all_gather_cat(pair_act, 1)
    # pair_act += out
    # work, ctxt = dist.all_gather_cat_async(msa_act, 1)
    check_tensor(pair_act, "no extra evoformer pair_act 2")
    print('pair_act shape after msa transition', pair_act.shape, flush=True)
    pair_act = self.triangle_multiplication_outgoing(pair_act,pair_mask)
    print('pair_act shape after triangle mul 1', pair_act.shape, flush=True)
    pair_act = self.triangle_multiplication_incoming(pair_act,pair_mask)
    print('pair_act shape after triangle mul 2', pair_act.shape, flush=True)
    pair_act = self.triangle_attention_starting_node(pair_act,pair_mask)
    print('pair_act shape after triangle attention 1', pair_act.shape, flush=True)
    pair_act = self.triangle_attention_ending_node(pair_act,pair_mask)
    print('pair_act shape after triangle attention 2', pair_act.shape, flush=True)
    # pair_trainsition_input.pair_act: torch.Tensor [206, 206, 128]
    # pair_trainsition_input.pair_mask: torch.Tensor [206, 206]
    pair_act = pair_act + self.pair_transition(pair_act,pair_mask)
    # msa_act = dist.all_gather_cat_async_get(work, ctxt)
    msa_act = dist.slice(msa_act, 0)
    # pair_act = dist.slice(pair_act, 1)
    res = {'msa':msa_act}
    #   if dist.get_world_size() > 1:
    #     torch.distributed.send(pair_act, 1)
    #   # pair_act = dist.slice(pair_act, 1)
    # else:
    #   torch.distributed.recv(pair_act, 0)
    #   # pair_act = dist.slice(pair_act, 1)

    print('pair_act shape after transition', pair_act.shape, flush=True)
    res['pair'] = pair_act
    return res


class ExtraEvoformerIteration(nn.Module):
  
  def __init__(self, config, global_config, is_extra_msa,a_dim, m_dim, pa_dim, quan_map: Optional[Mapping] = None):
    super().__init__()
    """Builds EvoformerIteration module.

    Arguments:
      activations: Dictionary containing activations:
        * 'msa': MSA activations, shape [N_seq, N_res, c_m].
        * 'pair': pair activations, shape [N_res, N_res, c_z].
      masks: Dictionary of masks:
        * 'msa': MSA mask, shape [N_seq, N_res].
        * 'pair': pair mask, shape [N_res, N_res].
      is_training: Whether the module is in training mode.
      safe_key: prng.SafeKey encapsulating rng key.

    Returns:
      Outputs, same shape/type as act.
    """
    self.config = config
    self.global_config = global_config
    c = config
    gc = global_config
    self.is_extra_msa = is_extra_msa
    # a_dim = m_dim = 64, pa_dim = 128
    if quan_map:
      self.msa_row_attention_with_pair_bias = MSARowAttentionWithPairBias(c['msa_row_attention_with_pair_bias'],gc,a_dim, m_dim, pa_dim, is_distributed=True, is_quan=quan_map['msa_row_attention_with_pair_bias'])
      self.triangle_attention_starting_node = TriangleAttention(c['triangle_attention_starting_node'], gc,pa_dim, is_distributed=True, is_quan=quan_map['triangle_attention_starting_node'])
      self.triangle_attention_ending_node = TriangleAttention(c['triangle_attention_ending_node'], gc,pa_dim, is_distributed=True, is_quan=quan_map['triangle_attention_ending_node'])
    else:
      self.msa_row_attention_with_pair_bias = MSARowAttentionWithPairBias(c['msa_row_attention_with_pair_bias'],gc,a_dim, m_dim, pa_dim, is_distributed=True)  
      self.triangle_attention_starting_node = TriangleAttention(c['triangle_attention_starting_node'], gc,pa_dim, is_distributed=True)
      self.triangle_attention_ending_node = TriangleAttention(c['triangle_attention_ending_node'], gc,pa_dim, is_distributed=True)
    ### this is real annoucement
    self.msa_column_global_attention = MSAColumnGlobalAttention(c['msa_column_attention'],gc,a_dim,a_dim,a_dim, is_distributed=True)
    #del self.msa_column_global_attention
    self.msa_transition = Transition(c['msa_transition'], gc,a_dim) # a_dim=64
    # a_dim = 64, pa_dim = 128
    self.outer_product_mean = OuterProductMean(c['outer_product_mean'], gc,a_dim,pa_dim, is_distributed=True)
    self.triangle_multiplication_outgoing = TriangleMultiplication(c['triangle_multiplication_outgoing'], gc,pa_dim, is_distributed=True)
    self.triangle_multiplication_incoming = TriangleMultiplication(c['triangle_multiplication_incoming'], gc,pa_dim, is_distributed=True)
    
    self.pair_transition = Transition(c['pair_transition'], gc, pa_dim) # pa_dim=128


  # @profile
  def forward(self, msa_act, pair_act, msa_mask, pair_mask):
    if bf16:
      msa_act = msa_act.to(torch.float16)
      pair_act = pair_act.to(torch.float16)
      msa_mask = msa_mask.to(torch.float16)
      pair_mask = pair_mask.to(torch.float16)
    msa_act = self.msa_row_attention_with_pair_bias(msa_act, msa_mask, pair_act=pair_act) # [TODO] CPU usage is low here
    msa_act = msa_act.to(torch.float32)
    msa_mask = msa_mask.to(torch.float32)
    msa_act = self.msa_column_global_attention(msa_act,msa_mask)
    if bf16:
      msa_act = msa_act.to(torch.float16)
      msa_mask = msa_mask.to(torch.float16)
    # msa_transition_input.msa_act: torch.Tensor [5120, seq, 64]
    # msa_transition_input.msa_mask: torch.Tensor [5120, seq]
    msa_act += self.msa_transition(msa_act,msa_mask)
    # msa_act [5120, seq, 64]
    # msa_mask [5120, seq]
    # pair_act [seq, seq, 128]
    msa_act = dist.all_gather_cat(msa_act, 1)
    out = self.outer_product_mean(msa_act,msa_mask)
    # out = dist.slice(out, 1)
    pair_act += out
    pair_act = self.triangle_multiplication_outgoing(pair_act,pair_mask)
    pair_act = self.triangle_multiplication_incoming(pair_act,pair_mask)
    pair_act = self.triangle_attention_starting_node(pair_act,pair_mask)
    pair_act = self.triangle_attention_ending_node(pair_act,pair_mask)
    # pair_trainsition_input.pair_act: torch.Tensor [seq, seq, 128]
    # pair_trainsition_input.pair_mask: torch.Tensor [seq, seq]
    pair_act = pair_act + self.pair_transition(pair_act,pair_mask)
    dist.is_same_2(pair_act)
    del pair_mask
    msa_act = dist.slice(msa_act, 0)
    res = {'msa':msa_act}
    res['pair'] = pair_act
    del pair_act
    return res
