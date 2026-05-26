import torch
import alphafold_pytorch_jit.distributed as dist
import os
import sys
from torch import nn
from torch.nn import functional as F
import numpy as np
import pdb
import time
from alphafold_pytorch_jit.check import check_enabled, is_all_zero


def mask_mean(mask, value, axis=torch.Tensor(), drop_mask_channel=torch.Tensor([False]), eps=torch.Tensor([1e-10])):
  """Masked mean."""
  if drop_mask_channel[0]:
    mask = mask[..., 0]

  mask_shape = mask.shape
  value_shape = value.shape

  assert mask.dim() == value.dim()

  if isinstance(axis, int):
    axis = [axis]
  #elif axis is None:
    #axis = list(range(mask.dim()))
  #assert isinstance(axis, Iterable), ('axis needs to be either an iterable, integer or "None"')

  broadcast_factor = 1.
  for axis_ in axis:
    value_size = value_shape[axis_]
    mask_size = mask_shape[axis_]
    if mask_size == 1: ### [INFO] onnx <torch.Tensor -> bool>: not affect tracing
      broadcast_factor *= value_size
    else:
      if isinstance(mask_size, torch.Tensor) and \
        isinstance(value_size, torch.Tensor):
        assert mask_size.equal(value_size)
      else:
        assert mask_size == value_size
  return (torch.sum(mask * value, dim=int(axis[0])) /
          (torch.sum(mask, dim=int(axis[0])) * broadcast_factor + eps[0]))

def mask_mean_simple(mask, value, axis=None, drop_mask_channel=torch.Tensor([False]), eps=torch.Tensor([1e-10])):
  """Masked mean."""
  if drop_mask_channel[0]:
    mask = mask[..., 0]
  assert mask.dim() == value.dim()
  if isinstance(axis, int):
    axis = [axis]
  broadcast_factor = 1.
  return (torch.sum(mask * value, dim=axis) /
          (torch.sum(mask, dim=axis) * broadcast_factor + eps[0]))


def pseudo_beta_fn_with_masks(aatype, all_atom_positions, all_atom_masks):
  """Create pseudo beta features."""
  ### locate glycine (smallest aa)
  is_gly = (aatype == 7)
  ca_idx = 1
  cb_idx = 3
  # is_gly = (aatype == residue_constants.restype_order['G'])
  # ca_idx = residue_constants.atom_order['CA'] # C-alpha
  # cb_idx = residue_constants.atom_order['CB'] # C-beta
  pseudo_beta = torch.where( # [..., None] == hvec2vvec
      torch.tile(is_gly[..., None], [1] * is_gly.dim() + [3]),
      all_atom_positions[..., ca_idx, :],
      all_atom_positions[..., cb_idx, :])
  pseudo_beta_mask = torch.where(
      is_gly, 
      all_atom_masks[..., ca_idx], 
      all_atom_masks[..., cb_idx])
  pseudo_beta_mask = pseudo_beta_mask.to(torch.float32)
  # pseudo_beta_mask = torch.tensor(
  #   pseudo_beta_mask,
  #   dtype=torch.float32)
  return pseudo_beta, pseudo_beta_mask
    ### Previous return statement returned a value of type Tuple[Tensor, Tensor] but this return statement returns a value of type Tensor

def pseudo_beta_fn_no_masks(aatype, all_atom_positions):
  """Create pseudo beta features."""
  ### locate glycine (smallest aa)
  is_gly = (aatype == 7)
  ca_idx = 1
  cb_idx = 3
  # is_gly = (aatype == residue_constants.restype_order['G'])
  # ca_idx = residue_constants.atom_order['CA'] # C-alpha
  # cb_idx = residue_constants.atom_order['CB'] # C-beta
  pseudo_beta = torch.where( # [..., None] == hvec2vvec
      torch.tile(is_gly[..., None], [1] * is_gly.dim() + [3]),
      all_atom_positions[..., ca_idx, :],
      all_atom_positions[..., cb_idx, :])
 
  return pseudo_beta  


def dgram_from_positions_pth(positions, num_bins:int, min_bin:float, max_bin:float):
  lower_breaks = torch.linspace(min_bin, max_bin, num_bins, dtype=torch.float32)
  lower_breaks = torch.square(lower_breaks)
  upper_breaks = torch.cat([lower_breaks[1:],torch.tensor([1e8],dtype=torch.float32)], dim=-1)
  dist2 = torch.sum(
    torch.square(
      torch.unsqueeze(positions, dim=-2) - torch.unsqueeze(positions, dim=-3)
    ), dim=-1, keepdim=True
  )
  # Cannot input a tensor of dimension other than 0 as a scalar argument
  disk_lower = dist2 > lower_breaks
  disk_upper = dist2 < upper_breaks
  dgram = disk_lower.float()
  dgram *= disk_upper.float()
  return dgram


def dgram_from_positions(positions, num_bins, min_bin, max_bin):
  """Compute distogram from amino acid positions.

  Arguments:
    positions: [N_res, 3] Position coordinates.
    num_bins: The number of bins in the distogram.
    min_bin: The left edge of the first bin.
    max_bin: The left edge of the final bin. The final bin catches
        everything larger than `max_bin`.

  Returns:
    Distogram with the specified number of bins.
  """

  lower_breaks = np.linspace(min_bin, max_bin, num_bins)
  lower_breaks = np.square(lower_breaks)
  upper_breaks = np.concatenate([lower_breaks[1:],
                                  np.array([1e8], dtype=np.float32)], axis=-1)
  dist2 = np.sum(
    np.square(
      np.expand_dims(positions, axis=-2) - np.expand_dims(positions, axis=-3)
    ),
    axis=-1, keepdims=True)

  dgram = ((dist2 > lower_breaks).astype(np.float32) *
           (dist2 < upper_breaks).astype(np.float32))
  return dgram


def create_extra_msa_feature(extra_msa,
                            extra_has_deletion,
                            extra_deletion_value
                            ):
  """Expand extra_msa into 1hot and concat with other extra msa features.

  We do this as late as possible as the one_hot extra msa can be very large.

  Arguments:
    batch: a dictionary with the following keys:
     * 'extra_msa': [N_extra_seq, N_res] MSA that wasn't selected as a cluster
       centre. Note, that this is not one-hot encoded.
     * 'extra_has_deletion': [N_extra_seq, N_res] Whether there is a deletion to
       the left of each position in the extra MSA.
     * 'extra_deletion_value': [N_extra_seq, N_res] The number of deletions to
       the left of each position in the extra MSA.

  Returns:
    Concatenated tensor of extra MSA features.
  """
  # 23 = 20 amino acids + 'X' for unknown + gap + bert mask
  # [INFO] onnx.Concat node 5, dtypes are consistent now!!!
  msa_1hot = F.one_hot(extra_msa.long(), 23) # torch.int64, [5120, 206, 23]
  msa_feat = [msa_1hot.to(torch.float32),
              torch.unsqueeze(extra_has_deletion, dim=-1), # torch.float32 [5120, 206, 1]
              torch.unsqueeze(extra_deletion_value, dim=-1)] # torch.float32 [5120, 206, 1]
  del msa_1hot
  return torch.cat(msa_feat, dim=-1)


class GlobalAttention(nn.Module):
  """Multihead attention."""

  def __init__(self, config, global_config, a_dim, m_dim, output_dim, is_distributed=False):
    super().__init__()
    self.config = config
    self.global_config = global_config
    self.output_dim = output_dim
    # k,v dim
    self.key_dim = self.config.get('key_dim', int(a_dim))
    self.value_dim = self.config.get('value_dim', int(m_dim))
    self.num_head = self.config['num_head']
    self.c_gating = self.config['gating']
    assert self.key_dim % self.num_head == 0
    assert self.value_dim % self.num_head == 0
    self.key_dim = self.key_dim // self.num_head
    self.value_dim = self.value_dim // self.num_head
    # q,k,v weights
    self.query_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.key_dim))
    self.key_w = nn.Parameter(torch.Tensor(m_dim,self.key_dim))
    self.value_w = nn.Parameter(torch.Tensor(m_dim,self.value_dim))
    self.gating_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.value_dim))
    self.gating_b = nn.Parameter(torch.Tensor(self.num_head,self.value_dim))
    self.output_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim, self.output_dim))
    self.output_b = nn.Parameter(torch.Tensor(self.output_dim))
    # softmax & act fn
    self.softmax = nn.Softmax(dim=-1)
    self.sigmoid = nn.Sigmoid()
    self.is_distributed = is_distributed

  @torch.jit.ignore
  def set_trace(self):
    pdb.set_trace()

  def forward(self, q_data, m_data, q_mask,bias):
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
    # get query, key, value
    print(q_mask.shape)
    if q_mask.shape[0] != 1:
      if self.is_distributed:
        q_mask = dist.slice(q_mask)
    q_avg = mask_mean(q_mask, q_data, axis=torch.tensor([1]))

    # # print('------------Global----------------', flush=True)
    # # print(
    # #   q_data.dtype,
    # #   q_avg.dtype ,
    # #   self.query_w.dtype ,
    # #   self.key_w.dtype ,
    # #   self.value_w.dtype ,
    # #   m_data.dtype ,
    # #   q_mask.dtype ,
    # #   self.gating_w.dtype ,
    # #   self.gating_b.dtype,
    # #   self.output_w.dtype,
    # #   self.output_b.dtype,
    # #   flush=True,
    # # )
    # torch.float16 torch.float32 torch.float32 torch.float32 torch.float32 torch.float16 torch.float32 torch.float32 torch.float32 torch.float32 torch.float32
    from kblas_op import global_attention
    res = global_attention(
      q_data,
      q_avg.to(q_data.dtype), 
      self.query_w.to(q_data.dtype), 
      self.key_w.to(q_data.dtype), 
      self.value_w.to(q_data.dtype), 
      m_data, 
      q_mask.to(q_data.dtype), 
      self.gating_w.to(q_data.dtype), 
      self.gating_b.to(q_data.dtype),
      self.output_w.to(q_data.dtype),
      self.output_b.to(q_data.dtype),
      self.key_dim,
      self.c_gating
    )
    if check_enabled() and res.isnan().any():
        print(f'[ERROR] nan found in global attention', flush=True)
        fefaef
    return res
    q = torch.einsum('ba,ahc->bhc', q_avg, self.query_w) * self.key_dim**(-0.5)
    k = torch.einsum('bka,ac->bkc', m_data, self.key_w)
    v = torch.einsum('bka,ac->bkc', m_data, self.value_w)
    # softmax( query * key ) -> attn matrix
    bias = (1e9 * (q_mask[:, None, :, 0] - 1.))
    print('----------------GlobalAttention----------------')
    print(q_data.shape)
    print(q_mask.shape)
    print(q_avg.shape)
    print(self.query_w.shape)
    print(self.key_w.shape)
    print(self.value_w.shape)
    print(m_data.shape)
    print(q_mask.shape)
    print(bias.shape)
    print(self.gating_w.shape)
    print(self.gating_b.shape)
    print(self.output_w.shape)
    print(self.output_b.shape, flush=True)
    1/0
    logits = torch.einsum('bhc,bkc->bhk', q, k) + bias # [TODO] bias -> ensure it is Tensor
    weights = self.softmax(logits)
    # attn matrix * value -> res
    weighted_avg = torch.einsum('bhk,bkc->bhc', weights, v)  
    # act( linear(q_data) ) * res -> res_gated
    if self.c_gating:
      gate_values = torch.einsum('bqc,chv->bqhv', q_data,self.gating_w) + self.gating_b
      gate_values = self.sigmoid(gate_values)
      weighted_avg = weighted_avg[:, None] * gate_values      # linear(res_gated) -> output
      output = torch.einsum('bqhc,hco->bqo', weighted_avg, self.output_w) + self.output_b
      #pdb.set_trace()
    else:
      output = torch.einsum('bqhc,hco->bqo', weighted_avg, self.output_w) + self.output_b
      output = output[:, None]  
    return output


class MSAColumnGlobalAttention(nn.Module):
  """MSA per-column attention"""

  def __init__(self, config, global_config, a_dim, m_dim, output_dim, is_distributed=False):
    super().__init__()
    self.config = config
    self.global_config = global_config
    self.query_norm = nn.LayerNorm(normalized_shape = a_dim,
                                  elementwise_affine=True)
    # a_dim=64, m_dim=64, output_dim=64
    self.attention = GlobalAttention(self.config, self.global_config,a_dim, m_dim, output_dim, is_distributed)
    # output_dim = msa_act.shape
    # a_dim = msa_act.shape 
    # m_dim = msa_act.shape
    c = self.config
    assert c['orientation'] == 'per_column'
    self.is_distributed = is_distributed


  def forward(self,
               msa_act, # [206, 5120, 64]
               msa_mask, # pair representation [206, 5120, 1]
               ):
          
    """Builds MSAColumnAttention module.
    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      is_training: Whether the module is in training mode.
    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m]
    """
    assert msa_act.dim() == 3
    assert msa_mask.dim() == 2
    print(f'Global Column mask all zero: {is_all_zero(msa_mask)}')
    if self.is_distributed:
      # msa_act = dist.all_gather_cat(msa_act, 0)
      msa_act = dist.alltoall(msa_act)
    msa_act = torch.swapaxes(msa_act, -2, -3)
    # if self.is_distributed:
      # msa_act = dist.slice(msa_act)
    # if self.is_distributed:
    #   msa_act = dist.alltoall(msa_act)
    # else:
    #   msa_act = torch.swapaxes(msa_act, -2, -3)
    input_msa_act = msa_act
    msa_mask = torch.swapaxes(msa_mask, -1, -2)
    bias = (1e9 * (msa_mask - 1.))[:, None, None, :]
    if self.is_distributed:
      bias = dist.slice(bias, 0)
    # balance between contribution of msa_act and that of msa_mask
    assert bias.dim() == 4
    msa_act = self.query_norm(msa_act)
    msa_mask = torch.unsqueeze(msa_mask,-1)
    msa_act = self.attention(msa_act, msa_act, msa_mask, bias) # bias [256, 1, 1, 5120]
    if self.is_distributed:
      msa_act += input_msa_act
    msa_act = torch.swapaxes(msa_act, -2, -3)
    return msa_act


class MSAColumnAttention(nn.Module):
  """MSA per-column attention"""

  def __init__(self, config, global_config, a_dim, m_dim, output_dim, is_distributed=False, is_quan=False):
    super().__init__()
    self.is_quan = is_quan
    self.config = config
    self.global_config = global_config
    self.query_norm = nn.LayerNorm(normalized_shape = a_dim,
                                  elementwise_affine=True)
    # attention module params: 
    # ['query_w', # [256, 8, 32]
    # 'key_w',    # [256, 8, 32]
    # 'value_w',  
    # 'gating_w', 
    # 'gating_b', 
    # 'output_w', # [8, 32, 256]
    # 'output_b']
    # a_dim=256, m_dim=256, output_dim=256
    # self.config['gating'] is 1, use GatingAttention
    if self.is_quan:
      from alphafold_pytorch_jit.quan_basics import qGatingAttention
      print("----------------- MSAColumnAttention qGatingAttn init ------------------")
      self.attention = qGatingAttention(self.config, self.global_config,a_dim, m_dim, output_dim) 
    else:
      self.attention = GatingAttention(self.config, self.global_config,a_dim, m_dim, output_dim) # 
    # output_dim = msa_act.shape
    # a_dim = msa_act.shape 
    # m_dim = msa_act.shape
    c = self.config
    assert c['orientation'] == 'per_column'
    self.is_distributed = is_distributed
  
  def _slice_attention(self,q_data,m_data,bias,nonbatched_bias=torch.Tensor()):
    """get same result with sliced input."""
    ### avoiding huge memory cost
    ### threhold is ajustable
    #threhold = 1000
    #if q_data.size()[0] > threhold:
    #  res = torch.ones_like(q_data)
    #  for i in range(q_data.size()[0]):
    #    q_sub_data = q_data[i].unsqueeze(0)
    #    m_sub_data = m_data[i].unsqueeze(0)
    #    #bias_sub = bias[0].unsqueeze(0)
    #    bias_sub = bias[i].unsqueeze(0)
    #    res[i] = self.attention(q_sub_data,m_sub_data,bias_sub,nonbatched_bias)
    #  return res

    ### avoiding huge memory cost
    ### threhold is ajustable
    threhold = 1000
    unit = 1280 # unit is ajustable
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

  def forward(self,
               msa_act, # torch.Tensor [206, 512, 256]
               msa_mask, # pair representation, torch.Tensor [206, 512]
               ):
          
    """Builds MSAColumnAttention module.
    Arguments:
      msa_act: [N_seq, N_res, c_m] MSA representation.
      msa_mask: [N_seq, N_res] mask of non-padded regions.
      is_training: Whether the module is in training mode.
    Returns:
      Update to msa_act, shape [N_seq, N_res, c_m]
    """
    assert msa_act.dim() == 3
    assert msa_mask.dim() == 2
    print(f'Col mask all zero: {is_all_zero(msa_mask)}')
    if self.is_distributed:
      # msa_act = dist.all_gather_cat(msa_act, 0)
      msa_act = dist.alltoall(msa_act)
    msa_act = torch.swapaxes(msa_act, -2, -3)
    # if self.is_distributed:
      # msa_act = dist.slice(msa_act)
    input_msa_act = msa_act
    msa_mask = torch.swapaxes(msa_mask, -1, -2)
    bias = (1e9 * (msa_mask.type(torch.float32) - 1.))[:, None, None, :] # torch.Tensor [206, 1, 1, 512]
    if self.is_distributed:
      bias = dist.slice(bias, 0)
    # balance between contribution of msa_act and that of msa_mask
    assert bias.dim() == 4
    msa_act = self.query_norm(msa_act)
    #msa_act = self._slice_attention(msa_act, msa_act, bias)
    msa_act = self.attention(msa_act, msa_act, bias)
    if self.is_distributed:
      msa_act += input_msa_act
    msa_act = torch.swapaxes(msa_act, -2, -3)
    return msa_act


class MSARowAttentionWithPairBias(nn.Module):

  def __init__(self,config, global_config, a_dim, m_dim, p_dim, is_distributed=False, is_quan=False):
    super().__init__()
    """
    a_dim = msa_act.shape
    m_dim = msa_mask.shape
    p_dim = pair_act.shape
    """
    self.is_quan = is_quan
    self.config = config
    self.global_config = global_config
    self.query_norm = nn.LayerNorm(normalized_shape = a_dim,
                                  elementwise_affine=True)
    self.feat_2d_norm = nn.LayerNorm(normalized_shape = p_dim,
                                  elementwise_affine=True)
    # self.config['gating'] is 1, use GatingAttention
    if self.is_quan:
      from alphafold_pytorch_jit.quan_basics import qGatingAttention 
      print("----------------- MSARowAttentionWithPairBias qGatingAttn init ------------------")
      self.attention = qGatingAttention(self.config, self.global_config,a_dim, m_dim, a_dim)
    else:
      self.attention = GatingAttention(self.config, self.global_config,a_dim, m_dim, a_dim)
    self.feat_2d_weights = nn.Parameter(torch.Tensor(p_dim,self.config['num_head']))
    assert self.config['orientation'] == 'per_row'
    self.is_distributed = is_distributed


  def _slice_attention(self,q_data,m_data,bias,nonbatched_bias):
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
      return res
    else:
      return self.attention(q_data,m_data,bias,nonbatched_bias)


  def forward(self, 
              msa_act,
              msa_mask,
              pair_act,):
    input_msa_act = msa_act 
    assert msa_act.dim() == 3
    assert msa_mask.dim() == 2
    bias = (1e9 * (msa_mask.type(torch.float32) - 1.))[:, None, None, :]
    if self.is_distributed:
      bias = dist.slice(bias, 0)

    print(f'Row mask all zero: {is_all_zero(msa_mask)}')
    msa_act = self.query_norm(msa_act)
    if check_enabled():
      pair_act_inf_num = pair_act.isinf().sum()
      pair_act_nan_num = pair_act.isnan().sum()
      if pair_act_inf_num != 0:
        print(f'[ERROR] inf {pair_act_inf_num} in pair_act', file=sys.stderr)
      if pair_act_nan_num != 0:
        print(f'[ERROR] nan {pair_act_nan_num} in pair_act', file=sys.stderr)
    pair_act = self.feat_2d_norm(pair_act)
    from kblas_op import matmul_tt
    pair_act_re = pair_act.reshape([-1, pair_act.shape[2]])
    if check_enabled():
      if self.feat_2d_weights.isnan().any():
        print('[ERROR] nan found in input of matmul_tt feat_2d_weights', flush=True, file=sys.stderr)
        fefaef
      if pair_act_re.isnan().any():
        print('[ERROR] nan found in input of matmul_tt pair_act_re', flush=True, file=sys.stderr)
        fefaef
      if bias.isnan().any():
        print(f'[ERROR] nan found in bias of MSARow Attention: {bias.dtype}')
        jiofeoi
    nonbatched_bias = matmul_tt(self.feat_2d_weights.to(pair_act_re.dtype), pair_act_re)
    if check_enabled():
      print(self.feat_2d_weights.max(), flush=True, file=sys.stderr)
      print(pair_act_re.max(), flush=True, file=sys.stderr)
      if nonbatched_bias.isnan().any():
        print('[ERROR] nan found in matmul_tt', flush=True, file=sys.stderr)
        fefaef
    print(self.feat_2d_weights.shape, pair_act.shape, nonbatched_bias.shape)
    nonbatched_bias = nonbatched_bias.reshape([self.feat_2d_weights.shape[1], pair_act.shape[0], pair_act.shape[1]])
    if self.is_distributed:
      nonbatched_bias = dist.all_gather_cat(nonbatched_bias, 1)
    # nonbatched_bias = torch.einsum('qkc,ch->hqk', pair_act, self.feat_2d_weights.to(pair_act.dtype))
    msa_act = self._slice_attention(msa_act, msa_act, bias, nonbatched_bias)
    if self.is_distributed:
      msa_act += input_msa_act
    return msa_act

### [done] need rm logic branchs in __init__
# Attention => NoGatingAttention & GatingAttention
# plz track config['gating'] to check which module is needed

class NoGatingAttention(nn.Module):
  """Multihead attention w/o Gating"""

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
    self.query_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.key_dim),requires_grad=False)
    self.key_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.key_dim),requires_grad=False)
    self.value_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.value_dim),requires_grad=False)
    self.output_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim, self.output_dim),requires_grad=False)
    self.output_b = nn.Parameter(torch.Tensor(self.output_dim),requires_grad=False)
    # softmax & act fn
    self.softmax = nn.Softmax(dim=-1)
    self.sigmoid = nn.Sigmoid()


  @torch.jit.ignore
  def print_op(self, k:str, i:torch.Tensor):
    print('  # [DEBUG] %s =' % k, i.shape, i.stride())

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
    # get query, key, value
    st = time.time()
    q = torch.einsum('bqa,ahc->bqhc', q_data, self.query_w.to(q_data.dtype)) * self.key_dim**(-0.5)
    k = torch.einsum('bka,ahc->bkhc', m_data, self.key_w.to(m_data.dtype))
    v = torch.einsum('bka,ahc->bkhc', m_data, self.value_w.to(m_data.dtype))
    # softmax( query * key ) -> attn matrix
    logits = torch.einsum('bqhc,bkhc->bhqk', q, k) + bias
    #if nonbatched_bias is not None:
    if nonbatched_bias.shape[0] > 0:
      logits += torch.unsqueeze(nonbatched_bias, dim=0)
    weights = self.softmax(logits)
    # attn matrix * value -> res
    weighted_avg = torch.einsum('bhqk,bkhc->bqhc', weights, v)
    # linear(res_gated) -> output
    output = torch.einsum('bqhc,hco->bqo', weighted_avg, self.output_w.to(weighted_avg.dtype)) + self.output_b
    ed = time.time()
    print(f'[INFO] no gating: {ed-st}')
    return output


class GatingAttention(nn.Module):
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
    self.query_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.key_dim),requires_grad=False)
    self.key_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.key_dim),requires_grad=False)
    self.value_w = nn.Parameter(torch.Tensor(m_dim,self.num_head,self.value_dim),requires_grad=False)
    self.gating_w = nn.Parameter(torch.Tensor(a_dim,self.num_head,self.value_dim),requires_grad=False)
    self.gating_b = nn.Parameter(torch.Tensor(self.num_head,self.value_dim),requires_grad=False)
    self.output_w = nn.Parameter(torch.Tensor(self.num_head,self.value_dim, self.output_dim),requires_grad=False)
    self.output_b = nn.Parameter(torch.Tensor(self.output_dim),requires_grad=False)
    # softmax & act fn
    self.softmax = nn.Softmax(dim=-1)
    self.sigmoid = nn.Sigmoid()

  
  @torch.jit.ignore
  def read_time(self) -> float:
    return time.time()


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
    # get query, key, value
    st = time.time()
    print(q_data.shape)
    print(m_data.shape)
    print(self.query_w.shape)
    print(self.key_w.shape)
    print(self.value_w.shape)
    print(self.key_dim)

    print(bias.shape)
    print(nonbatched_bias.shape)
    print(self.gating_w.shape)
    print(self.gating_b.shape)
    print(self.output_w.shape)
    print(self.output_b.shape)
    # q_data = q_data.to(torch.float16)
    # m_data = m_data.to(torch.float16)
    # bias = bias.to(torch.float16)
    # nonbatched_bias = nonbatched_bias.to(torch.float16)

    # if q_data.dtype == torch.float16:
    #   self.query_w = self.query_w.to(torch.float16)
    #   self.key_w = self.query_w.to(torch.float16)
    #   self.value_w = self.query_w.to(torch.float16)

    # else:
    #   print(f'=============== {q_data.dtype, self.query_w.dtype}=================', flush=True)
    # print(f"GatingAttn.forward: q_data.shape: {q_data.shape} query_w.shape: {self.query_w.shape} logits shape: {logits.shape}, nonbatched_bias shape: {nonbatched_bias.shape}", flush=True)

    t1 = self.read_time()
    q = torch.einsum('bqa,ahc->bqhc', q_data, self.query_w) * self.key_dim**(-0.5)
    t2 = self.read_time()
    k = torch.einsum('bka,ahc->bkhc', m_data, self.key_w)
    t3 = self.read_time()
    # print('start logits',flush=True)
    # print(q.dtype, k.dtype, flush =True)
    logits = torch.einsum('bqhc,bkhc->bhqk', q, k) + bias
    t4 = self.read_time()
    v = torch.einsum('bka,ahc->bkhc', m_data, self.value_w)
    t5 = self.read_time()
    if nonbatched_bias.shape[0] > 0:
      logits += torch.unsqueeze(nonbatched_bias, dim=0)
    weights = self.softmax(logits)
    # attn matrix * value -> res
    print(f"weight_args: {weights.dtype}, {weights.shape}")
    print(f"v_args: {v.dtype}, {v.shape}")
    weighted_avg = torch.einsum('bhqk,bkhc->bqhc', weights, v)
    print('weighted_avg finish', flush=True)
    # act( linear(q_data) ) * res -> res_gated
    gate_values = torch.einsum('bqc,chv->bqhv', q_data,self.gating_w) + self.gating_b
    print('gate_values einsum finish', flush=True)
    gate_values = self.sigmoid(gate_values)
    weighted_avg *= gate_values
    # linear(res_gated) -> output
    output = torch.einsum('bqhc,hco->bqo', weighted_avg, self.output_w) + self.output_b
    ed = time.time()
    print(f'Gating Attention finish: {ed-st}', flush=True)
    return output

