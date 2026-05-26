import numpy as np
import os
import torch
from itertools import chain

hk2pth_name  = {'scale':'weight', 'weights':'weight', 'offset': 'bias'}
iters_name = {'extra_msa_stack','evoformer_iteration','template_pair_sub_stack'}
shape_changed_name = {'weights'}

root_path = 'weights/extracted/model_1_opt/alphafold/alphafold_iteration/evoformer'

# evoformer_iteration_gating_attn = (
#   f"evoformer_iteration.{i}.{suffix1}.{suffix2}"
#     for i in range(48)
#     for suffix1 in (
#         "triangle_attention_starting_node.attention",
#         "triangle_attention_ending_node.attention",
#         "msa_column_attention.attention",
#         "msa_row_attention_with_pair_bias.attention",
#     )
#     for suffix2 in ("query_w", "key_w")
# )

# extra_evoformer_iteration_gating_attn = (
#   f"extra_msa_stack.{i}.{suffix1}.{suffix2}"
#     for i in range(4)
#     for suffix1 in (
#         "triangle_attention_starting_node.attention",
#         "triangle_attention_ending_node.attention",
#         "msa_row_attention_with_pair_bias.attention",
#     )
#     for suffix2 in ("query_w", "key_w")
# )

# evoformer_iteration_gating_attn = (
#   f"evoformer_iteration/{suffix1}/{suffix2}"
#     for suffix1 in (
#         "triangle_attention_starting_node/attention",
#         "triangle_attention_ending_node/attention",
#         "msa_column_attention/attention",
#         "msa_row_attention_with_pair_bias/attention",
#     )
#     for suffix2 in ("gating_w", "output_w", "query_w", "key_w", "value_w")
# )

# extra_evoformer_iteration_gating_attn = (
#   f"extra_msa_stack/{suffix1}/{suffix2}"
#     for suffix1 in (
#         "triangle_attention_starting_node/attention",
#         "triangle_attention_ending_node/attention",
#         "msa_row_attention_with_pair_bias/attention",
#     )
#     for suffix2 in ("gating_w", "output_w", "query_w", "key_w", "value_w")
# )

template_pair_sub_stack_gating_attn = (
  f"template_embedding/single_template_embedding/template_pair_stack/template_pair_sub_stack/{suffix1}/{suffix2}"
    for suffix1 in (
        "triangle_attention_starting_node/attention",
        "triangle_attention_ending_node/attention"
    )
    for suffix2 in ("gating_w", "output_w", "query_w", "key_w", "value_w")
)


all_gating_attn = tuple(chain(
    # evoformer_iteration_gating_attn,
    # extra_evoformer_iteration_gating_attn,
    template_pair_sub_stack_gating_attn
))

for i in all_gating_attn:
  print(f"i: {i}")

# def permute_attn_data(root_path, if_save=False):
#   assert os.path.isdir(root_path)
#   for parent, _, files in os.walk(root_path):
#     for f in files:
#       if f.endswith('.npy'):
#         fp = os.path.join(parent, f)
#         data=np.load(fp)
#         f_name = f.rstrip('.npy')
#         # switch shape
#         if f_name in shape_changed_name:
#           data = data.swapaxes(-1,-2)
#         subparent = parent[len(root_path)+1:]
#         target_path = os.path.join(subparent,f_name)
#         if target_path in all_gating_attn:
#           # tmp = torch.from_numpy(data).permute(0, 2, 3, 1)
#           lastname = os.path.basename(path)
#           if lastname in ("gating_w", "key_w", "value_w", "query_w"): #ahc->hca
#             tmp = torch.from_numpy(data).permute(0, 2, 3, 1)
#           elif lastname in ("output_w"):  # hco -> hoc
#             tmp = torch.from_numpy(data).permute(0, 1, 3, 2)
#           elif lastname in ("gating_b"):  # bqhv -> bhqv 
#           if if_save:
#             np.save(os.path.join(parent, f) ,tmp.numpy())
#           # print(f"name: {target_path}, ori {data.shape}, permuted {tmp.shape}")
#           print(f"name: {target_path}, ori {data.shape}")
#   return

def permute_attn_data(root_path, if_save=False):
  assert os.path.isdir(root_path)
  for parent, _, files in os.walk(root_path):
    for f in files:
      if f.endswith('.npy'):
        fp = os.path.join(parent, f)
        data=np.load(fp)
        f_name = f.rstrip('.npy')
        # switch shape
        if f_name in shape_changed_name:
          data = data.swapaxes(-1,-2)
        subparent = parent[len(root_path)+1:]
        target_path = os.path.join(subparent,f_name)
        if target_path in all_gating_attn:
          # tmp = torch.from_numpy(data).permute(0, 2, 3, 1)
          lastname = os.path.basename(target_path)
          # print(f"lastname:{lastname}")
          if lastname in ("gating_w", "key_w", "value_w", "query_w"): #ahc->hca
            tmp = torch.from_numpy(data).permute(0, 2, 3, 1)
            print(f"name: {target_path}, ori {data.shape}, permuted {tmp.shape}")
            if if_save:
              np.save(os.path.join(parent, f) ,tmp.numpy())
          elif lastname == "output_w":  # hco -> hoc
            tmp = torch.from_numpy(data).permute(0, 1, 3, 2)
            print(f"name: {target_path}, ori {data.shape}, permuted {tmp.shape}")
            if if_save:
              np.save(os.path.join(parent, f) ,tmp.numpy())

  return

# data = permute_attn_data(root_path)

def load_npy2pth_params(root_path):
  delim = '/'
  assert os.path.isdir(root_path)
  res = {}
  for parent, _, files in os.walk(root_path):
    for f in files:
      if f.endswith('.npy'):
        fp = os.path.join(parent, f)
        data=np.load(fp)
        f_name = f.rstrip('.npy')
        # switch shape
        if f_name in shape_changed_name:
          data = data.swapaxes(-1,-2)
        if f_name in hk2pth_name:
          f_name = hk2pth_name[f_name]
        subparent = parent[len(root_path)+1:]
        jp_flag = 0
        for sub_name in subparent.split(delim):
          # find iterations & change name
          # Before: Iters.Subparent.bias shape(n,x1,x2)
          # After: Iters.1.Subparent.bias shape(x1,x2)
          #        ......
          #        Iters.n.Subparent.bias shape(x1,x2)          
          if sub_name in iters_name:
            jp_flag = 1
            iter_data = torch.from_numpy(data)
            for i in range(data.shape[0]):
              iter_name = subparent.replace(sub_name,sub_name+delim+'{}'.format(i))
              k = os.path.join(iter_name,f_name).replace(delim,'.')
              res[k] = iter_data[i]
              print(f"k: {k}, data shape: {data.shape}")
        if jp_flag:
          continue
        k = os.path.join(subparent,f_name).replace(delim,'.')
        # if subparent.split('/')
        res[k] = torch.from_numpy(data)
  return res

# data = load_npy2pth_params(root_path)
data = permute_attn_data(root_path, if_save=True)

        