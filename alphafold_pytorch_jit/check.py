import sys
global_fault = True
import os
import torch
env_check =  'CHECK_ENABLE' in os.environ
def check_enabled():
  return  env_check

def check_tensor(t, name='', fault=global_fault):
  if not check_enabled():
    return False
  nan_num = t.isnan().sum()
  if nan_num > 0:
    print(f'found nan {nan_num} for {name} {t.dtype}', file=sys.stderr)
  inf_num = t.isinf().sum()
  if inf_num > 0:
    print(f'found inf {inf_num} for {name} {t.dtype}', file=sys.stderr)
  max_val = t.max()
  min_val = t.min()
  if max_val > 65504:
    print(f'found max value {max_val} overflow fp16 for {name} {t.dtype}', file=sys.stderr)
  if min_val < -65504:
    print(f'found min value {min_val} overflow fp16 for {name} {t.dtype}', file=sys.stderr)
  is_abnormal = nan_num != 0 or inf_num !=0
  if is_abnormal and fault:
    torch.save(t, 'out.pt')
    jiofeo
  return is_abnormal
def is_all_zero(tensor: torch.Tensor):
    return 0
    return torch.sum((tensor == 0)).item(), tensor.shape