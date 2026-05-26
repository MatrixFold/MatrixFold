import torch
import torch.distributed as dist
import os
from timeit import default_timer as timer

import torch.distributed


import kblas_op

def omp_all_gather(tensor):
    return kblas_op.all_gather(tensor)


def inherit_slice(src, dst):
    if hasattr(src, 'slice_len'):
        dst.slice_len = src.slice_len
        dst.slice_dim = src.slice_dim

def get_rank():
    if 'RANK' not in os.environ:
        return 0
    return int(os.environ['RANK'])
    # return torch.distributed.get_rank()
def get_world_size():
    if 'WORLD_SIZE' not in os.environ:
        return 1
    return int(os.environ['WORLD_SIZE'])
    # return torch.distributed.get_world_size()

def all_gather_nd(tensor):
    """
    Gathers tensor arrays of different lengths in a list.
    The length dimension is 0. This supports any number of extra dimensions in the tensors.
    All the other dimensions should be equal between the tensors.

    Args:
        tensor (Tensor): Tensor to be broadcast from current process.

    Returns:
        (Tensor): output list of tensors that can be of different sizes
    """
    world_size = get_world_size()
    local_size = torch.tensor(tensor.size(), device=tensor.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_length = max(size[0] for size in all_sizes)

    length_diff = max_length.item() - local_size[0].item()
    if length_diff:
        pad_size = (length_diff, *tensor.size()[1:])
        padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
        tensor = torch.cat((tensor, padding))

    all_tensors_padded = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(all_tensors_padded, tensor)
    all_tensors = []
    for tensor_, size in zip(all_tensors_padded, all_sizes):
        all_tensors.append(tensor_[:size[0]])
    return all_tensors
def all_gather(tensor):
    world_size = get_world_size()
    gather_list = [torch.empty_like(tensor) for _ in range(world_size)]
    dist.all_to_all(gather_list, [tensor], dist.new_group(list(range(world_size))))
    return gather_list

# def all_gather_cat(tensor, dim, no_self = False):

#     st = timer()
#     world_size = get_world_size()
#     if world_size == 1:
#         return tensor
#     rank = get_rank()
#     local_size = torch.tensor(tensor.size(), device=tensor.device)
#     all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
#     dist.all_gather(all_sizes, local_size)

#     max_length = max(size[dim] for size in all_sizes)

#     length_diff = max_length.item() - local_size[dim].item()
#     if length_diff:
#         pad_size = list(local_size)
#         pad_size[dim] = length_diff
#         padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
#         tensor = torch.cat((tensor, padding), dim)

#     all_tensors_padded = [torch.zeros_like(tensor) for _ in range(world_size)]
#     dist.all_gather(all_tensors_padded, tensor)
#     all_tensors = []
#     for tensor_, size in zip(all_tensors_padded, all_sizes):
#         if dim == 0:
#             all_tensors.append(tensor_[:size[dim]])
#         elif dim == 1:
#             all_tensors.append(tensor_[:,:size[dim]])
#         elif dim == 2:
#             all_tensors.append(tensor_[:,:,:size[dim]])
#     ed = timer()
#     print(f'gather: {ed-st}')
#     if no_self:
#         all_tensors.pop(rank)
#     return torch.cat(all_tensors, dim)


def all_gather_cat_async(tensor, dim):
    st = timer()
    world_size = get_world_size()
    if world_size == 1:
        return tensor
    local_size = torch.tensor(tensor.size(), device=tensor.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_length = max(size[dim] for size in all_sizes)

    length_diff = max_length.item() - local_size[dim].item()
    if length_diff:
        pad_size = list(local_size)
        pad_size[dim] = length_diff
        padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
        tensor = torch.cat((tensor, padding), dim)

    all_tensors_padded = [torch.zeros_like(tensor) for _ in range(world_size)]
    work = dist.all_gather(all_tensors_padded, tensor, async_op = True)
    return work, (dim, all_sizes)

def all_gather_cat_async_get(work: torch.distributed.Work, ctxt):
    work.wait()
    dim, all_sizes = ctxt
    all_tensors_padded = work.result()
    all_tensors = []
    for tensor_, size in zip(all_tensors_padded, all_sizes):
        if dim == 0:
            all_tensors.append(tensor_[:size[dim]])
        elif dim == 1:
            all_tensors.append(tensor_[:,:size[dim]])
        elif dim == 2:
            all_tensors.append(tensor_[:,:,:size[dim]])
    return torch.cat(all_tensors, dim)

def all_to_all_single(tensor: torch.Tensor):
    st = timer()
    dim = 1
    world_size = get_world_size()
    rank = get_rank()

    local_size = torch.tensor(tensor.size(), device=tensor.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_length = max(size[dim] for size in all_sizes)

    length_diff = max_length.item() - local_size[dim].item()
    if length_diff:
        pad_size = list(local_size)
        pad_size[dim] = length_diff
        padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
        tensor = torch.cat((tensor, padding), dim)

    dim0_pos = list(range(0, tensor.size(0), (tensor.size(0)+world_size-1)//world_size))
    dim0_pos.append(tensor.size(0))
    dim0_lens = []
    for i in range(world_size):
        dim0_lens.append(dim0_pos[i+1]-dim0_pos[i])
    self_len = dim0_lens[rank] * (world_size-1)
    
    if rank == 0:
        tensor = tensor[dim0_pos[1]:]
    elif rank == world_size - 1:
        tensor = tensor[:dim0_pos[-2]]
    else:
        rank = torch.cat(tensor[:dim0_pos[rank]], tensor[dim0_pos[rank+1]:])
    dim0_lens[rank] = 0


    tensor = tensor.contiguous()
    output_split_sizes = [self_len] * world_size 
    output_split_sizes[rank] = 0


    output_tensor = torch.empty([self_len] + list(tensor.shape[1:]))
    print(tensor.shape, output_tensor.shape, flush=True)
    torch.distributed.all_to_all_single(output_tensor, tensor, output_split_sizes=output_split_sizes, input_split_sizes=dim0_lens)
    output_tensor = output_tensor.reshape([-1, self_len] + list(tensor.shape[1:]))
    # output_tensor = torch.swapaxes(output_tensor, 0, 1)
    output_list = [output_tensor[i,:,:all_sizes[i if i < rank else (i + 1)][dim].item()] for i in range(world_size-1)]
    print(output_list[0].shape)

    # output_tensor = output_tensor.reshape([-1] + list(output_tensor.shape[2:]))
    output_tensor = torch.cat(output_list, 1)
    ed = timer()
    print(f'all_to_all: {ed-st}')
    return output_tensor



    




def slice(tensor, dim=0):
    rank = get_rank()
    world_size = get_world_size()
    if dim == 0:
        tensor_len = tensor.size(0)
        slice_len = (tensor_len + world_size-1) // world_size
        res = tensor[slice_len*rank:min(slice_len*(rank+1),tensor_len)]
        # res.slice_dim = 0
        # res.slice_len = tensor_len
        return res
    elif dim == 1:
        tensor_len = tensor.size(1)
        slice_len = (tensor_len + world_size-1) // world_size
        res = tensor[:,slice_len*rank:min(slice_len*(rank+1),tensor_len)]
        # res.slice_dim = 1
        # res.slice_len = tensor_len
        return res
    else:
        raise NotImplementedError(f"slice dim {dim} not implemented")



def reverse_slice(tensor, dim=0):
    rank = get_rank()
    world_size = get_world_size()
    if dim == 0:
        tensor_len = tensor.size(0)
        slice_len = (tensor_len + world_size-1) // world_size
        res = torch.cat(tensor[:slice_len*rank], tensor[min(slice_len*(rank+1),tensor_len):])
        res.slice_dim = 0
        res.slice_len = tensor_len
        return res
    elif dim == 1:
        tensor_len = tensor.size(1)
        slice_len = (tensor_len + world_size-1) // world_size
        res = torch.cat(tensor[:,:slice_len*rank], tensor[:,min(slice_len*(rank+1),tensor_len):])
        res.slice_dim = 1
        res.slice_len = tensor_len
        return res
    else:
        raise NotImplementedError(f"slice dim {dim} not implemented")


def alltoall(tensor):
    if get_world_size() == 1:
        return tensor
    st = timer()
    res = kblas_op.alltoall(tensor)
    ed = timer()
    print(f'attention alltoall: {ed-st}', flush=True)
    return res


def all_gather_cat_old(tensor, dim):

    st = timer()
    world_size = get_world_size()
    if world_size == 1:
        return tensor
    local_size = torch.tensor(tensor.size(), device=tensor.device)
    all_sizes = [torch.zeros_like(local_size) for _ in range(world_size)]
    dist.all_gather(all_sizes, local_size)

    max_length = max(size[dim] for size in all_sizes)

    length_diff = max_length.item() - local_size[dim].item()
    if length_diff:
        pad_size = list(local_size)
        pad_size[dim] = length_diff
        padding = torch.zeros(pad_size, device=tensor.device, dtype=tensor.dtype)
        tensor = torch.cat((tensor, padding), dim)
    ed = timer()
    print(f'gather_prepare: {ed-st}', flush=True)
    gathered = omp_all_gather(tensor)
    print(f'gathered shape: {gathered.shape}',flush=True)


    # all_tensors_padded = [torch.zeros_like(tensor) for _ in range(world_size)]
    # dist.all_gather(all_tensors_padded, tensor)
    all_tensors = []
    for i, size in enumerate(all_sizes):
        if dim == 0:
            all_tensors.append(gathered[i,:size[dim]])
        elif dim == 1:
            all_tensors.append(gathered[i,:,:size[dim]])
        elif dim == 2:
            all_tensors.append(gathered[i,:,:,:size[dim]])
    ed = timer()
    print(f'gather: {ed-st}')
    res = torch.cat(all_tensors, dim)
    print(f'gather cat shape: {res.shape}, dim: {dim}')
    return res
def all_gather_cat(tensor, dim):
    if get_world_size() == 1:
        return tensor
    st = timer()
    res = kblas_op.all_gather_cat(tensor, dim)
    ed = timer()
    print(f'gather: {ed-st}')
    return res


def is_same_2(tensor):
    return
    gather_res = all_gather_cat(tensor, 0)
    if get_rank() == 0:
        res = torch.equal(tensor, gather_res[gather_res.size(0)//2:])
    else:
        res = torch.equal(tensor, gather_res[:gather_res.size(0)//2])
    if not res:
        joioi