#include <cstdint>
#include <torch/torch.h>

at::Tensor quan_smooth_attn_per_tensor(
    at::Tensor q_data,       // bqa
    at::Tensor m_data,
    at::Tensor linear_q,    //ahc
    at::Tensor linear_k,    //ahc
    int key_dim
);

