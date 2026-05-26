#include <cstdint>
#include <torch/torch.h>
#include "../timer.h"


at::Tensor quan_gating(at::Tensor q_data, // qc
                       at::Tensor m_data,
                       at::Tensor linear_q, // ck
                       at::Tensor linear_k, // ahc
                       at::Tensor linear_v, at::Tensor gating_w, at::Tensor gating_b, at::Tensor output_w, at::Tensor output_b, at::Tensor bias,
                       at::Tensor nonbatched_bias, int64_t key_dim);
