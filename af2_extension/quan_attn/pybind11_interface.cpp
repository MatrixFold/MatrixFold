#include <torch/torch.h>
#include <torch/extension.h>

#include "quan_attn.h"
#include "quan_attn_trans.h"

PYBIND11_MODULE(quan_attn, m) {    
    /* ======================== quan_attn ======================== */
    // m.def("quan_smooth_attn_per_tensor", &quan_smooth_attn_per_tensor, "quan_smooth_attn_per_tensor");
    
    // /* ======================== quan_attn_trans ======================== */
    // m.def("quan_smooth_attn_trans", &quan_smooth_attn_trans, "quan_smooth_attn_trans");
    // m.def("quan_smooth_attn_per_tensor_trans", &quan_smooth_attn_per_tensor_trans, "quan_smooth_attn_per_tensor_trans");
    // m.def("quan_smooth_attn_per_tensor_trans_simple", &quan_smooth_attn_per_tensor_trans_simple, "quan_smooth_attn_per_tensor_trans_simple");
    // // m.def("quan_smooth_attn_per_tensor_trans_simple", &quan_smooth_attn_per_tensor_trans_simple, "quan_smooth_attn_per_tensor_trans_simple");
    // m.def("quan_qk_softmax", &quan_qk_softmax, "quan_qk_softmax");
    m.def("quan_gating", &quan_gating, "quan_gating");
    // m.def("quan_logits", &quan_logits, "quan_logits");
}