#pragma once
#include "torch_wrapper.h"
template <typename T, bool use_int8 = false>
TensorWrapper _fused_gating_attention_fwd(TensorWrapper q_data,
                                          TensorWrapper m_data,
                                          TensorWrapper bias,
                                          TensorWrapper nonbatched_bias,
                                          TensorWrapper query_w,
                                          TensorWrapper key_w,
                                          TensorWrapper value_w,
                                          TensorWrapper gating_w,
                                          TensorWrapper gating_b,
                                          TensorWrapper output_w,
                                          TensorWrapper output_b,
                                          int key_dim,
                                          int value_dim,
                                          bool do_gating);

template <typename T, typename ACT = T>
TensorWrapper _outer_product_mean_act(TensorWrapper left_act,  // [a,b,c]
                                      TensorWrapper right_act, // [a,d,e]
                                      TensorWrapper mask,      // [a, b, 1]
                                      TensorWrapper mask1,     // [b, d, 1]
                                      TensorWrapper output_w,  // [c,e,f]
                                      TensorWrapper output_b,  // [f]
                                      bool is_distributed);

template <typename T>
void sigmoid(T *v, int64_t len);
template <typename T, bool use_int8 = false>
TensorWrapper _bmm(TensorWrapper a, TensorWrapper b, bool transpose);
template <typename T, bool use_int8 = false>
TensorWrapper _linear_t(TensorWrapper input, TensorWrapper weight, TensorWrapper bias);
template <typename T>
TensorWrapper _transition(TensorWrapper act,
                          TensorWrapper layer_norm_w,
                          TensorWrapper layer_norm_b,
                          TensorWrapper transition1_w,
                          TensorWrapper transition1_b,
                          TensorWrapper transition2_w,
                          TensorWrapper transition2_b);

template <typename T>
std::tuple<TensorWrapper, TensorWrapper> _triangle_update_stage1(TensorWrapper act,
                                                                 TensorWrapper layer_norm_w,
                                                                 TensorWrapper layer_norm_b,
                                                                 TensorWrapper left_proj_w,
                                                                 TensorWrapper left_proj_b,
                                                                 TensorWrapper right_proj_w,
                                                                 TensorWrapper right_proj_b,
                                                                 TensorWrapper left_gate_w,
                                                                 TensorWrapper left_gate_b,
                                                                 TensorWrapper right_gate_w,
                                                                 TensorWrapper right_gate_b,
                                                                 TensorWrapper mask);
template <typename T>
TensorWrapper _layer_norm(TensorWrapper input, TensorWrapper w, TensorWrapper b);

template <typename T>
TensorWrapper _TriangleMultiplication_step2(TensorWrapper input_act,
                                            TensorWrapper left_proj_act,
                                            TensorWrapper right_proj_act,
                                            bool transpose,
                                            TensorWrapper center_layer_norm_w,
                                            TensorWrapper center_layer_norm_b,
                                            TensorWrapper layer_norm_w,
                                            TensorWrapper layer_norm_b,
                                            TensorWrapper gating_linear_w,
                                            TensorWrapper gating_linear_b,
                                            TensorWrapper outer_project_w,
                                            TensorWrapper outer_project_b);
