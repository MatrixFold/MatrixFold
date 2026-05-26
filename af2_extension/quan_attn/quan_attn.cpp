#include <cmath>
#include <cstdint>
#include <iostream>
#include <omp.h>
#include <torch/torch.h>
// #include <kblas.h>
#include "kernel_s8s8s32/utils.h"
#include "quan_utils.h"
#include <algorithm>
#include <arm_sve.h>
#include <limits>

std::pair<std::pair<at::Tensor, at::Tensor>, std::pair<float, float>>
smooth_tensors_opt_find_max(at::Tensor activate, at::Tensor weight) {
    activate = activate.contiguous();
    weight = weight.contiguous();
    auto activate_ptr = activate.data_ptr<float>();
    auto weight_ptr = weight.data_ptr<float>();

    int M = activate.size(0), K = activate.size(1), N = weight.size(1);

    auto smooth_activate =
        at::empty({M, K}, activate.options().dtype(torch::kFloat32));
    auto smooth_weight =
        at::empty({K, N}, weight.options().dtype(torch::kFloat32));
    auto smooth_activate_ptr = smooth_activate.data_ptr<float>();
    auto smooth_weight_ptr = smooth_weight.data_ptr<float>();

    float global_a_max = 0.0f, global_b_max = 0.0f;
    int svl_s = svcntw();
    for (int k = 0; k < K; k += svl_s) {
        svbool_t pg_k = svwhilelt_b32(k, K);
        // A
        svfloat32_t max_M = svdup_n_f32(0.0f);
        for (int i = 0; i < M; i += svl_s) {
            for (int ii = 0; ii < svl_s && i + ii < M; ++ii) {
                svfloat32_t vec = svld1(pg_k, activate_ptr + (i + ii) * K + k);
                vec = svabs_f32_z(pg_k, vec);
                max_M = svmax_f32_z(pg_k, max_M, vec);
            }
        }
        // B
        float *buffer_b_abs_max = new float[16]();
        for (int kk = 0; kk < svl_s && k + kk < K; ++kk) {
            for (int j = 0; j < N; j += svl_s) {
                svbool_t pg_n = svwhilelt_b32(j, N);
                svfloat32_t vec = svld1(pg_n, weight_ptr + (k + kk) * N + j);
                vec = svabs_f32_z(pg_n, vec);
                float vec_max = svmaxv(pg_n, vec);
                buffer_b_abs_max[kk] = std::max(buffer_b_abs_max[kk], vec_max);
            }
        }
        svfloat32_t max_N = svld1(svptrue_b32(), buffer_b_abs_max);
        max_N = svadd_f32_z(svptrue_b32(), max_N, svdup_n_f32(1e-8f));

        svfloat32_t smooth_factor = svdiv_f32_z(pg_k, max_M, max_N);
        smooth_factor = svsqrt_f32_z(pg_k, smooth_factor);
        // smooth A
        for (int i = 0; i < M; i += svl_s) {
            for (int ii = 0; ii < svl_s && i + ii < M; ++ii) {
                svfloat32_t vec = svld1(pg_k, activate_ptr + (i + ii) * K + k);
                vec = svdiv_f32_z(pg_k, vec, smooth_factor);
                svst1(pg_k, smooth_activate_ptr + (i + ii) * K + k, vec);

                vec = svabs_f32_z(pg_k, vec);
                global_a_max = std::max(svmaxv(pg_k, vec), global_a_max);
            }
        }
        // smooth B: use buffer_b_abs_max's space to load smooth_factor from z
        // reg
        svst1(svptrue_b32(), buffer_b_abs_max, smooth_factor);
        for (int kk = 0; kk < svl_s && k + kk < K; ++kk) {
            for (int j = 0; j < N; j += svl_s) {
                svbool_t pg_n = svwhilelt_b32(j, N);
                svfloat32_t vec = svld1(pg_n, weight_ptr + (k + kk) * N + j);
                vec = svmul_f32_z(pg_n, vec, svdup_n_f32(buffer_b_abs_max[kk]));
                svst1(pg_n, smooth_weight_ptr + (k + kk) * N + j, vec);

                vec = svabs_f32_z(pg_n, vec);
                global_b_max = std::max(svmaxv(pg_n, vec), global_b_max);
            }
        }
        delete[] buffer_b_abs_max;
    }

    return {{smooth_activate, smooth_weight}, {global_a_max, global_b_max}};
}
// fp32
/*
    pay attention to weight, you must pass a contiguous weight data
    b[:, 0, :] is not contiguous
    b[:, 0, :].contiguous() will set a new data_ptr and contiguous
*/
std::pair<at::Tensor, at::Tensor> smooth_tensors_opt(at::Tensor activate,
                                                     at::Tensor weight) {
    activate = activate.contiguous();
    weight = weight.contiguous();
    auto activate_ptr = activate.data_ptr<float>();
    auto weight_ptr = weight.data_ptr<float>();

    int M = activate.size(0), K = activate.size(1), N = weight.size(1);

    auto smooth_activate =
        at::empty({M, K}, activate.options().dtype(torch::kFloat32));
    auto smooth_weight =
        at::empty({K, N}, weight.options().dtype(torch::kFloat32));
    auto smooth_activate_ptr = smooth_activate.data_ptr<float>();
    auto smooth_weight_ptr = smooth_weight.data_ptr<float>();

    float global_a_max = 0.0f, global_b_max = 0.0f;
    int svl_s = svcntw();
    for (int k = 0; k < K; k += svl_s) {
        svbool_t pg_k = svwhilelt_b32(k, K);
        // A
        svfloat32_t max_M = svdup_n_f32(0.0f);
        for (int i = 0; i < M; i += svl_s) {
            for (int ii = 0; ii < svl_s && i + ii < M; ++ii) {
                svfloat32_t vec = svld1(pg_k, activate_ptr + (i + ii) * K + k);
                vec = svabs_f32_z(pg_k, vec);
                max_M = svmax_f32_z(pg_k, max_M, vec);
            }
        }
        // B
        float *buffer_b_abs_max = new float[16]();
        for (int kk = 0; kk < svl_s && k + kk < K; ++kk) {
            for (int j = 0; j < N; j += svl_s) {
                svbool_t pg_n = svwhilelt_b32(j, N);
                svfloat32_t vec = svld1(pg_n, weight_ptr + (k + kk) * N + j);
                vec = svabs_f32_z(pg_n, vec);
                float vec_max = svmaxv(pg_n, vec);
                buffer_b_abs_max[kk] = std::max(buffer_b_abs_max[kk], vec_max);
            }
        }
        svfloat32_t max_N = svld1(svptrue_b32(), buffer_b_abs_max);
        max_N = svadd_f32_z(svptrue_b32(), max_N, svdup_n_f32(1e-8f));

        svfloat32_t smooth_factor = svdiv_f32_z(pg_k, max_M, max_N);
        smooth_factor = svsqrt_f32_z(pg_k, smooth_factor);
        // smooth A
        for (int i = 0; i < M; i += svl_s) {
            for (int ii = 0; ii < svl_s && i + ii < M; ++ii) {
                svfloat32_t vec = svld1(pg_k, activate_ptr + (i + ii) * K + k);
                vec = svdiv_f32_z(pg_k, vec, smooth_factor);
                svst1(pg_k, smooth_activate_ptr + (i + ii) * K + k, vec);

                vec = svabs_f32_z(pg_k, vec);
                global_a_max = std::max(svmaxv(pg_k, vec), global_a_max);
            }
        }
        // smooth B: use buffer_b_abs_max's space to load smooth_factor from z
        // reg
        svst1(svptrue_b32(), buffer_b_abs_max, smooth_factor);
        for (int kk = 0; kk < svl_s && k + kk < K; ++kk) {
            for (int j = 0; j < N; j += svl_s) {
                svbool_t pg_n = svwhilelt_b32(j, N);
                svfloat32_t vec = svld1(pg_n, weight_ptr + (k + kk) * N + j);
                vec = svmul_f32_z(pg_n, vec, svdup_n_f32(buffer_b_abs_max[kk]));
                svst1(pg_n, smooth_weight_ptr + (k + kk) * N + j, vec);

                vec = svabs_f32_z(pg_n, vec);
                global_b_max = std::max(svmaxv(pg_n, vec), global_b_max);
            }
        }
        delete[] buffer_b_abs_max;
    }

    return {smooth_activate, smooth_weight};
}

at::Tensor quantize_linear_projection_per_tensor_opt(at::Tensor activate,
                                                     at::Tensor weight,
                                                     float dequan_mul_factor) {
    activate = activate.contiguous();
    weight = weight.contiguous();

    auto a_ptr = activate.data_ptr<float>();
    auto w1_ptr = weight.data_ptr<float>();
    // std::cout << "activate:" << std::endl;
    // print_matrix_2d<float, float>(a_ptr, activate.size(0), activate.size(1),
    // activate.size(1)); std::cout << "weight:" << std::endl;
    // print_matrix_2d<float, float>(w1_ptr, weight.size(0), weight.size(1),
    // weight.size(1));

    std::pair<at::Tensor, at::Tensor> smoothed_res =
        smooth_tensors_opt(activate, weight);
    auto smoothed_x = smoothed_res.first;
    auto smoothed_w = smoothed_res.second;

    auto sa_ptr = smoothed_x.data_ptr<float>();
    auto sw1_ptr = smoothed_w.data_ptr<float>();

    // std::cout << "sactivate:" << std::endl;
    // print_matrix_2d<float, float>(sa_ptr, smoothed_x.size(0),
    // smoothed_x.size(1), smoothed_x.size(1)); std::cout << "sweight:" <<
    // std::endl; print_matrix_2d<float, float>(sw1_ptr, smoothed_w.size(0),
    // smoothed_w.size(1), smoothed_w.size(1));

    auto token_quant = quantize_per_tensor_opt(smoothed_x);
    auto channel_quant = quantize_per_tensor_opt(smoothed_w);

    auto qX = token_quant.first;
    auto scale_X = token_quant.second;
    auto qW = channel_quant.first;
    auto scale_W = channel_quant.second;

    float *alpha_ptr = new float;
    *alpha_ptr = scale_X * scale_W * dequan_mul_factor;

    qX = qX.contiguous();
    qW = qW.contiguous();
    auto x_ptr = qX.data_ptr<int8_t>();
    auto w_ptr = qW.data_ptr<int8_t>();

    int M = qX.size(0), K = qW.size(0), N = qW.size(1);

    // auto output = torch::empty({M, N},
    // torch::dtype(torch::kFloat32)).contiguous(); auto output_ptr =
    // output.data_ptr<float>(); af2_gemm_s8s8s32_alpha(M, N, K, x_ptr, w_ptr,
    // output_ptr, alpha_ptr);

    auto output =
        torch::empty({M, N}, torch::dtype(torch::kInt32)).contiguous();
    auto output_ptr = output.data_ptr<int32_t>();
    int32_t oc_value = 0;
    int32_t *oc = &oc_value;
    // cblas_gemm_s8s8s32(
    //     CblasRowMajor, CblasNoTrans, CblasNoTrans, CblasFixOffset,
    //     M, N, K, 1.0f,
    //     x_ptr, K, 0,
    //     w_ptr, N, 0,
    //     0.0, output_ptr, N, oc
    // );
    auto res = tensor_cvt2fp32_mul_scaler(output, *alpha_ptr);
    delete alpha_ptr;
    return res;
    // return output;
    // return {output, scale_effective};
}
at::Tensor
quantize_linear_projection_no_smooth_trans_per_tensor(at::Tensor activate,
                                                      at::Tensor weight) {
    activate = activate.contiguous();
    weight = weight.contiguous();

    auto token_quant = quantize_per_tensor_opt(activate);
    auto channel_quant = quantize_per_tensor_opt(weight);

    auto qX = token_quant.first;       // 量化后的激活，int8
    auto scale_X = token_quant.second; // 对应的 scale
    auto qW = channel_quant.first;     // 量化后的权重，int8
    auto scale_W = channel_quant.second;

    qX = qX.contiguous();
    qW = qW.contiguous();
    int M = qX.size(0), K = qX.size(1), N = qW.size(0);

    auto output = torch::empty({M, N}, torch::dtype(torch::kInt32));

    auto x_ptr = qX.data_ptr<int8_t>();
    auto w_ptr = qW.data_ptr<int8_t>();
    auto output_ptr = output.data_ptr<int32_t>();
    int32_t oc_value = 0;
    int32_t *oc = &oc_value;
    // std::cout << M << "x" << K << "x" << N << std::endl;
    // cblas_gemm_s8s8s32(
    //     CblasRowMajor, CblasNoTrans, CblasTrans, CblasFixOffset,
    //     M, N, K, 1.0f,
    //     x_ptr, K, 0,
    //     w_ptr, K, 0,
    //     0.0, output_ptr, N, oc
    // );

    auto scale_effective = scale_X * scale_W;

    return tensor_cvt2fp32_mul_scaler(output, scale_effective);
}
at::Tensor quan_smooth_attn_per_tensor(at::Tensor q_data, // bqa
                                       at::Tensor m_data,
                                       at::Tensor linear_q, // ahc
                                       at::Tensor linear_k, // ahc
                                       int key_dim) {
    std::cout << "\t \t quan_smooth_attn_per_tensor\t \t" << std::endl;
    q_data = q_data.contiguous();
    m_data = m_data.contiguous();
    linear_q = linear_q.contiguous();
    linear_k = linear_k.contiguous();
    int batch_size = q_data.size(0), token_size = q_data.size(1),
        hidden_dim = q_data.size(2);                                  // bqa
    int head_dim = linear_q.size(1), channel_size = linear_q.size(2); // ahc
    std::cout << "batch_size:" << batch_size << ", token_size:" << token_size
              << ", hidden_dim:" << hidden_dim << ", head_dim:" << head_dim
              << ", channel_size:" << channel_size << std::endl;
    auto logits = torch::empty({batch_size, head_dim, token_size, token_size},
                               torch::dtype(torch::kFloat32));
    float *logits_ptr = logits.data_ptr<float>();
    int batch_offset = head_dim * token_size * token_size,
        head_offset = token_size * token_size;
    // std::cout << "b1" << std::endl;

    // #pragma omp parallel for
    for (int b = 0; b < batch_size; ++b) {
        for (int h = 0; h < head_dim; ++h) {

            at::Tensor q_data_batch_slice = q_data[b];
            at::Tensor m_data_batch_slice = m_data[b];
            at::Tensor linear_q_head_slice = linear_q.index(
                {at::indexing::Slice(), h, at::indexing::Slice()});
            at::Tensor linear_k_head_slice = linear_k.index(
                {at::indexing::Slice(), h, at::indexing::Slice()});

            at::Tensor q_fp32 = quantize_linear_projection_per_tensor_opt(
                q_data_batch_slice, linear_q_head_slice,
                std::pow(key_dim, -0.5));
            at::Tensor k_fp32 = quantize_linear_projection_per_tensor_opt(
                m_data_batch_slice, linear_k_head_slice, 1.0f);

            auto result_qk =
                quantize_linear_projection_no_smooth_trans_per_tensor(q_fp32,
                                                                      k_fp32);
            logits[b][h] = result_qk;

            // // auto result_qk = quantize_linear_projection_no_smooth(q_fp32,
            // k_fp32.t()); auto result_qk =
            // quantize_linear_projection_no_smooth_trans(q_fp32, k_fp32);
            // // auto result_qk = quantize_linear_projection_opt(q_fp32,
            // k_fp32.t()); auto tmp_qk = result_qk.first; auto scale_qk =
            // result_qk.second;
            // // 将结果恢复为 fp32，并存入 logits 中 logits[b][h] =
            // tmp_qk.to(torch::kFloat32) * scale_qk; auto tmp_qk_ptr =
            // tmp_qk.data_ptr<int32_t>(); auto scale_qk_ptr =
            // scale_qk.data_ptr<float>(); int res_M = tmp_qk.size(0), res_N =
            // tmp_qk.size(1); for(int i = 0; i < res_M; ++i){
            //     for(int j = 0; j < res_N; j += svcntw()){
            //         svbool_t pg = svwhilelt_b32(j, res_N);
            //         svint32_t res_i32 = svld1(pg, tmp_qk_ptr + i * res_N +
            //         j); svfloat32_t res_fp32 = svcvt_f32_s32_z(pg, res_i32);
            //         svfloat32_t scales_fp32 = svld1(pg, scale_qk_ptr + i *
            //         res_N + j); svfloat32_t dequan_res_fp32 = svmul_f32_z(pg,
            //         res_fp32, scales_fp32); svst1(pg, logits_ptr + b *
            //         batch_offset + h * head_offset + i * res_N + j,
            //         dequan_res_fp32);
            //     }
            // }
        }
    }
    return logits;
}
