#include "kernel_s8s8s32/const.h"
#include "kernel_s8s8s32/gemm.h"
#include "kernel_s8s8s32/quan_kernel.h"
#include <algorithm>
#include <arm_sve.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <kblas.h>
#include <limits>
#include <omp.h>
#include <torch/extension.h>
#include <torch/torch.h>

at::Tensor tensor_cvt2fp32_mul_scaler(at::Tensor a, float scale) {
    a = a.contiguous();
    auto a_ptr = a.data_ptr<int32_t>();
    int64_t res_M = a.size(0), res_N = a.size(1);
    auto res = torch::empty({res_M, res_N}, torch::dtype(torch::kFloat32));
    auto res_ptr = res.data_ptr<float>();

    svfloat32_t scales_fp32 = svdup_n_f32(scale);
    for (int64_t i = 0; i < res_M; ++i) {
        for (int64_t j = 0; j < res_N; j += svcntw()) {
            svbool_t pg = svwhilelt_b32(j, res_N);
            svint32_t res_i32 = svld1(pg, a_ptr + i * res_N + j);
            svfloat32_t res_fp32 = svcvt_f32_s32_z(pg, res_i32);
            svfloat32_t dequan_res_fp32 = svmul_f32_z(pg, res_fp32, scales_fp32);
            svst1(pg, res_ptr + i * res_N + j, dequan_res_fp32);
        }
    }
    return res;
}

/*
    per_row
    scale_shape: [rows]
*/
std::pair<at::Tensor, at::Tensor> quantize_per_token_opt(at::Tensor x) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto q_x = at::empty({rows, cols}, x.options().dtype(torch::kInt8));
    auto scales = at::empty({rows}, x.options().dtype(torch::kFloat32));
    scales = scales.contiguous();

    auto data_ptr = x.data_ptr<float>();
    auto q_data_ptr = q_x.data_ptr<int8_t>();
    auto scales_ptr = scales.data_ptr<float>();

    for (int64_t i = 0; i < rows; ++i) {
        float max_val = 0.0f;
        for (int64_t j = 0; j < cols; j += svcntw()) {
            svbool_t pg = svwhilelt_b32(j, cols);
            svfloat32_t vec = svld1(pg, data_ptr + i * cols + j);
            vec = svabs_f32_z(pg, vec);
            float vec_max = svmaxv(svptrue_b32(), vec); // inactive element is zero
            max_val = std::max(max_val, vec_max);
        }

        scales_ptr[i] = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
        svfloat32_t sv_scale = svdup_n_f32(scales_ptr[i]);
        for (int64_t j = 0; j < cols; j += 4 * svcntw()) {
            svbool_t pg1 = svwhilelt_b32(j, cols);
            svbool_t pg2 = svwhilelt_b32(int64_t(j + svcntw()), cols);
            svbool_t pg3 = svwhilelt_b32(int64_t(j + 2 * svcntw()), cols);
            svbool_t pg4 = svwhilelt_b32(int64_t(j + 3 * svcntw()), cols);

            svfloat32_t vec1 = svld1(pg1, data_ptr + i * cols + j);
            svfloat32_t vec2 = svld1(pg2, data_ptr + i * cols + j + svcntw());
            svfloat32_t vec3 = svld1(pg3, data_ptr + i * cols + j + 2 * svcntw());
            svfloat32_t vec4 = svld1(pg4, data_ptr + i * cols + j + 3 * svcntw());

            vec1 = svdiv_f32_z(pg1, vec1, sv_scale);
            vec2 = svdiv_f32_z(pg2, vec2, sv_scale);
            vec3 = svdiv_f32_z(pg3, vec3, sv_scale);
            vec4 = svdiv_f32_z(pg4, vec4, sv_scale);
            // optional round
            // vec1 = svrinta_f32_z(pg1, vec1);
            // vec2 = svrinta_f32_z(pg2, vec2);
            // vec3 = svrinta_f32_z(pg3, vec3);
            // vec4 = svrinta_f32_z(pg4, vec4);

            svint32_t int_vec1 = svcvt_s32_f32_z(pg1, vec1);
            svint32_t int_vec2 = svcvt_s32_f32_z(pg2, vec2);
            svint32_t int_vec3 = svcvt_s32_f32_z(pg3, vec3);
            svint32_t int_vec4 = svcvt_s32_f32_z(pg4, vec4);

            svint8_t res = cvti32toi8(int_vec1, int_vec2, int_vec3, int_vec4);
            svbool_t pg_b = svwhilelt_b8(j, cols);
            svst1_s8(pg_b, q_data_ptr + i * cols + j, res);
        }
    }
    return {q_x, scales};
}

std::pair<at::Tensor, at::Tensor> quantize_per_channel_opt(const at::Tensor &x) {
    std::cerr << "unimplemented quantize_per_channel_opt" << std::endl;
    return {at::Tensor(), at::Tensor()};
    // x = x.contiguous();
    // int64_t rows = x.size(0), cols = x.size(1);
    // auto q_x = at::empty({rows, cols}, x.options().dtype(torch::kInt8));
    // auto scales = at::empty({rows}, x.options().dtype(torch::kFloat32));
    // scales = scales.contiguous();

    // auto data_ptr = x.data_ptr<float>();
    // auto q_data_ptr = q_x.data_ptr<int8_t>();
    // auto scales_ptr = scales.data_ptr<float>();

    // for (int64_t i = 0; i < rows; ++i) {
    //     float max_val = 0.0f;
    //     for (int64_t j = 0; j < cols; j += svcntw()) {
    //         svbool_t pg = svwhilelt_b32(j, cols);
    //         svfloat32_t vec = svld1(pg, data_ptr + i * cols + j);
    //         vec = svabs_f32_m(vec, pg, vec);
    //         float vec_max = svmaxv(svptrue_b32(), vec);     // inactive element is zero
    //         max_val = std::max(max_val, vec_max);
    //     }

    //     scales_ptr[i] = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
    //     svfloat32_t sv_scale = svdup_n_f32(scales_ptr[i]);
    //     for (int64_t j = 0; j < cols; j += 4 * svcntw()) {
    //         svbool_t pg1 = svwhilelt_b32(j, cols);
    //         svbool_t pg2 = svwhilelt_b32(int64_t(j + svcntw()), cols);
    //         svbool_t pg3 = svwhilelt_b32(int64_t(j + 2 * svcntw()), cols);
    //         svbool_t pg4 = svwhilelt_b32(int64_t(j + 3 * svcntw()), cols);

    //         svfloat32_t vec1 = svld1(pg1, data_ptr + i * cols + j);
    //         svfloat32_t vec2 = svld1(pg2, data_ptr + i * cols + j + svcntw());
    //         svfloat32_t vec3 = svld1(pg3, data_ptr + i * cols + j + 2 * svcntw());
    //         svfloat32_t vec4 = svld1(pg4, data_ptr + i * cols + j + 3 * svcntw());

    //         vec1 = svdiv_f32_z(pg1, vec1, sv_scale);
    //         vec2 = svdiv_f32_z(pg2, vec2, sv_scale);
    //         vec3 = svdiv_f32_z(pg3, vec3, sv_scale);
    //         vec4 = svdiv_f32_z(pg4, vec4, sv_scale);
    //         // optional round
    //         // vec1 = svrinta_f32_z(pg1, vec1);
    //         // vec2 = svrinta_f32_z(pg2, vec2);
    //         // vec3 = svrinta_f32_z(pg3, vec3);
    //         // vec4 = svrinta_f32_z(pg4, vec4);

    //         svint32_t int_vec1 =  svcvt_s32_f32_z(pg1, vec1);
    //         svint32_t int_vec2 =  svcvt_s32_f32_z(pg2, vec2);
    //         svint32_t int_vec3 =  svcvt_s32_f32_z(pg3, vec3);
    //         svint32_t int_vec4 =  svcvt_s32_f32_z(pg4, vec4);

    //         svint8_t res = cvti32toi8(int_vec1, int_vec2, int_vec3, int_vec4);
    //         svbool_t pg_b = svwhilelt_b8(j, cols);
    //         svst1_s8(pg_b, q_data_ptr + i * cols + j, res);
    //     }
    // }
    // return {q_x, scales};
}

std::pair<at::Tensor, float> quantize_per_tensor_opt(at::Tensor &x) {
    x = x.contiguous();
    int64_t rows = x.size(0), cols = x.size(1);
    auto q_x = at::empty({rows, cols}, x.options().dtype(torch::kInt8));

    auto data_ptr = x.data_ptr<float>();
    auto q_data_ptr = q_x.data_ptr<int8_t>();

    float max_val = 0.0f;
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; j += svcntw()) {
            svbool_t pg = svwhilelt_b32(j, cols);
            svfloat32_t vec = svld1(pg, data_ptr + i * cols + j);
            vec = svabs_f32_z(pg, vec);
            float vec_max = svmaxv(svptrue_b32(), vec); // inactive element is zero
            max_val = std::max(max_val, vec_max);
        }
    }
    float scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
    svfloat32_t sv_scale = svdup_n_f32(scale);
    for (int64_t i = 0; i < rows; ++i) {
        for (int64_t j = 0; j < cols; j += svcntw()) {
            svbool_t pg1 = svwhilelt_b32(j, cols);
            svbool_t pg2 = svwhilelt_b32(int64_t(j + svcntw()), cols);
            svbool_t pg3 = svwhilelt_b32(int64_t(j + 2 * svcntw()), cols);
            svbool_t pg4 = svwhilelt_b32(int64_t(j + 3 * svcntw()), cols);

            svfloat32_t vec1 = svld1(pg1, data_ptr + i * cols + j);
            svfloat32_t vec2 = svld1(pg2, data_ptr + i * cols + j + svcntw());
            svfloat32_t vec3 = svld1(pg3, data_ptr + i * cols + j + 2 * svcntw());
            svfloat32_t vec4 = svld1(pg4, data_ptr + i * cols + j + 3 * svcntw());

            vec1 = svdiv_f32_z(pg1, vec1, sv_scale);
            vec2 = svdiv_f32_z(pg2, vec2, sv_scale);
            vec3 = svdiv_f32_z(pg3, vec3, sv_scale);
            vec4 = svdiv_f32_z(pg4, vec4, sv_scale);
            // optional round
            vec1 = svrinta_f32_z(pg1, vec1);
            vec2 = svrinta_f32_z(pg2, vec2);
            vec3 = svrinta_f32_z(pg3, vec3);
            vec4 = svrinta_f32_z(pg4, vec4);

            svint32_t int_vec1 = svcvt_s32_f32_z(pg1, vec1);
            svint32_t int_vec2 = svcvt_s32_f32_z(pg2, vec2);
            svint32_t int_vec3 = svcvt_s32_f32_z(pg3, vec3);
            svint32_t int_vec4 = svcvt_s32_f32_z(pg4, vec4);

            svint8_t res = cvti32toi8(int_vec1, int_vec2, int_vec3, int_vec4);
            svbool_t pg_b = svwhilelt_b8(j, cols);
            svst1_s8(pg_b, q_data_ptr + i * cols + j, res);
        }
    }
    return {q_x, scale};
}

