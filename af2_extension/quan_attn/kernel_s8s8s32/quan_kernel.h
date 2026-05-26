#pragma once

#include "../../common/sve_blas.h"
#include "../timer.h"
#include "const.h"
#include "utils.h"
#include <arm_sve.h>
#include <cstdint>
// #include "../sme_kernel.h"

inline svint8_t cvti32toi8(svint32_t &a, svint32_t &b, svint32_t &c, svint32_t &d) {
    svint32_t z4 = svuzp1_s32(a, b);
    svint32_t z5 = svuzp1_s32(c, d);
    svint32_t z9 = svuzp2_s32(a, b);
    svint32_t z10 = svuzp2_s32(c, d);

    svint32_t z6 = svuzp1_s32(z4, z5);
    svint32_t z7 = svuzp2_s32(z4, z5);
    svint32_t z11 = svuzp1_s32(z9, z10);
    svint32_t z12 = svuzp2_s32(z9, z10);

    svint16_t z8 = svqxtnb_s32(z6);
    z8 = svqxtnt_s32(z8, z7);
    svint16_t z13 = svqxtnb_s32(z11);
    z13 = svqxtnt_s32(z13, z12);

    svint8_t z14 = svqxtnb_s16(z8);
    z14 = svqxtnt_s16(z14, z13);

    return z14;
}

inline svint8_t cvti16toi8(svint16_t &z0, svint16_t &z1) {
    svint16_t z2 = svuzp1_s16(z0, z1);
    svint16_t z3 = svuzp2_s16(z0, z1);

    svint8_t z4 = svqxtnb_s16(z2);
    z4 = svqxtnt_s16(z4, z3);

    return z4;
}

inline svint8_t cvti32toi8_packed(svint32_t &z0, svint32_t &z1, svint32_t &z2, svint32_t &z3) {

    svint16_t z4 = svqxtnb_s32(z0);
    z4 = svqxtnt_s32(z4, z2);
    svint16_t z5 = svqxtnb_s32(z1);
    z5 = svqxtnt_s32(z5, z3);

    svint8_t z6 = svqxtnb_s16(z4);
    z6 = svqxtnt_s16(z6, z5);
    return z6;
}

inline svint8_t cvti16toi8_packed(svint16_t &z0, svint16_t &z1) {
    // svint16_t z2 = svtrn1_s16(z0, z1);
    // svint16_t z3 = svtrn2_s16(z0, z1);

    svint8_t z4 = svqxtnb_s16(z0);
    z4 = svqxtnt_s16(z4, z1);
    return z4;
}

// std::pair<float, float> smooth_deep(int64_t M, int64_t K, int64_t N, float *activate_ptr, float *weight_ptr, float *smooth_activate_ptr,
//                                     float *smooth_weight_ptr);

void quantize_per_tensor_opt_no_max(float *data_ptr, int8_t *q_data_ptr, int64_t size, float scale);
void quantize_per_tensor_opt_no_max(__fp16 *data_ptr, int8_t *q_data_ptr, int64_t size, __fp16 scale);

template <typename T>
std::pair<T, T> smooth_shallow(int64_t M, int64_t K, int64_t N, T *activate_ptr, T *weight_ptr, T *smooth_activate_ptr, T *smooth_weight_ptr) {

    svbool_t pg = pgall<T>();
    using vec_t = typename sve_vec<T>::type;
    int64_t step = 0;
    if constexpr (sizeof(T) == 4) {
        step = SVL_s;
    } else if constexpr (sizeof(T) == 2) {
        step = SVL_sx2;
    }

    STACK_HEAP_ALLOC(smooth_args, T, K);
    for (int64_t k = 0; k < K; k += step) {
        int64_t i_rand = 0, j_rand = 0;
        vec_t max_M1 = svld1(pg, activate_ptr + i_rand * K + k);
        vec_t max_N1 = svld1(pg, weight_ptr + j_rand * K + k);
        vec_t smooth_factor = svdiv_z(pg, max_M1, max_N1);
        smooth_factor = svabs_z(pg, smooth_factor);
        smooth_factor = svsqrt_z(pg, smooth_factor);
        svst1(pg, smooth_args + k, smooth_factor);
    }
    vec_t a_max_vec = dup_n<T>(0.0f), b_max_vec = dup_n<T>(0.0f);
    int64_t max_idx = std::max(M, N);
    for (int64_t idx = 0; idx < max_idx; ++idx) {
        for (int64_t k = 0; k < K; k += step) {
            vec_t smooth_factor = svld1(pg, smooth_args + k);
            if (idx < M) {
                vec_t vec1 = svld1(pg, activate_ptr + idx * K + k);
                vec1 = svdiv_z(pg, vec1, smooth_factor);
                svst1(pg, smooth_activate_ptr + idx * K + k, vec1);
                vec_t vec11 = svabs_z(pg, vec1);
                a_max_vec = svmax_m(pg, a_max_vec, vec11);
            }
            if (idx < N) {
                vec_t vec1 = svld1(pg, weight_ptr + idx * K + k);
                vec1 = svmul_z(pg, vec1, smooth_factor);
                svst1(pg, smooth_weight_ptr + idx * K + k, vec1);
                vec_t vec11 = svabs_z(pg, vec1);
                b_max_vec = svmax_m(pg, b_max_vec, vec11);
            }
        }
    }

    STACK_HEAP_FREE(smooth_args);
    T global_a_max = svmaxv(pg, a_max_vec), global_b_max = svmaxv(pg, b_max_vec);
    return {global_a_max, global_b_max};
}

template <typename T>
std::pair<T, T> smooth_deep(int64_t M, int64_t K, int64_t N, T *activate_ptr, T *weight_ptr, T *smooth_activate_ptr, T *smooth_weight_ptr) {
    svbool_t pg = pgall<T>();
    using vec_t = typename sve_vec<T>::type;
    int64_t step = 0;
    if constexpr (sizeof(T) == 4) {
        step = SVL_s;
    } else if constexpr (sizeof(T) == 2) {
        step = SVL_sx2;
    }
    if (K % step != 0) {
        std::cout << "Err!!! in step" << std::endl;
    }
    vec_t a_max_vec = dup_n<T>(0.0f), b_max_vec = dup_n<T>(0.0f);
    vec_t max_M1 = dup_n<T>(0.0f), max_N1 = dup_n<T>(0.0f);
    for (int64_t k = 0; k < K; k += step) {
        for (int64_t i = 0; i < M; ++i) {
            vec_t vec1 = svld1(pg, activate_ptr + i * K + k);
            vec1 = svabs_z(pg, vec1);
            max_M1 = svmax_z(pg, max_M1, vec1);
        }
        for (int64_t i = 0; i < N; ++i) {
            vec_t vec1 = svld1(pg, weight_ptr + i * K + k);
            vec1 = svabs_z(pg, vec1);
            max_N1 = svmax_z(pg, max_N1, vec1);
        }
        vec_t smooth_factor1 = svdiv_z(pg, max_M1, max_N1);
        smooth_factor1 = svadd_z(pg, smooth_factor1, dup_n<T>(fp16_eps));
        smooth_factor1 = svsqrt_z(pg, smooth_factor1);
        for (int64_t i = 0; i < M; ++i) {
            vec_t vec1 = svld1(pg, activate_ptr + i * K + k);
            vec1 = svdiv_z(pg, vec1, smooth_factor1);
            svst1(pg, smooth_activate_ptr + i * K + k, vec1);
            vec_t vec11 = svabs_z(pg, vec1);
            a_max_vec = svmax_m(pg, a_max_vec, vec11);
        }
        for (int64_t i = 0; i < N; ++i) {
            vec_t vec1 = svld1(pg, weight_ptr + i * K + k);
            vec1 = svmul_z(pg, vec1, smooth_factor1);
            svst1(pg, smooth_weight_ptr + i * K + k, vec1);
            vec_t vec11 = svabs_z(pg, vec1);
            b_max_vec = svmax_m(pg, a_max_vec, vec11);
        }
    }

    T global_a_max = svmaxv(pg, a_max_vec), global_b_max = svmaxv(pg, b_max_vec);
    return {global_a_max, global_b_max};
}

template <typename T>
float quan_per_tensor(const int64_t M, const int64_t K, const int64_t N, T *activate_ptr, T *weight_ptr, float dequan_mul_factor, int8_t *res_buf) {
    T global_a_max = find_absmax_sve<T>(activate_ptr, M * K), global_b_max = find_absmax_sve<T>(weight_ptr, N * K);
    float scale_X = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
    float scale_W = (1.0f * global_b_max / qmax) ? (1.0f * global_b_max / qmax) : 1.0f;

    STACK_HEAP_ALLOC(qX, int8_t, M *K);
    quantize_per_tensor_opt_no_max(activate_ptr, qX, M * K, static_cast<T>(scale_X));

    STACK_HEAP_ALLOC(qW, int8_t, N *K);
    quantize_per_tensor_opt_no_max(weight_ptr, qW, N * K, static_cast<T>(scale_W));

    float *alpha_ptr = new float;
    *alpha_ptr = scale_X * scale_W * dequan_mul_factor;

    // TIMER_ST()
    float q_scale = 0.0f;
    if constexpr (std::is_same_v<T, float>) {
        af2_gemm_s8s8s8(M, N, K, qX, qW, res_buf, alpha_ptr, q_scale);
    } else if constexpr (std::is_same_v<T, __fp16>) {
        af2_gemm_s8s8s8_fp16(M, N, K, qX, qW, res_buf, alpha_ptr, q_scale);
    }

    STACK_HEAP_FREE(qW);
    STACK_HEAP_FREE(qX);

    delete alpha_ptr;
    return q_scale;
}

// template <typename T>
// float quan_per_tensor_new(const int64_t M, const int64_t K, const int64_t N, T *activate_ptr, T *weight_ptr, float dequan_mul_factor, int8_t
// *res_buf) {
//     T global_a_max = find_absmax_sve<T>(activate_ptr, M * K), global_b_max = find_absmax_sve<T>(weight_ptr, N * K);
//     float scale_X = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
//     float scale_W = (1.0f * global_b_max / qmax) ? (1.0f * global_b_max / qmax) : 1.0f;

//     STACK_HEAP_ALLOC(qX, int8_t, M *K);
//     quantize_per_tensor_opt_no_max(activate_ptr, qX, M * K, static_cast<T>(scale_X));

//     STACK_HEAP_ALLOC(qW, int8_t, N *K);
//     quantize_per_tensor_opt_no_max(weight_ptr, qW, N * K, static_cast<T>(scale_W));

//     float *alpha_ptr = new float;
//     *alpha_ptr = scale_X * scale_W * dequan_mul_factor;

//     float q_scale = sme_kernel_s8s8s8(qX, qW, res_buf, M, N, K, *alpha_ptr);

//     STACK_HEAP_FREE(qW);
//     STACK_HEAP_FREE(qX);

//     delete alpha_ptr;
//     return q_scale;
// }

template <typename T>
float smooth_quan_per_tensor(const int64_t M, const int64_t K, const int64_t N, T *activate_ptr, T *weight_ptr, float dequan_mul_factor,
                             int8_t *res_buf) {
    // TIMER_SETUP()

    // TIMER_ST()
    STACK_HEAP_ALLOC(smooth_activate_ptr, T, M * K);
    STACK_HEAP_ALLOC(smooth_weight_ptr, T, N * K);
    // TIMER_ED()
    // TIMER_LOG("smooth_quan_per_tensor::alloc mem")

    // TIMER_ST()
    // auto max_res = smooth_shallow<T>(M, K, N, activate_ptr, weight_ptr, smooth_activate_ptr, smooth_weight_ptr);
    auto max_res = smooth_deep<T>(M, K, N, activate_ptr, weight_ptr, smooth_activate_ptr, smooth_weight_ptr);
    // auto max_res = smooth_fake<T>(M, K, N, activate_ptr, weight_ptr, smooth_activate_ptr, smooth_weight_ptr);
    T global_a_max = max_res.first, global_b_max = max_res.second;
    // TIMER_ED()
    // TIMER_LOG("smooth_quan_per_tensor::smooth_and_get_max")

    float scale_X = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
    float scale_W = (1.0f * global_b_max / qmax) ? (1.0f * global_b_max / qmax) : 1.0f;

    // TIMER_ST()
    STACK_HEAP_ALLOC(qX, int8_t, M *K);
    quantize_per_tensor_opt_no_max(smooth_activate_ptr, qX, M * K, static_cast<T>(scale_X));
    STACK_HEAP_FREE(smooth_activate_ptr);
    // TIMER_ED()
    // TIMER_LOG("smooth_quan_per_tensor::quan_per_tensor activate")

    // TIMER_ST()
    STACK_HEAP_ALLOC(qW, int8_t, N *K);
    quantize_per_tensor_opt_no_max(smooth_weight_ptr, qW, N * K, static_cast<T>(scale_W));
    STACK_HEAP_FREE(smooth_weight_ptr);
    // TIMER_ED()
    // TIMER_LOG("smooth_quan_per_tensor::quan_per_tensor weight")

    float *alpha_ptr = new float;
    *alpha_ptr = scale_X * scale_W * dequan_mul_factor;

    // TIMER_ST()
    float q_scale = 0.0;
    if constexpr (std::is_same_v<T, float>) {
        af2_gemm_s8s8s8(M, N, K, qX, qW, res_buf, alpha_ptr, q_scale);
    } else if constexpr (std::is_same_v<T, __fp16>) {
        af2_gemm_s8s8s8_fp16(M, N, K, qX, qW, res_buf, alpha_ptr, q_scale);
    }

    // TIMER_ED()
    // TIMER_LOG("smooth_quan_per_tensor::af2_gemm_s8s8s8")

    STACK_HEAP_FREE(qW);
    STACK_HEAP_FREE(qX);

    delete alpha_ptr;
    return q_scale;
}

template <typename T>
void quan_smooth_attn_kernel(T *activate, T *linear_q, T *linear_k, T *qk_fp, int64_t q, int64_t a, int64_t c, int64_t key_dim) {
    // TIMER_SETUP()
    // TIMER_ST()
    int64_t padding_q = GET_PADDINGED(q, SVL_sx2), padding_c = GET_PADDINGED(c, SVL_sx2);

    constexpr int64_t PACKED_ROW = SVL_sx2;
    // TIMER_ST()
    STACK_HEAP_ALLOC(q_i8, int8_t, PACKED_ROW *padding_c);
    STACK_HEAP_ALLOC(k_i8, int8_t, padding_q *padding_c);
    // TIMER_ED()
    // TIMER_LOG("alloc mem")
    float *dequan = new float;

    // float per_tensor_k_scale = smooth_quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
    float per_tensor_k_scale = quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
    for (int64_t i = 0; i < padding_q; i += PACKED_ROW) {
        int64_t m = i + PACKED_ROW <= q ? PACKED_ROW : q % PACKED_ROW;

        // TIMER_ST()
        // float per_tensor_q_scale = smooth_quan_per_tensor<T>(m, a, c, activate + i * a, linear_q, std::pow(key_dim, -0.5), q_i8);
        float per_tensor_q_scale = quan_per_tensor<T>(m, a, c, activate + i * a, linear_q, std::pow(key_dim, -0.5), q_i8);
        // TIMER_ED()
        // TIMER_LOG("smooth per_tensor quan q")

        *dequan = per_tensor_q_scale * per_tensor_k_scale;
        af2_s8s8s32_packed_qk(m, c, q, q_i8, k_i8, qk_fp + i * q, dequan);
    }

    STACK_HEAP_FREE(q_i8);
    STACK_HEAP_FREE(k_i8);
    delete dequan;
}

void sve_softmax(int64_t other_dims, int64_t last_dim, float *ptr, __fp16 *out);

// void sve_softmax(int64_t other_dims, int64_t last_dim, float *ptr, float *out);

// void sve_softmax_pack(int64_t m, int64_t n, float32_t* src, __fp16 *out) {

// }

template <typename T>
void qk_softmax_kernel(T *activate, T *linear_q, T *linear_k, T *qk_fp, float *bias, int64_t q, int64_t a, int64_t c, int64_t key_dim) {
    // TIMER_SETUP()
    // TIMER_ST()
    int64_t padding_q = GET_PADDINGED(q, SVL_sx2), padding_c = GET_PADDINGED(c, SVL_sx2);

    constexpr int64_t PACKED_ROW = SVL_sx2;
    // TIMER_ST()
    STACK_HEAP_ALLOC(q_i8, int8_t, PACKED_ROW *padding_c);
    STACK_HEAP_ALLOC(k_i8, int8_t, padding_q *padding_c);
    // TIMER_ED()
    // TIMER_LOG("alloc mem")
    float *dequan = new float;
    STACK_HEAP_ALLOC(qk_fp32, float32_t, q * q);

    // float per_tensor_k_scale = smooth_quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
    float per_tensor_k_scale = quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
    for (int64_t i = 0; i < padding_q; i += PACKED_ROW) {
        int64_t m = i + PACKED_ROW <= q ? PACKED_ROW : q % PACKED_ROW;

        // TIMER_ST()
        // float per_tensor_q_scale = smooth_quan_per_tensor<T>(m, a, c, activate + i * a, linear_q, std::pow(key_dim, -0.5), q_i8);
        float per_tensor_q_scale = quan_per_tensor<T>(m, a, c, activate + i * a, linear_q, std::pow(key_dim, -0.5), q_i8);
        // TIMER_ED()
        // TIMER_LOG("smooth per_tensor quan q")

        *dequan = per_tensor_q_scale * per_tensor_k_scale;
        // af2_s8s8s32_packed_qk_bias_fp32(m, c, q, q_i8, k_i8, qk_fp + i * q, dequan, bias + i * q);
        af2_s8s8s32_packed_qk_bias_fp32(m, c, q, q_i8, k_i8, qk_fp32, dequan, bias + i * q);
        sve_softmax(m, q, qk_fp32, qk_fp + i * q);
    }

    STACK_HEAP_FREE(qk_fp32);
    STACK_HEAP_FREE(q_i8);
    STACK_HEAP_FREE(k_i8);
    delete dequan;
}

// template <typename T>
// void qk_softmax_kernel(T *activate, T *linear_q, T *linear_k, T *qk_fp, float *bias, int64_t q, int64_t a, int64_t c, int64_t key_dim) {
//     int64_t padding_q = GET_PADDINGED(q, SVL_sx2), padding_c = GET_PADDINGED(c, SVL_sx2);
//     STACK_HEAP_ALLOC(q_i8, int8_t, padding_q *padding_c);
//     STACK_HEAP_ALLOC(k_i8, int8_t, padding_q *padding_c);

//     float per_tensor_k_scale = quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
//     float per_tensor_q_scale = quan_per_tensor<T>(q, a, c, activate, linear_q, std::pow(key_dim, -0.5), q_i8);

//     float *dequan = new float;
//     *dequan = per_tensor_q_scale * per_tensor_k_scale;
//     STACK_HEAP_ALLOC(qk_fp32, float32_t, q * q);
//     af2_s8s8s32_packed_qk(q, c, q, q_i8, k_i8, qk_fp32, dequan);
//     sve_softmax(q, q, qk_fp32, qk_fp);

//     STACK_HEAP_FREE(q_i8);
//     STACK_HEAP_FREE(k_i8);
//     STACK_HEAP_FREE(qk_fp32);
//     delete dequan;
// }

template <typename T>
void quan_smooth_attn_kernel_full(T *activate, T *linear_q, T *linear_k, T *qk_fp, int64_t q, int64_t a, int64_t c, int64_t key_dim) {
    // TIMER_SETUP()
    // TIMER_ST()
    int64_t padding_q = GET_PADDINGED(q, SVL_sx2), padding_c = GET_PADDINGED(c, SVL_sx2);

    // TIMER_ST()
    STACK_HEAP_ALLOC(q_i8, int8_t, padding_q *padding_c);
    STACK_HEAP_ALLOC(k_i8, int8_t, padding_q *padding_c);
    // TIMER_ED()
    // TIMER_LOG("alloc mem")

    // TIMER_ST()
    float per_tensor_q_scale = smooth_quan_per_tensor<T>(q, a, c, activate, linear_q, std::pow(key_dim, -0.5), q_i8);
    // TIMER_ED()
    // TIMER_LOG("smooth per_tensor quan q")

    // TIMER_ST()
    float per_tensor_k_scale = smooth_quan_per_tensor<T>(q, a, c, activate, linear_k, 1.0f, k_i8);
    // TIMER_ED()
    // TIMER_LOG("smooth per_tensor quan k")

    // TIMER_ST()
    float *dequan = new float;
    *dequan = per_tensor_q_scale * per_tensor_k_scale;
    af2_s8s8s32_packed_qk(q, c, q, q_i8, k_i8, qk_fp, dequan);
    // TIMER_ED()
    // TIMER_LOG("af2_s8s8s32_packed_qk")

    STACK_HEAP_FREE(q_i8);
    STACK_HEAP_FREE(k_i8);
    delete dequan;
}
