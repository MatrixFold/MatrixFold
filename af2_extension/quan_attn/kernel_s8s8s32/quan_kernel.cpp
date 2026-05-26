#include <arm_sve.h>
#include <cmath>
#include <cstdint>

#include "const.h"
#include "gemm.h"
#include "quan_kernel.h"
#include "utils.h"
/*
    non-mem-alloc
*/

void quantize_per_tensor_opt_no_max(float *data_ptr, int8_t *q_data_ptr, int64_t size, float scale) {
    svfloat32_t sv_scale = svdup_f32(scale);
    for (int64_t i = 0; i < size; i += SVL_sx4) {
        svbool_t pg1 = svwhilelt_b32(i, size);
        svbool_t pg2 = svwhilelt_b32(i + SVL_s, size);
        svbool_t pg3 = svwhilelt_b32(i + SVL_sx2, size);
        svbool_t pg4 = svwhilelt_b32(i + SVL_sx3, size);

        svfloat32_t vec1 = svld1(pg1, data_ptr + i);
        svfloat32_t vec2 = svld1(pg2, data_ptr + i + SVL_s);
        svfloat32_t vec3 = svld1(pg3, data_ptr + i + SVL_sx2);
        svfloat32_t vec4 = svld1(pg4, data_ptr + i + SVL_sx3);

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
        svbool_t pg_b = svwhilelt_b8(i, size);
        svst1_s8(pg_b, q_data_ptr + i, res);
    }
    return;
}

void quantize_per_tensor_opt_no_max(__fp16 *data_ptr, int8_t *q_data_ptr, int64_t size, __fp16 scale) {
    svfloat16_t sv_scale = svdup_f16(scale);
    for (int64_t i = 0; i < size; i += SVL_sx4) {
        svbool_t pg1 = svwhilelt_b16(i, size);
        svbool_t pg2 = svwhilelt_b16(i + SVL_sx2, size);
        svfloat16_t vec1 = svld1(pg1, data_ptr + i);
        svfloat16_t vec2 = svld1(pg2, data_ptr + i + SVL_sx2);
        vec1 = svdiv_z(pg1, vec1, sv_scale);
        vec2 = svdiv_z(pg2, vec2, sv_scale);
        // optional round
        // vec1 = svrinta_z(pg1, vec1);
        // vec2 = svrinta_z(pg2, vec2);
        svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
        svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);
        svint8_t res = cvti16toi8(int_vec1, int_vec2);
        svbool_t pg_b = svwhilelt_b8(i, size);
        svst1_s8(pg_b, q_data_ptr + i, res);
    }
    return;
}

// std::pair<float, float> smooth_deep(int64_t M, int64_t K, int64_t N, float *activate_ptr, float *weight_ptr, float *smooth_activate_ptr,
//                                     float *smooth_weight_ptr) {
//     TIMER_SETUP()
//     TIMER_ST()
//     svfloat32_t a_max_vec = svdup_n_f32(0.0f), b_max_vec = svdup_n_f32(0.0f);
//     constexpr int64_t max_stride = SVL_sx4;
//     for (int64_t k = 0; k < K; k += max_stride) {
//         svbool_t pg_k1 = svwhilelt_b32(k, K);
//         svbool_t pg_k2 = svwhilelt_b32(k + SVL_s, K);
//         svbool_t pg_k3 = svwhilelt_b32(k + SVL_sx2, K);
//         svbool_t pg_k4 = svwhilelt_b32(k + SVL_sx3, K);
//         // A
//         svfloat32_t max_M1 = svdup_n_f32(0.0f);
//         svfloat32_t max_M2 = svdup_n_f32(0.0f);
//         svfloat32_t max_M3 = svdup_n_f32(0.0f);
//         svfloat32_t max_M4 = svdup_n_f32(0.0f);

//         for (int64_t i = 0; i < M; ++i) {

//             svfloat32_t vec1 = svld1(pg_k1, activate_ptr + i * K + k);
//             svfloat32_t vec2 = svld1(pg_k2, activate_ptr + i * K + k + SVL_s);
//             svfloat32_t vec3 = svld1(pg_k3, activate_ptr + i * K + k + SVL_sx2);
//             svfloat32_t vec4 = svld1(pg_k4, activate_ptr + i * K + k + SVL_sx3);

//             vec1 = svabs_f32_z(pg_k1, vec1);
//             vec2 = svabs_f32_z(pg_k2, vec2);
//             vec3 = svabs_f32_z(pg_k3, vec3);
//             vec4 = svabs_f32_z(pg_k4, vec4);

//             max_M1 = svmax_f32_z(pg_k1, max_M1, vec1);
//             max_M2 = svmax_f32_z(pg_k2, max_M2, vec2);
//             max_M3 = svmax_f32_z(pg_k3, max_M3, vec3);
//             max_M4 = svmax_f32_z(pg_k4, max_M4, vec4);
//         }

//         // B
//         svfloat32_t max_N1 = svdup_n_f32(0.0f);
//         svfloat32_t max_N2 = svdup_n_f32(0.0f);
//         svfloat32_t max_N3 = svdup_n_f32(0.0f);
//         svfloat32_t max_N4 = svdup_n_f32(0.0f);
//         for (int64_t j = 0; j < N; ++j) {
//             svfloat32_t vec1 = svld1(pg_k1, weight_ptr + j * K + k);
//             svfloat32_t vec2 = svld1(pg_k2, weight_ptr + j * K + k + SVL_s);
//             svfloat32_t vec3 = svld1(pg_k3, weight_ptr + j * K + k + SVL_sx2);
//             svfloat32_t vec4 = svld1(pg_k4, weight_ptr + j * K + k + SVL_sx3);
//             vec1 = svabs_f32_z(pg_k1, vec1);
//             vec2 = svabs_f32_z(pg_k2, vec2);
//             vec3 = svabs_f32_z(pg_k3, vec3);
//             vec4 = svabs_f32_z(pg_k4, vec4);
//             max_N1 = svmax_f32_z(pg_k1, max_N1, vec1);
//             max_N2 = svmax_f32_z(pg_k2, max_N2, vec2);
//             max_N3 = svmax_f32_z(pg_k3, max_N3, vec3);
//             max_N4 = svmax_f32_z(pg_k4, max_N4, vec4);
//         }

//         max_N1 = svadd_f32_z(svptrue_b32(), max_N1, svdup_n_f32(1e-8f));
//         max_N2 = svadd_f32_z(svptrue_b32(), max_N2, svdup_n_f32(1e-8f));
//         max_N3 = svadd_f32_z(svptrue_b32(), max_N3, svdup_n_f32(1e-8f));
//         max_N4 = svadd_f32_z(svptrue_b32(), max_N4, svdup_n_f32(1e-8f));

//         svfloat32_t smooth_factor1 = svdiv_f32_z(pg_k1, max_M1, max_N1);
//         svfloat32_t smooth_factor2 = svdiv_f32_z(pg_k2, max_M2, max_N2);
//         svfloat32_t smooth_factor3 = svdiv_f32_z(pg_k3, max_M3, max_N3);
//         svfloat32_t smooth_factor4 = svdiv_f32_z(pg_k4, max_M4, max_N4);

//         smooth_factor1 = svsqrt_f32_z(pg_k1, smooth_factor1);
//         smooth_factor2 = svsqrt_f32_z(pg_k2, smooth_factor2);
//         smooth_factor3 = svsqrt_f32_z(pg_k3, smooth_factor3);
//         smooth_factor4 = svsqrt_f32_z(pg_k4, smooth_factor4);

//         // smooth A
//         for (int64_t i = 0; i < M; ++i) {

//             svfloat32_t vec1 = svld1(pg_k1, activate_ptr + i * K + k);
//             svfloat32_t vec2 = svld1(pg_k2, activate_ptr + i * K + k + SVL_s);
//             svfloat32_t vec3 = svld1(pg_k3, activate_ptr + i * K + k + SVL_sx2);
//             svfloat32_t vec4 = svld1(pg_k4, activate_ptr + i * K + k + SVL_sx3);

//             vec1 = svdiv_f32_z(pg_k1, vec1, smooth_factor1);
//             vec2 = svdiv_f32_z(pg_k2, vec2, smooth_factor2);
//             vec3 = svdiv_f32_z(pg_k3, vec3, smooth_factor3);
//             vec4 = svdiv_f32_z(pg_k4, vec4, smooth_factor4);
//             svst1(pg_k1, smooth_activate_ptr + i * K + k, vec1);
//             svst1(pg_k2, smooth_activate_ptr + i * K + k + SVL_s, vec2);
//             svst1(pg_k3, smooth_activate_ptr + i * K + k + SVL_sx2, vec3);
//             svst1(pg_k4, smooth_activate_ptr + i * K + k + SVL_sx3, vec4);

//             vec1 = svabs_f32_z(pg_k1, vec1);
//             vec2 = svabs_f32_z(pg_k2, vec2);
//             vec3 = svabs_f32_z(pg_k3, vec3);
//             vec4 = svabs_f32_z(pg_k4, vec4);

//             // Take the inactive elements of the result from the corresponding elements of op1.
//             a_max_vec = svmax_f32_m(pg_k1, a_max_vec, vec1);
//             a_max_vec = svmax_f32_m(pg_k2, a_max_vec, vec2);
//             a_max_vec = svmax_f32_m(pg_k3, a_max_vec, vec3);
//             a_max_vec = svmax_f32_m(pg_k4, a_max_vec, vec4);
//         }
//         // smooth B
//         for (int64_t i = 0; i < N; ++i) {
//             svfloat32_t vec1 = svld1(pg_k1, weight_ptr + i * K + k);
//             svfloat32_t vec2 = svld1(pg_k2, weight_ptr + i * K + k + SVL_s);
//             svfloat32_t vec3 = svld1(pg_k3, weight_ptr + i * K + k + SVL_sx2);
//             svfloat32_t vec4 = svld1(pg_k4, weight_ptr + i * K + k + SVL_sx3);

//             vec1 = svmul_f32_z(pg_k1, vec1, smooth_factor1);
//             vec2 = svmul_f32_z(pg_k2, vec2, smooth_factor2);
//             vec3 = svmul_f32_z(pg_k3, vec3, smooth_factor3);
//             vec4 = svmul_f32_z(pg_k4, vec4, smooth_factor4);

//             svst1(pg_k1, smooth_weight_ptr + i * K + k, vec1);
//             svst1(pg_k2, smooth_weight_ptr + i * K + k + SVL_s, vec2);
//             svst1(pg_k3, smooth_weight_ptr + i * K + k + SVL_sx2, vec3);
//             svst1(pg_k4, smooth_weight_ptr + i * K + k + SVL_sx3, vec4);

//             vec1 = svabs_f32_z(pg_k1, vec1);
//             vec2 = svabs_f32_z(pg_k2, vec2);
//             vec3 = svabs_f32_z(pg_k3, vec3);
//             vec4 = svabs_f32_z(pg_k4, vec4);

//             b_max_vec = svmax_f32_m(pg_k1, b_max_vec, vec1);
//             b_max_vec = svmax_f32_m(pg_k2, b_max_vec, vec2);
//             b_max_vec = svmax_f32_m(pg_k3, b_max_vec, vec3);
//             b_max_vec = svmax_f32_m(pg_k4, b_max_vec, vec4);
//         }
//     }
//     float global_a_max = svmaxv(svptrue_b32(), a_max_vec), global_b_max = svmaxv(svptrue_b32(), b_max_vec);
//     TIMER_ED()
//     TIMER_LOG("smooth_quan_per_tensor::smooth_and_get_max")
//     return {global_a_max, global_b_max};
// }
svfloat32_t exp_f32(svfloat32_t a)
{
    constexpr float exp_const = 64 / 0.6931471805599453; // 64/ln(2)
    return svexpa_f32(svcvt_u32_z(
        svptrue_b32(), svrinta_z(svptrue_b32(), svmad_z(svptrue_b32(), a, svdup_f32(exp_const), (float)(127 << 6)))));
}
float sve_max(int64_t len, const float *ptr)
{    
    svfloat32_t max_v = svdup_f32(-INFINITY);
    for (int64_t i = 0; i < len; i += SVL_s)
    {
        svbool_t pg = svwhilelt_b32(i, len);
        svfloat32_t a = svld1(pg, ptr + i);
        max_v = svmax_f32_m(pg, max_v, a);
    }
    float32_t res = svmaxv(svptrue_b32(), max_v);
    return res;
}


void sve_softmax(int64_t other_dims, int64_t last_dim, float *ptr, __fp16 *out)
{
    // #pragma omp parallel for
    for (int64_t i = 0; i < other_dims; ++i)
    {
        float max_val = sve_max(last_dim, ptr + i * last_dim);
        svfloat32_t sum_v = svdup_f32(0.0f);
        for (int64_t j = 0; j < last_dim; j += SVL_s)
        {
            svbool_t pg = svwhilelt_b32(j, last_dim);
            svfloat32_t a = svld1(pg, ptr + i * last_dim + j);
            svfloat32_t b = svsub_n_f32_z(pg, a, max_val);
            svfloat32_t exp_b = exp_f32(b);
            sum_v = svadd_f32_m(pg, sum_v, exp_b);
            svst1(pg, ptr + i * last_dim + j, exp_b);
        }
        float sum = svaddv_f32(svptrue_b32(), sum_v);
        
        for (int64_t j = 0; j < last_dim; j += SVL_sx2)
        {
            svbool_t pg1 = svwhilelt_b32(j, last_dim);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, last_dim);
            svbool_t pg3 = svwhilelt_b16(j, last_dim);
            svfloat32_t a1 = svld1(pg1, ptr + i * last_dim + j);
            svfloat32_t a2 = svld1(pg2, ptr + i * last_dim + j + SVL_s);

            svfloat32_t b1 = svdiv_n_f32_z(pg1, a1, sum);
            svfloat32_t b2 = svdiv_n_f32_z(pg2, a2, sum);
            svfloat32_t c1 = svuzp1(b1, b2);
            svfloat32_t c2 = svuzp2(b1, b2);
            svfloat16_t d = svcvt_f16_z(svptrue_b16(), c1);
            d = svcvtnt_f16_m(d, svptrue_b16(), c2);
  
            svst1(pg3, out + i * last_dim + j, d);
        }
    }
}

// void sve_softmax(int64_t other_dims, int64_t last_dim, float *ptr, __fp16 *out)
// {
//     // #pragma omp parallel for
//     for (int64_t i = 0; i < other_dims; ++i)
//     {
//         float max_val = sve_max(last_dim, ptr + i * last_dim);
//         float zeros[16] = {0};
//         svfloat32_t sum_v = svld1(svptrue_b32(), zeros);
//         for (int64_t j = 0; j < last_dim; j += svcntw())
//         {
//             svbool_t pg = svwhilelt_b32(j, last_dim);
//             svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
//             svfloat32_t b = svsub_n_f32_z(pg, a, max_val);
//             svfloat32_t exp_b = exp_f32(b);
//             sum_v = svadd_f32_m(pg, sum_v, exp_b);
//             svst1(pg, &ptr[i * last_dim + j], exp_b);
//         }
//         svst1(svptrue_b32(), zeros, sum_v);
//         float sum = 0;
//         for (int64_t i = 0; i < 16; ++i)
//         {
//             sum += zeros[i];
//         }
//         for (int64_t j = 0; j < last_dim; j += svcntw())
//         {
//             svbool_t pg = svwhilelt_b32(j, last_dim);
//             svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
//             svfloat32_t b = svdiv_n_f32_z(pg, a, sum);
//             svfloat16_t b_16 = svcvt_f16_f32_x(pg, b);
//             svuint16_t indice_v = svindex_u16(0, 2);
//             svfloat16_t b_16_low = svtbl_f16(b_16, indice_v);
//             svbool_t pg_16 = svwhilelt_b16(j, std::min(last_dim, j + 16));
//             svst1(pg_16, &out[i * last_dim + j], b_16_low);
//         }
//     }
// }

// void sve_softmax(int64_t other_dims, int64_t last_dim, float *ptr, float *out)
// {
//     // #pragma omp parallel for
//     for (int64_t i = 0; i < other_dims; ++i)
//     {
//         float max_val = sve_max(last_dim, ptr + i * last_dim);
//         float zeros[16] = {0};
//         svfloat32_t sum_v = svld1(svptrue_b32(), zeros);
//         for (int64_t j = 0; j < last_dim; j += svcntw())
//         {
//             svbool_t pg = svwhilelt_b32(j, last_dim);
//             svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
//             svfloat32_t b = svsub_n_f32_z(pg, a, max_val);
//             svfloat32_t exp_b = exp_f32(b);
//             sum_v = svadd_f32_m(pg, sum_v, exp_b);
//             svst1(pg, &ptr[i * last_dim + j], exp_b);
//         }
//         svst1(svptrue_b32(), zeros, sum_v);
//         float sum = 0;
//         for (int64_t i = 0; i < 16; ++i)
//         {
//             sum += zeros[i];
//         }
//         for (int64_t j = 0; j < last_dim; j += svcntw())
//         {
//             svbool_t pg = svwhilelt_b32(j, last_dim);
//             svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
//             svfloat32_t b = svdiv_n_f32_z(pg, a, sum);
//             svst1(pg, &out[i * last_dim + j], b);
//         }
//     }
// }