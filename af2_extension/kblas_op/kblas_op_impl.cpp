#include "torch_wrapper.h"
#include <alloca.h>
#include <arm_sve.h>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <ksvml.h>
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <string.h>
#include <tuple>
#include <type_traits>
#include <iostream>
#include <vector>

#define STACK_ALLOCA(ptr, size) ptr = static_cast<decltype(ptr)>(alloca(sizeof(decltype(*ptr)) * (size)))
template <bool is_int8>
int64_t int8_only_array_size(int64_t x)
{
    if constexpr (is_int8)
    {
        return x;
    }
    else
    {
        return 0;
    }
}

#define INT8_ONLY_ARRAY(T, x, len) T x[int8_only_array_size<use_int8>((len))]

#include "gemm.h"
template <typename T>
using _sv_t = decltype(svld1(svptrue_b64(), (T *)nullptr));
template <typename T>
_sv_t<T> svdup(T v)
{
    if constexpr (std::is_same_v<__fp16, T>)
    {
        return svdup_f16(v);
    }
    else if constexpr (std::is_same_v<float, T>)
    {
        return svdup_f32(v);
    }
    else
    {
        static_assert(always_false<T>::value, "Unsupported type for svdup");
    }
}

struct ElementWiseMulImpl : public ElementWiseBase
{
    ElementWiseMulImpl(void *argv)
    : ElementWiseBase(argv)
    {
    }
    FORCE_INLINE svfloat32_t operator()(svfloat32_t v) __arm_streaming_compatible
    {
        return svmul_f32_m(svptrue_b8(), v, svdup_f32(*(float32_t *)arg1));
    }
};
template <bool use_int8>
using ElementWiseMul = std::conditional_t<use_int8, ElementWiseMulImpl, void>;

using Clock = std::chrono::high_resolution_clock;
using Duration = std::chrono::duration<double, std::milli>;
const char *safe_getenv(const char *argc, const char *default_val)
{
    auto res = getenv(argc);
    if (!res)
    {
        return default_val;
    }
    return res;
}

struct TimerStats
{
    double bias_copy_time = 0.0;
    double gemm_time = 0.0;
    double nonbatched_bias_time = 0.0;
    double softmax_time = 0.0;
    double v_time = 0.0;
};
#define ENABLE_CHECK 0
#define AT_ASSERTM(...)
template <typename T>
void __check_fp(T *ptr, size_t len, const char *file, int line)
{
    if (ENABLE_CHECK)
    {
        int64_t nan_count = 0;
        for (int64_t ___i = 0; ___i < (int64_t)(len); ++___i)
        {
            if (std::isnan((float)((ptr)[(size_t)___i])))
            {
                if (nan_count < 256)
                {
                    // fprintf(stderr, "nan idx: %ld, val: %f\n", ___i, (float)((ptr)[(size_t)___i]));
                }
                nan_count++;
            }
        }
        if (nan_count != 0)
        {
            fprintf(stderr, "[WARNING] nan [%ld/%ld] found at %s:%d\n", nan_count, (len), file, line);
        }
        int64_t inf_count = 0;
        for (int64_t ___i = 0; ___i < (len); ++___i)
        {
            if (std::isinf((float)((ptr)[(size_t)___i])))
            {
                if (inf_count < 256)
                {
                    // fprintf(stderr, "inf idx: %ld, val: %f\n", ___i, (float)((ptr)[(size_t)___i]));
                }
                inf_count++;
            }
        }
        if (inf_count != 0)
        {
            fprintf(stderr, "[WARNING] inf [%ld/%ld] found at %s:%d\n", inf_count, (len), file, line);
        }
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(*(ptr))>, float>)
        {
            float max_val = 0;
            for (int64_t ___i = 0; ___i < (len); ++___i)
            {
                max_val = std::max(fabs((ptr)[___i]), max_val);
            }
            // if (max_val > 65532)
            // {
            //     fprintf(stderr, "[WARNING] overflow val [%f] found at %s:%d\n", max_val, file, line);
            // }
        }
    }
}

#define CHECK_FP(ptr, len) __check_fp((ptr), (size_t)(len), __FILE__, __LINE__)

#define BGEMM
#include <kblas.h>

#define TIMER_SETUP()                                                                                                  \
    auto __start = std::chrono::high_resolution_clock::now();                                                          \
    auto __end = std::chrono::high_resolution_clock::now();                                                            \
    std::chrono::duration<double, std::milli> __elapsed = __end - __start;

#define TIMER_ST() __start = std::chrono::high_resolution_clock::now();
#define TIMER_ED()                                                                                                     \
    __end = std::chrono::high_resolution_clock::now();                                                                 \
    __elapsed = __end - __start;

#define TIMER_LOG(fmt) fprintf(stderr, "[INFO] " fmt ": %lf\n", __elapsed.count());

float sve_max(int len, const float *ptr)
{
    float buffer[16];
    std::fill_n(buffer, 16, -INFINITY);
    svfloat32_t max_v = svld1(svptrue_b32(), buffer);
    for (int i = 0; i < len; i += svcntw())
    {
        svbool_t pg = svwhilelt_b32(i, len);
        svfloat32_t a = svld1(pg, &ptr[i]);
        max_v = svmax_f32_m(pg, max_v, a);
    }
    svst1(svptrue_b32(), buffer, max_v);
    float res = buffer[0];
    for (int i = 1; i < 16; ++i)
    {
        res = std::max(res, buffer[i]);
    }
    return res;
}

svfloat32_t exp_f32(svfloat32_t a)
{
    constexpr float exp_const = 64 / 0.6931471805599453; // 64/ln(2)
    return svexpa_f32(svcvt_u32_z(
        svptrue_b32(), svrinta_z(svptrue_b32(), svmad_z(svptrue_b32(), a, svdup_f32(exp_const), (float)(127 << 6)))));
}

svfloat32_t sv_sigmoid(svfloat32_t a)
{
    auto pg = svptrue_b32();
    auto exp_a = exp_f32(svneg_z(pg, a));
    return svrecpe(svadd_m(pg, exp_a, 1.));
}

svfloat16_t sv_sigmoid(svfloat16_t a)
{
    auto pg = svptrue_b16();
    svfloat32_t a0, a1;
    a0 = svcvt_f32_m(a0, pg, a);
    a1 = svcvtlt_f32_m(a1, pg, a);
    svfloat32_t r0, r1;

    r0 = sv_sigmoid(a0);
    r1 = sv_sigmoid(a1);
    svfloat16_t r;
    r = svcvt_f16_m(r, pg, r0);
    r = svcvtnt_f16_m(r, pg, r1);
    return r;
}
void sigmoid_bf16(__bf16 *v, int64_t len)
{
#pragma omp parallel for
    for (int64_t i = 0; i < len; i++)
    {
        v[i] = (__bf16)(1 / (1 + expf((float)-v[i])));
    }
}

template <typename T>
void sigmoid(T *v, int64_t len)
{
    auto st = std::chrono::high_resolution_clock::now();
    if constexpr (std::is_same_v<T, __bf16>)
    {
        sigmoid_bf16(v, len);
    }
    else
    {
#pragma omp parallel for
        for (int64_t i = 0; i < len; i += svcnt<T>())
        {
            auto p = svwhile_lt<T>(i, len);
            auto a = svld1(p, v + i);
            auto b = sv_sigmoid(a);
            svst1(p, v + i, b);
        }
    }
    auto ed = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = ed - st;
    fprintf(stderr, "[INFO] %ld sigmoid: %lf\n", sizeof(T), elapsed.count());
}
template <typename T>
void sigmoid_serial(T *v, int64_t len)
{
    // auto st = std::chrono::high_resolution_clock::now();
    if constexpr (std::is_same_v<T, __bf16>)
    {
        sigmoid_bf16(v, len);
    }
    else
    {
        for (int64_t i = 0; i < len; i += svcnt<T>())
        {
            auto p = svwhile_lt<T>(i, len);
            auto a = svld1(p, v + i);
            auto b = sv_sigmoid(a);
            svst1(p, v + i, b);
        }
    }
    // auto ed = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double, std::milli> elapsed = ed - st;
    // fprintf(stderr, "[INFO] sigmoid: %lf\n", elapsed.count());
}
template <typename T, bool use_int8>
using sme_input_t = typename std::conditional<use_int8, int8_t, T>::type;
#define SVL_s 16
#define SVL_sx2 32
#define SVL_sx4 64
float32_t quantize_per_tensor_fp16_to_int8(const __fp16 *input,
                                           const int64_t M,
                                           const int64_t N,
                                           const int64_t ld_read,
                                           const int64_t ld_write,
                                           int8_t *output)
{
    svfloat16_t in_vec;
    svfloat16_t abs_vec;
    svfloat16_t max_vec = svdup_f16(0.0f);

    for (int64_t i = 0; i < M; ++i)
    {
        for (int64_t j = 0; j < N; j += SVL_sx2)
        {
            svbool_t pg = svwhilelt_b16(j, N);
            in_vec = svld1(pg, input + i * ld_read + j);
            abs_vec = svabs_f16_z(pg, in_vec); // 绝对值
            max_vec = svmax_f16_m(pg, max_vec, abs_vec);
        }
    }

    __fp16 max_val = svmaxv_f16(svptrue_b16(), max_vec);
    if (max_val == 0.0f)
    {
        max_val = 1e-8f; // 避免除零
    }

    float scale = static_cast<float>(max_val) / 127.0f;
    svfloat16_t inv_scale_f32 = svdup_f16(static_cast<float16_t>(1.0f / scale));

    for (int64_t i = 0; i < M; ++i)
    {
        for (int64_t j = 0; j < N; j += SVL_sx4)
        {
            svbool_t pg1 = svwhilelt_b16(j, N);
            svbool_t pg2 = svwhilelt_b16(j + SVL_sx2, N);
            svfloat16_t vec1 = svld1(pg1, input + i * ld_read + j);
            svfloat16_t vec2 = svld1(pg2, input + i * ld_read + j + SVL_sx2);
            vec1 = svmul_f16_z(pg1, vec1, inv_scale_f32);
            vec2 = svmul_f16_z(pg2, vec2, inv_scale_f32);
            svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
            svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);
            svint8_t res;
            svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
            svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
            res = svqxtnb_s16(z2);
            res = svqxtnt_s16(res, z3);
            svbool_t pg_b = svwhilelt_b8(j, N);
            svst1_s8(pg_b, output + i * ld_write + j, res);
        }
    }

    return scale;
}

float32_t quantize_per_tensor_fp16_to_int8_continuous(
    const __fp16 *input, int8_t *output, const int64_t size, const int64_t in_block_m, const int64_t n)
{
    svfloat16_t in_vec;
    svfloat16_t abs_vec;
    svfloat16_t max_vec = svdup_f16(0.0f);

    for (int64_t i = 0; i < in_block_m; i += 32)
    {
        for (int64_t j = 0; j < n; j += 2)
        {
            svbool_t pg1 = svwhilelt_b16(i * 2, in_block_m * 2);
            svbool_t pg2 = svwhilelt_b16((i + 16) * 2, in_block_m * 2);
            in_vec = svld1(pg1, input + i * n + j * 32);
            abs_vec = svabs_f16_z(pg1, in_vec); // 绝对值
            max_vec = svmax_f16_m(pg1, max_vec, abs_vec);
            in_vec = svld1(pg2, input + i * n + j * 32 + 32);
            abs_vec = svabs_f16_z(pg2, in_vec); // 绝对值
            max_vec = svmax_f16_m(pg2, max_vec, abs_vec);
        }
    }

    __fp16 max_val = svmaxv_f16(svptrue_b16(), max_vec);
    if (max_val == 0.0f)
    {
        max_val = 1e-8f; // 避免除零
    }

    float scale = static_cast<float>(max_val) / 127.0f;
    svfloat16_t inv_scale_f32 = svdup_f16(static_cast<float16_t>(1.0f / scale));

    for (int64_t i = 0; i < size; i += SVL_sx2 * 4)
    {
        svbool_t pg1 = svwhilelt_b16(i + SVL_sx2 * 0, size);
        svbool_t pg2 = svwhilelt_b16(i + SVL_sx2 * 1, size);
        svbool_t pg3 = svwhilelt_b16(i + SVL_sx2 * 2, size);
        svbool_t pg4 = svwhilelt_b16(i + SVL_sx2 * 3, size);

        svfloat16_t vec1 = svld1(pg1, input + i + SVL_sx2 * 0);
        svfloat16_t vec2 = svld1(pg2, input + i + SVL_sx2 * 1);
        svfloat16_t vec3 = svld1(pg3, input + i + SVL_sx2 * 2);
        svfloat16_t vec4 = svld1(pg4, input + i + SVL_sx2 * 3);

        vec1 = svmul_f16_z(pg1, vec1, inv_scale_f32);
        vec2 = svmul_f16_z(pg2, vec2, inv_scale_f32);
        vec3 = svmul_f16_z(pg3, vec3, inv_scale_f32);
        vec4 = svmul_f16_z(pg4, vec4, inv_scale_f32);

        svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
        svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);
        svint16_t int_vec3 = svcvt_s16_f16_z(pg3, vec3);
        svint16_t int_vec4 = svcvt_s16_f16_z(pg4, vec4);

        svint8_t res1 = svqxtnb_s16(int_vec1);
        res1 = svqxtnt_s16(res1, int_vec3);
        svint8_t res2 = svqxtnb_s16(int_vec2);
        res2 = svqxtnt_s16(res2, int_vec4);

        svst1_s8(svwhilelt_b8(i + SVL_sx4 * 0, size), output + i + SVL_sx4 * 0, res1);
        svst1_s8(svwhilelt_b8(i + SVL_sx4 * 1, size), output + i + SVL_sx4 * 1, res2);
    }
    return scale;
}
// svfloat32_t exp_high_accuracy(svfloat32_t x)
// {
//     constexpr float inv_ln2 = 1.4426950408889634f; // 1/ln(2)
//     constexpr float ln2 = 0.6931471805599453f;
//     constexpr float bias = 127 << 6;

//     // Step 1: Compute k = round(x / ln2)
//     svfloat32_t kf = svrinta_z(svptrue_b32(), svmul_f32_z(svptrue_b32(), x, svdup_f32(inv_ln2)));
//     svint32_t k = svcvt_s32_f32_z(svptrue_b32(), kf);

//     // Step 2: Compute r = x - k * ln2
//     svfloat32_t r = svsub_f32_z(svptrue_b32(), x, svmul_f32_z(svptrue_b32(), kf, svdup_f32(ln2)));

//     // Step 3: svexpa(k * 64 + bias)
//     svint32_t exp_idx = svmla_s32_z(svptrue_b32(), k, svdup_s32(64), svdup_s32((int)bias));
//     svfloat32_t exp_k = svexpa_f32(svreinterpret_u32_s32(exp_idx));

//     // Step 4: Polynomial approximation of exp(r), e.g., 5th-degree Taylor
//     // exp(r) ≈ 1 + r + r^2/2! + r^3/3! + r^4/4! + r^5/5!
//     svfloat32_t r2 = svmul_f32_z(svptrue_b32(), r, r);
//     svfloat32_t r3 = svmul_f32_z(svptrue_b32(), r2, r);
//     svfloat32_t r4 = svmul_f32_z(svptrue_b32(), r3, r);
//     svfloat32_t r5 = svmul_f32_z(svptrue_b32(), r4, r);

//     svfloat32_t exp_r = svadd_f32_z(
//         svptrue_b32(),
//         svdup_f32(1.0f),
//         svmad_f32_z(
//             svptrue_b32(),
//             r,
//             svadd_f32_z(
//                 svptrue_b32(),
//                 svdup_f32(1.0f),
//                 svmad_f32_z(
//                     svptrue_b32(),
//                     r,
//                     svadd_f32_z(
//                         svptrue_b32(),
//                         svmul_f32_z(svptrue_b32(), r2, svdup_f32(1.0f / 2.0f)),
//                         svmad_f32_z(
//                             svptrue_b32(),
//                             r,
//                             svadd_f32_z(
//                                 svptrue_b32(),
//                                 svmul_f32_z(svptrue_b32(), r3, svdup_f32(1.0f / 6.0f)),
//                                 svmad_f32_z(svptrue_b32(),
//                                             r,
//                                             svadd_f32_z(svptrue_b32(),
//                                                         svmul_f32_z(svptrue_b32(), r4, svdup_f32(1.0f / 24.0f)),
//                                                         svmul_f32_z(svptrue_b32(), r5, svdup_f32(1.0f / 120.0f))),
//                                             svdup_f32(1.0f / 6.0f))),
//                             svdup_f32(1.0f / 2.0f))),
//                     svdup_f32(1.0f)))));

//     // Final result: exp(x) = 2^k * exp(r)
//     return svmul_f32_z(svptrue_b32(), exp_k, exp_r);
// }

void sve_softmax(int64_t other_dims, int last_dim, float *ptr)
{
    // #pragma omp parallel for
    for (int64_t i = 0; i < other_dims; ++i)
    {
        float max_val = sve_max(last_dim, ptr + i * last_dim);
        float zeros[16] = {0};
        svfloat32_t sum_v = svld1(svptrue_b32(), zeros);
        for (int j = 0; j < last_dim; j += svcntw())
        {
            svbool_t pg = svwhilelt_b32(j, last_dim);
            svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
            svfloat32_t b = svsub_n_f32_z(pg, a, max_val);
            svfloat32_t exp_b = exp_f32(b);
            sum_v = svadd_f32_m(pg, sum_v, exp_b);
            svst1(pg, &ptr[i * last_dim + j], exp_b);
        }
        svst1(svptrue_b32(), zeros, sum_v);
        float sum = 0;
        for (int i = 0; i < 16; ++i)
        {
            sum += zeros[i];
        }
        for (int j = 0; j < last_dim; j += svcntw())
        {
            svbool_t pg = svwhilelt_b32(j, last_dim);
            svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
            svfloat32_t b = svdiv_n_f32_z(pg, a, sum);
            svst1(pg, &ptr[i * last_dim + j], b);
        }
    }
}
// void sve_softmax_16_M_tile_online(int64_t other_dims, int last_dim, float *ptr, __fp16 *out, float *mask)
// {
//     for (int i = 0; i < other_dims; i += svcnt<int>() * 2)
//     {
//         svbool_t p0 = svwhile_lt<float>(i, other_dims);
//         svbool_t p1 = svwhile_lt<float>(i + svcnt<int>(), other_dims);
//         svfloat32_t max_0 = svdup_f32(-1e9);
//         svfloat32_t max_1 = svdup_f32(-1e9);
//         svfloat32_t sum_0 = svdup_f32(0);
//         svfloat32_t sum_1 = svdup_f32(0);
//         for (int j = 0; j < last_dim; j += 2)
//         {
//             auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j);
//             auto g1 = svld2(p1, ptr + (i + svcnt<int>()) * round_up(last_dim, 2) + j);
//             auto v00 = svget2(g0, 0);
//             auto v01 = svget2(g0, 1);
//             auto v10 = svget2(g1, 0);
//             auto v11 = svget2(g1, 1);
//             if (mask[j] < 0)
//             {
//                 v00 = svdup_f32(-1e9);
//                 v10 = svdup_f32(-1e9);
//             }
//             if (mask[std::min(j + 1, last_dim - 1)] < 0)
//             {
//                 v01 = svdup_f32(-1e9);
//                 v11 = svdup_f32(-1e9);
//             }
//             auto local_max_0 = svmax_f32_m(p0, v00, v01);
//             auto local_max_1 = svmax_f32_m(p1, v10, v11);
//             auto update_0 = svcmplt(p0, local_max_0, max_0);
//             auto update_1 = svcmplt(p1, local_max_1, max_1);
//             auto local_p0 = svorr_z(p0, p0, update_0);
//             auto local_p1 = svorr_z(p1, p1, update_1);

//             auto new_max_0 = svmax_f32_m(local_p0, max_0, local_max_0);
//             auto new_max_1 = svmax_f32_m(local_p1, max_1, local_max_1);

//             sum_0 =
//                 svmad_z(local_p0, sum_0, exp_f32(svsub_z(p0, max_0, new_max_0)), exp_f32(svsub_z(p0, v00, new_max_0)));
//             sum_1 =
//                 svmad_z(local_p1, sum_1, exp_f32(svsub_z(p1, max_1, new_max_1)), exp_f32(svsub_z(p1, v10, new_max_1)));
//             if (j + 1 < last_dim)
//             {
//                 sum_0 = svadd_z(local_p0, sum_0, exp_f32(svsub_z(p0, v01, new_max_0)));
//                 sum_1 = svadd_z(local_p1, sum_1, exp_f32(svsub_z(p1, v11, new_max_1)));
//             }
//             max_0 = new_max_0;
//             max_1 = new_max_1;
//         }
//         for (int j = 0; j < last_dim; j += 2)
//         {
//             auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j);
//             auto g1 = svld2(p1, ptr + (i + svcnt<int>()) * round_up(last_dim, 2) + j);
//             auto v00 = svget2(g0, 0);
//             auto v01 = svget2(g0, 1);
//             auto v10 = svget2(g1, 0);
//             auto v11 = svget2(g1, 1);
//             v00 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v00, max_0)), sum_0);
//             v01 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v01, max_0)), sum_0);
//             v10 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v10, max_1)), sum_1);
//             v11 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v11, max_1)), sum_1);
//             if (mask[j] < 0)
//             {
//                 v00 = svdup_f32(0);
//                 v10 = svdup_f32(0);
//             }
//             if (mask[std::min(j + 1, last_dim - 1)] < 0)
//             {
//                 v01 = svdup_f32(0);
//                 v11 = svdup_f32(0);
//             }
//             auto v0_16 = svcvt_f16_x(p0, v00);
//             v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
//             auto v1_16 = svcvt_f16_x(p1, v10);
//             v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
//             svst1(p0, (float *)(out + i * round_up(last_dim, 2) + j), svreinterpret_f32(v0_16));
//             svst1(p1, (float *)(out + (i + svcnt<int>()) * round_up(last_dim, 2) + j), svreinterpret_f32(v1_16));
//         }
//     }
// }
void sve_softmax_16_M_tile(int64_t other_dims, int last_dim, float *ptr, __fp16 *out, float *mask)
{
    for (int i = 0; i < other_dims; i += svcnt<int>() * 2)
    {
        svbool_t p0 = svwhile_lt<float>(i, other_dims);
        svbool_t p1 = svwhile_lt<float>(i + svcnt<int>(), other_dims);
        svfloat32_t max_0 = svdup_f32(-INFINITY);
        svfloat32_t max_1 = svdup_f32(-INFINITY);
        svfloat32_t sum_0 = svdup_f32(0);
        svfloat32_t sum_1 = svdup_f32(0);
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            auto v00 = svget2(g0, 0);
            auto v01 = svget2(g0, 1);
            auto v10 = svget2(g1, 0);
            auto v11 = svget2(g1, 1);
            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            max_0 = svmax_f32_m(p0, max_0, v00);
            max_1 = svmax_f32_m(p1, max_1, v10);
            if (j + 1 < last_dim)
            {
                max_0 = svmax_f32_m(p0, max_0, v01);
                max_1 = svmax_f32_m(p1, max_1, v11);
            }
        }
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            auto v00 = svget2(g0, 0);
            auto v01 = svget2(g0, 1);
            auto v10 = svget2(g1, 0);
            auto v11 = svget2(g1, 1);
            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            {
                v00 = exp_f32(svsub_z(p0, v00, max_0));
                v10 = exp_f32(svsub_z(p1, v10, max_1));
                sum_0 = svadd_m(p0, sum_0, v00);
                sum_1 = svadd_m(p1, sum_1, v10);
            }
            if (j + 1 < last_dim)
            {
                v01 = exp_f32(svsub_z(p0, v01, max_0));
                v11 = exp_f32(svsub_z(p1, v11, max_1));
                sum_0 = svadd_m(p0, sum_0, v01);
                sum_1 = svadd_m(p1, sum_1, v11);
            }
        }

        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            auto v00 = svget2(g0, 0);
            auto v01 = svget2(g0, 1);
            auto v10 = svget2(g1, 0);
            auto v11 = svget2(g1, 1);

            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            v00 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v00, max_0)), sum_0);
            v01 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v01, max_0)), sum_0);
            v10 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v10, max_1)), sum_1);
            v11 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v11, max_1)), sum_1);
            if (j + 1 >= last_dim)
            {
                v01 = svdup_f32(0);
                v11 = svdup_f32(0);
            }
            auto v0_16 = svcvt_f16_x(p0, v00);
            v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
            auto v1_16 = svcvt_f16_x(p1, v10);
            v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + j * svcnt<int>() * 2), (v0_16));
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2), (v1_16));
        }
    }
}
void sve_softmax_16_M_tile(int64_t other_dims, int last_dim, __fp16 *ptr, __fp16 *out, float *mask)
{
    for (int i = 0; i < other_dims; i += svcnt<int>() * 2)
    {
        svbool_t p0 = svwhile_lt<float>(i, other_dims);
        svbool_t p1 = svwhile_lt<float>(i + svcnt<int>(), other_dims);
        svfloat32_t max_0 = svdup_f32(-INFINITY);
        svfloat32_t max_1 = svdup_f32(-INFINITY);
        svfloat32_t sum_0 = svdup_f32(0);
        svfloat32_t sum_1 = svdup_f32(0);
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);
            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            // if (mask[j] < 0)
            // {
            //     // v00 = svdup_f32(-INFINITY);
            //     // v10 = svdup_f32(-INFINITY);
            //     v00 = svsub_z(p0, v00, -1e9);
            //     v10 = svsub_z(p1, v10, -1e9);
            // }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     // v01 = svdup_f32(-INFINITY);
            //     // v11 = svdup_f32(-INFINITY);
            //     v01 = svsub_z(p0, v01, -1e9);
            //     v11 = svsub_z(p1, v11, -1e9);
            // }
            max_0 = svmax_f32_m(p0, max_0, v00);
            max_1 = svmax_f32_m(p1, max_1, v10);
            if (j + 1 < last_dim)
            {
                max_0 = svmax_f32_m(p0, max_0, v01);
                max_1 = svmax_f32_m(p1, max_1, v11);
            }
        }
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto g0 = svld2(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            // auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);
            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            // if (mask[j] < 0)
            // {
            //     // v00 = svdup_f32(-INFINITY);
            //     // v10 = svdup_f32(-INFINITY);
            //     v00 = svsub_z(p0, v00, -1e9);
            //     v10 = svsub_z(p1, v10, -1e9);
            // }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     // v01 = svdup_f32(-INFINITY);
            //     // v11 = svdup_f32(-INFINITY);
            //     v01 = svsub_z(p0, v01, -1e9);
            //     v11 = svsub_z(p1, v11, -1e9);
            // }
            // if (mask[j] >= 0)
            {
                v00 = exp_f32(svsub_z(p0, v00, max_0));
                v10 = exp_f32(svsub_z(p1, v10, max_1));
                sum_0 = svadd_m(p0, sum_0, v00);
                sum_1 = svadd_m(p1, sum_1, v10);
            }
            // if (j + 1 < last_dim && mask[j + 1] >= 0)
            if (j + 1 < last_dim)
            {
                v01 = exp_f32(svsub_z(p0, v01, max_0));
                v11 = exp_f32(svsub_z(p1, v11, max_1));
                sum_0 = svadd_m(p0, sum_0, v01);
                sum_1 = svadd_m(p1, sum_1, v11);
            }
        }

#pragma GCC unroll 4
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            // auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);

            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            v00 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v00, max_0)), sum_0);
            v01 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v01, max_0)), sum_0);
            v10 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v10, max_1)), sum_1);
            v11 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v11, max_1)), sum_1);
            // if (mask[j] < 0)
            // {
            //     v00 = svdup_f32(0);
            //     v10 = svdup_f32(0);
            // }
            if (j + 1 >= last_dim)
            {
                v01 = svdup_f32(0);
                v11 = svdup_f32(0);
            }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     v01 = svdup_f32(0);
            //     v11 = svdup_f32(0);
            // }
            auto v0_16 = svcvt_f16_x(p0, v00);
            v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
            auto v1_16 = svcvt_f16_x(p1, v10);
            v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + j * svcnt<int>() * 2), (v0_16));
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2), (v1_16));
        }
    }
}
struct SoftmaxMTileStage1Argv
{
    int64_t last_dim;
    int64_t last_dim_counter;
    int64_t other_dims_counter;
    int64_t za_counter;
    float *mask;
    float *data;
    SoftmaxMTileStage1Argv(int64_t last_dim, float *mask, float *data)
    : last_dim(last_dim)
    , last_dim_counter(0)
    , other_dims_counter(0)
    , za_counter(0)
    , mask(mask)
    , data(data)
    {
    }
    void self_plus()
    {
        last_dim_counter = (last_dim_counter + 2) % round_up(last_dim, 2);
        if (last_dim_counter % svcnt<int>() == 0)
        {
            if (za_counter == 0)
            {
                za_counter = 1;
                last_dim_counter -= svcnt<int>();
            }
            else
            {
                za_counter = 0;
            }
        }
        if (last_dim_counter == 0 && za_counter == 0)
        {
            other_dims_counter += 2 * svcnt<int>();
        }
    }

    FORCE_INLINE int64_t index() { return (other_dims_counter + za_counter * svcnt<int>() * 2); }
    FORCE_INLINE
    svfloat32_t load_max()
    {
        svbool_t p = svptrue_b8();
        int64_t max_index = index() * 2;
        return svld1(p, (float *)(data + max_index));
    }
    FORCE_INLINE
    void store_max(svfloat32_t z)
    {
        svbool_t p = svptrue_b8();
        int64_t max_index = index() * 2;
        svst1(p, (float *)(data + max_index), z);
    }

    FORCE_INLINE
    svfloat32_t load_sum()
    {
        svbool_t p = svptrue_b8();
        int64_t sum_index = index() * 2 + svcnt<int>();
        return svld1(p, (float *)(data + sum_index));
    }
    FORCE_INLINE
    void store_sum(svfloat32_t z)
    {
        svbool_t p = svptrue_b8();
        int64_t sum_index = index() * 2 + svcnt<int>();
        svst1(p, (float *)(data + sum_index), z);
    }
    FORCE_INLINE
    float load_mask0() { return mask[last_dim_counter]; }
    FORCE_INLINE
    float load_mask1() { return mask[last_dim_counter + 1]; }
};
struct SoftmaxMTileStage1
{
    SoftmaxMTileStage1Argv *argv;
    SoftmaxMTileStage1(void *argv)
    : argv((SoftmaxMTileStage1Argv *)argv)
    {
    }
    FORCE_INLINE svfloat16_t operator()(svfloat16_t v)
    {
        auto pg = svptrue_b8();
        svfloat32_t v1 = svcvt_f32_x(pg, v);
        svfloat32_t v2 = svcvtlt_f32_x(pg, v);
        // auto old_max = argv->load_max();
        // auto old_sum = argv->load_sum();
        // v1 = svadd_z(pg, v1, argv->load_mask0());
        // auto new_max = svmax_f32_m(pg, old_max, v1);
        // if (argv->last_dim_counter + 1 < argv->last_dim)
        {
            // v2 = svadd_z(pg, v2, argv->load_mask1());
            // new_max = svmax_f32_m(pg, new_max, v2);
        }
        // auto new_sum = svmad_z(pg, old_sum, exp_f32(svsub_z(pg, old_max, new_max)), exp_f32(svsub_z(pg, v1, new_max)));
        // if (argv->last_dim_counter + 1 < argv->last_dim)
        // {
        //     new_sum = svadd_z(pg, new_sum, exp_f32(svsub_z(pg, v2, new_max)));
        // }
        // argv->store_max(new_max);
        // argv->store_sum(new_sum);
        auto res = svcvt_f16_x(pg, v1);
        res = svcvtnt_f16_m(res, pg, v2);
        return res;
    }
};
__attribute__((noinline)) void
sve_softmax_16_M_tile_online(int64_t other_dims, int last_dim, __fp16 *ptr, __fp16 *out, float *mask)
{
    for (int i = 0; i < other_dims; i += svcnt<int>() * 2)
    {
        svbool_t p0 = svwhile_lt<float>(i, other_dims);
        svbool_t p1 = svwhile_lt<float>(i + svcnt<int>(), other_dims);
        svfloat32_t max_0 = svdup_f32(-INFINITY);
        svfloat32_t max_1 = svdup_f32(-INFINITY);
        svfloat32_t sum_0 = svdup_f32(0);
        svfloat32_t sum_1 = svdup_f32(0);
#pragma GCC unroll 4
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            // prefetch<1>(ptr + i * round_up(last_dim, 2) + (j + 2) * svcnt<int>() * 2);
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);
            v00 = svadd_z(p0, v00, mask[j]);
            v10 = svadd_z(p1, v10, mask[j]);
            if (j + 1 < last_dim)
            {
                v01 = svadd_z(p0, v01, mask[j + 1]);
                v11 = svadd_z(p1, v11, mask[j + 1]);
            }
            auto v0_16 = svcvt_f16_x(p0, v00);
            v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
            auto v1_16 = svcvt_f16_x(p1, v10);
            v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
            // if (mask[j] < 0)
            // {
            //     // v00 = svdup_f32(-INFINITY);
            //     // v10 = svdup_f32(-INFINITY);
            //     v00 = svsub_z(p0, v00, -1e9);
            //     v10 = svsub_z(p1, v10, -1e9);
            // }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     // v01 = svdup_f32(-INFINITY);
            //     // v11 = svdup_f32(-INFINITY);
            //     v01 = svsub_z(p0, v01, -1e9);
            //     v11 = svsub_z(p1, v11, -1e9);
            // }
            auto new_max_0 = svmax_f32_m(p0, max_0, v00);
            auto new_max_1 = svmax_f32_m(p1, max_1, v10);
            if (j + 1 < last_dim)
            {
                new_max_0 = svmax_f32_m(p0, new_max_0, v01);
                new_max_1 = svmax_f32_m(p1, new_max_1, v11);
            }
            sum_0 = svmad_z(p0, sum_0, exp_f32(svsub_z(p0, max_0, new_max_0)), exp_f32(svsub_z(p0, v00, new_max_0)));
            sum_1 = svmad_z(p1, sum_1, exp_f32(svsub_z(p1, max_1, new_max_1)), exp_f32(svsub_z(p1, v10, new_max_1)));
            if (j + 1 < last_dim)
            {
                sum_0 = svadd_z(p0, sum_0, exp_f32(svsub_z(p0, v01, new_max_0)));
                sum_1 = svadd_z(p1, sum_1, exp_f32(svsub_z(p1, v11, new_max_1)));
            }
            max_0 = new_max_0;
            max_1 = new_max_1;

            svst1(svptrue_b16(), (ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2), (v0_16));
            svst1(svptrue_b16(), (ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2), (v1_16));
        }

#pragma GCC unroll 4
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            // auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);

            // v00 = svadd_z(p0, v00, mask[j]);
            // v10 = svadd_z(p1, v10, mask[j]);
            // if (j + 1 < last_dim)
            // {
            //     v01 = svadd_z(p0, v01, mask[j + 1]);
            //     v11 = svadd_z(p1, v11, mask[j + 1]);
            // }
            v00 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v00, max_0)), sum_0);
            v01 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v01, max_0)), sum_0);
            v10 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v10, max_1)), sum_1);
            v11 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v11, max_1)), sum_1);
            // if (mask[j] < 0)
            // {
            //     v00 = svdup_f32(0);
            //     v10 = svdup_f32(0);
            // }
            if (j + 1 >= last_dim)
            {
                v01 = svdup_f32(0);
                v11 = svdup_f32(0);
            }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     v01 = svdup_f32(0);
            //     v11 = svdup_f32(0);
            // }
            auto v0_16 = svcvt_f16_x(p0, v00);
            v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
            auto v1_16 = svcvt_f16_x(p1, v10);
            v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + j * svcnt<int>() * 2), (v0_16));
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2), (v1_16));
        }
    }
}
__attribute__((noinline)) void
sve_softmax_16_M_tile_online2(int64_t other_dims, int last_dim, __fp16 *ptr, __fp16 *out, float *mask, float *buffer)
{
    for (int i = 0; i < other_dims; i += svcnt<int>() * 2)
    {
        svbool_t p0 = svwhile_lt<float>(i, other_dims);
        svbool_t p1 = svwhile_lt<float>(i + svcnt<int>(), other_dims);
        svfloat32_t max_0 = svld1(p0, (float *)(buffer + i * 2));
        svfloat32_t max_1 = svld1(p0, (float *)(buffer + (i + 1) * 2));
        svfloat32_t sum_0 = svld1(p0, (float *)(buffer + i * 2 + svcnt<int>()));
        svfloat32_t sum_1 = svld1(p0, (float *)(buffer + (i + 1) * 2 + svcnt<int>()));

#pragma GCC unroll 4
        for (int j = 0; j < last_dim; j += 2)
        {
            auto g0 = svld1(p0, (float *)(ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2));
            auto g1 = svld1(p1, (float *)(ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2));
            auto v00 = svcvt_f32_x(p0, svreinterpret_f16(g0));
            auto v01 = svcvtlt_f32_x(p0, svreinterpret_f16(g0));
            auto v10 = svcvt_f32_x(p1, svreinterpret_f16(g1));
            auto v11 = svcvtlt_f32_x(p1, svreinterpret_f16(g1));
            // auto g0 = svld2(p0, ptr + i * round_up(last_dim, 2) + j * svcnt<int>() * 2);
            // auto g1 = svld2(p1, ptr + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2);
            // auto v00 = svget2(g0, 0);
            // auto v01 = svget2(g0, 1);
            // auto v10 = svget2(g1, 0);
            // auto v11 = svget2(g1, 1);

            // v00 = svadd_z(p0, v00, mask[j]);
            // v10 = svadd_z(p1, v10, mask[j]);
            // if (j + 1 < last_dim)
            // {
            //     v01 = svadd_z(p0, v01, mask[j + 1]);
            //     v11 = svadd_z(p1, v11, mask[j + 1]);
            // }
            v00 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v00, max_0)), sum_0);
            v01 = svdiv_f32_z(p0, exp_f32(svsub_z(p0, v01, max_0)), sum_0);
            v10 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v10, max_1)), sum_1);
            v11 = svdiv_f32_z(p1, exp_f32(svsub_z(p1, v11, max_1)), sum_1);
            // if (mask[j] < 0)
            // {
            //     v00 = svdup_f32(0);
            //     v10 = svdup_f32(0);
            // }
            if (j + 1 >= last_dim)
            {
                v01 = svdup_f32(0);
                v11 = svdup_f32(0);
            }
            // if (j + 1 < last_dim && mask[j + 1] < 0)
            // {
            //     v01 = svdup_f32(0);
            //     v11 = svdup_f32(0);
            // }
            auto v0_16 = svcvt_f16_x(p0, v00);
            v0_16 = svcvtnt_f16_m(v0_16, p0, v01);
            auto v1_16 = svcvt_f16_x(p1, v10);
            v1_16 = svcvtnt_f16_m(v1_16, p1, v11);
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + j * svcnt<int>() * 2), (v0_16));
            svst1(svptrue_b16(), (out + i * round_up(last_dim, 2) + (j + 1) * svcnt<int>() * 2), (v1_16));
        }
    }
}

void sve_softmax_16(int64_t other_dims, int last_dim, float *ptr, __fp16 *out)
{
    // #pragma omp parallel for
    for (int64_t i = 0; i < other_dims; ++i)
    {
        float max_val = sve_max(last_dim, ptr + i * last_dim);
        float zeros[16] = {0};
        svfloat32_t sum_v = svld1(svptrue_b32(), zeros);
        for (int j = 0; j < last_dim; j += svcntw())
        {
            svbool_t pg = svwhilelt_b32(j, last_dim);
            svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
            svfloat32_t b = svsub_n_f32_z(pg, a, max_val);
            svfloat32_t exp_b = exp_f32(b);
            sum_v = svadd_f32_m(pg, sum_v, exp_b);
            // for(int k = 0; k < svcntw(); ++k)
            // {
            //     if (std::isinf(ptr[i*last_dim+j+k]))
            //     {
            //         fprintf(stderr, "[WARNING] inf found at softmax_16 a\n");
            //     }
            //     if (std::isnan(ptr[i*last_dim+j+k]))
            //     {
            //         fprintf(stderr, "[WARNING] nan found at softmax_16 a\n");
            //     }
            // }
            svst1(pg, &ptr[i * last_dim + j], exp_b);
            // for(int k = 0; k < svcntw(); ++k)
            // {
            //     if (std::isinf(ptr[i*last_dim+j+k]))
            //     {
            //         fprintf(stderr, "[WARNING] inf found at softmax_16 exp_b\n");
            //     }
            //     if (std::isnan(ptr[i*last_dim+j+k]))
            //     {
            //         fprintf(stderr, "[WARNING] nan found at softmax_16 exp_b\n");
            //     }
            // }
        }
        svst1(svptrue_b32(), zeros, sum_v);
        float sum = 0;
        for (int i = 0; i < 16; ++i)
        {
            sum += zeros[i];
        }
        for (int j = 0; j < last_dim; j += svcntw())
        {
            svbool_t pg = svwhilelt_b32(j, last_dim);
            svfloat32_t a = svld1(pg, &ptr[i * last_dim + j]);
            svfloat32_t b = svdiv_n_f32_z(pg, a, sum);
            svfloat16_t b_16 = svcvt_f16_f32_x(pg, b);
            svuint16_t indice_v = svindex_u16(0, 2);
            svfloat16_t b_16_low = svtbl_f16(b_16, indice_v);
            svbool_t pg_16 = svwhilelt_b16(j, std::min(last_dim, j + 16));
            svst1(pg_16, &out[i * last_dim + j], b_16_low);
        }
    }
}
// void softmax(int64_t other_dims, int64_t last_dim, __bf16* ptr);
// void softmax(int64_t other_dims, int64_t last_dim, float* ptr);
template <typename T>
void softmax(int64_t other_dims, int64_t last_dim, T *ptr)
{
    // FILE* fout = fopen("softmax.bin", "wb");
    // fwrite(ptr, sizeof(T), other_dims * last_dim, fout);
    // fclose(fout);
    // exit(0);
    // #pragma omp parallel for schedule(static, 32)
    auto tmp = new float[last_dim];
    for (int64_t i = 0; i < other_dims; ++i)
    {
        float max_val = ptr[i * last_dim];
        for (int j = 0; j < last_dim; ++j)
        {
            max_val = max_val > ptr[i * last_dim + j] ? max_val : ptr[i * last_dim + j];
        }
        float sum = 0;
        for (int j = 0; j < last_dim; ++j)
        {
            float val = expf((float)ptr[i * last_dim + j] - max_val);
            tmp[j] = val;
            sum += val;
        }
        for (int j = 0; j < last_dim; ++j)
        {
            ptr[i * last_dim + j] = tmp[j] / sum;
        }
    }
    delete[] tmp;
}

template <typename T>
void softmax_mix(int64_t other_dims, int64_t last_dim, const float *in, T *ptr)
{
    // FILE* fout = fopen("softmax.bin", "wb");
    // fwrite(ptr, sizeof(T), other_dims * last_dim, fout);
    // fclose(fout);
    // exit(0);
    // #pragma omp parallel for schedule(static, 32)
    // CHECK_FP(in, other_dims*last_dim);
    auto tmp = new float[last_dim];
    for (int64_t i = 0; i < other_dims; ++i)
    {
        float max_val = in[i * last_dim];
        for (int j = 0; j < last_dim; ++j)
        {
            max_val = std::max(max_val, in[i * last_dim + j]);
        }
        float sum = 0;
        for (int j = 0; j < last_dim; ++j)
        {
            float val = expf((float)in[i * last_dim + j] - max_val);
            // if (std::isnan(in[i*last_dim+j]))
            // {
            //     fprintf(stderr, "found nan at softmax input\n");
            // }
            // if (std::isinf(in[i*last_dim+j]))
            // {
            //     fprintf(stderr, "found inf at softmax input\n");
            // }
            // if (std::isnan(val))
            // {
            //     fprintf(stderr, "found nan at softmax exp\n");
            // }
            // if (std::isinf(val))
            // {
            //     fprintf(stderr, "found inf at softmax exp\n");
            // }
            tmp[j] = val;
            sum += val;
            // if (std::isnan(sum))
            // {
            //     fprintf(stderr, "found nan at softmax sum\n");
            // }
            // if (std::isinf(sum))
            // {
            //     fprintf(stderr, "found inf at softmax sum\n");
            // }
        }
        // CHECK_FP(tmp, last_dim);
        for (int j = 0; j < last_dim; ++j)
        {
            ptr[i * last_dim + j] = (T)(tmp[j] / sum);
            // if (std::isnan(ptr[i*last_dim+j]))
            // {
            //     fprintf(stderr, "found nan at softmax output\n");
            // }
            // if (std::isinf(ptr[i*last_dim+j]))
            // {
            //     fprintf(stderr, "found inf at softmax output\n");
            // }
        }
    }
    // CHECK_FP(ptr, other_dims*last_dim);
    delete[] tmp;
}
#define gemm(...) gemm_(__VA_ARGS__, __LINE__)
template <typename T>
void gemm_(const enum CBLAS_ORDER order,
           const enum CBLAS_TRANSPOSE transA,
           const enum CBLAS_TRANSPOSE transB,
           const BLASINT M,
           const BLASINT N,
           const BLASINT K,
           const T alpha,
           const T *A,
           const BLASINT lda,
           const T *B,
           const BLASINT ldb,
           const T beta,
           T *C,
           const BLASINT ldc,
           int line)
{
    if (M <= 0 || N <= 0 || K <= 0)
    {
        return;
    }
    // fprintf(stderr, "[gemm] %ld %ld %ld %ld %ld %ld %d %d %d %d\n", M, N, K,
    // lda, ldb, ldc, order, transA, transB, line);
    if constexpr (std::is_same_v<T, __bf16>)
    {
        cblas_bgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        cblas_sgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        cblas_hgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}
template <typename T>
void sgemm(const enum CBLAS_ORDER order,
           const enum CBLAS_TRANSPOSE transA,
           const enum CBLAS_TRANSPOSE transB,
           const BLASINT M,
           const BLASINT N,
           const BLASINT K,
           const float alpha,
           const T *A,
           const BLASINT lda,
           const T *B,
           const BLASINT ldb,
           const float beta,
           float *C,
           const BLASINT ldc)
{
    if (M <= 0 || N <= 0 || K <= 0)
    {
        return;
    }
    if constexpr (std::is_same_v<T, __bf16>)
    {
        cblas_sbgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        cblas_sgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        cblas_shgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}
#define gemm32(...) gemm32_(__VA_ARGS__, __LINE__)
template <typename T>
void gemm32_(const enum CBLAS_ORDER order,
             const enum CBLAS_TRANSPOSE transA,
             const enum CBLAS_TRANSPOSE transB,
             const BLASINT M,
             const BLASINT N,
             const BLASINT K,
             const T alpha,
             const T *A,
             const BLASINT lda,
             const T *B,
             const BLASINT ldb,
             const T beta,
             float *C,
             const BLASINT ldc,
             int line)
{
    // fprintf(stderr, "[gemm32] %ld %ld %ld %ld %ld %ld %d %d %d %d\n", M, N, K,
    // lda, ldb, ldc, order, transA, transB, line);
    if (M <= 0 || N <= 0 || K <= 0)
    {
        return;
    }
    if constexpr (std::is_same_v<T, __bf16>)
    {
        cblas_sbgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        cblas_shgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        cblas_sgemm(order, transA, transB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T>
T *get_ptr(TensorWrapper &t)
{
    return t.template data<T>();
}
template <typename T>
TensorDataType get_dtype()
{
    if constexpr (std::is_same_v<T, __bf16>)
    {
        return TensorDataType::BF16;
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        return TensorDataType::FP16;
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return TensorDataType::FLOAT32;
    }
    else
    {
        return TensorDataType::UNKNOWN;
    }
}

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
                                          bool do_gating)
{
    auto st0 = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed0;
    auto ed0 = std::chrono::high_resolution_clock::now();
    TIMER_SETUP()
    int64_t B_t = q_data.size(0); // 779
    int64_t Q_t = q_data.size(1); // 779
    int64_t A_t = q_data.size(2); // 64
    int64_t M_t = m_data.size(2);
    int64_t H_t = query_w.size(1);  // 4
    int64_t C_t = query_w.size(2);  // 16
    int64_t V_t = gating_w.size(2); // 16
    int64_t O_t = output_w.size(2); // 64
    int64_t K_t = m_data.size(1);   // 779

    AT_ASSERTM(q_data.size(0) == B_t && q_data.size(1) == Q_t && q_data.size(2) == A_t,
               "shape of q_data in gating attention not match bqa");
    AT_ASSERTM(query_w.size(0) == A_t && query_w.size(1) == H_t && query_w.size(2) == C_t,
               "shape of query_w in gating attention not match bqa");
    AT_ASSERTM(m_data.size(0) == B_t && m_data.size(1) == K_t && m_data.size(2) == M_t,
               "shape of m_data in gating attention not match bqa");
    AT_ASSERTM(key_w.size(0) == M_t && key_w.size(1) == H_t && key_w.size(2) == C_t,
               "shape of key_w in gating attention not match bqa");
    AT_ASSERTM(value_w.size(0) == M_t && value_w.size(1) == H_t && value_w.size(2) == C_t,
               "shape of value_w in gating attention not match bqa");
    AT_ASSERTM((bias.size(0) == B_t && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t) ||
                   (bias.size(0) == 1 && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t),
               "shape of bias in gating attention not match bqa");
    AT_ASSERTM((nonbatched_bias.size(0) == 0) ||
                   (nonbatched_bias.size(0) == H_t && nonbatched_bias.size(1) == Q_t && nonbatched_bias.size(2) == K_t),
               "shape of nonbatched_bias in gating attention not match bqa");
    AT_ASSERTM(gating_w.size(0) == 0 || (gating_w.size(0) == A_t && gating_w.size(1) == H_t && gating_w.size(2) == V_t),
               "shape of gating_w in gating attention not match bqa");
    AT_ASSERTM(gating_b.size(0) == 0 || (gating_b.size(0) == H_t && gating_b.size(1) == V_t),
               "shape of gating_b in gating attention not match bqa");
    AT_ASSERTM(output_w.size(0) == H_t && output_w.size(1) == C_t && output_w.size(2) == O_t,
               "shape of output_w in gating attention not match bqa");
    AT_ASSERTM(output_b.size(0) == O_t, "shape of output_b in gating attention not match bqa");

    fprintf(stderr, "gating attention argv: %ld %ld %ld %ld %ld %ld %ld %ld\n", B_t, Q_t, A_t, H_t, C_t, V_t, O_t, K_t);
    TIMER_ST();

    q_data = (q_data).contiguous();
    m_data = (m_data).contiguous();
    bias = (bias).contiguous();
    if (nonbatched_bias.size(0) > 0)
    {
        nonbatched_bias = (nonbatched_bias).contiguous();
    }
    query_w = (query_w).contiguous();
    key_w = (key_w).contiguous();
    value_w = (value_w).contiguous();
    gating_w = (gating_w).contiguous();
    gating_b = (gating_b).contiguous();
    output_w = (output_w).contiguous();
    output_b = (output_b).contiguous();

    auto q_data_ptr = get_ptr<T>(q_data);
    auto m_data_ptr = get_ptr<T>(m_data);
    auto bias_ptr = get_ptr<float>(bias);
    auto nonbatched_bias_ptr = nonbatched_bias.size(0) > 0 ? get_ptr<float>(nonbatched_bias) : nullptr;
    auto query_w_ptr = get_ptr<T>(query_w);
    auto key_w_ptr = get_ptr<T>(key_w);
    auto value_w_ptr = get_ptr<T>(value_w);
    auto gating_w_ptr = get_ptr<T>(gating_w);
    auto gating_b_ptr = get_ptr<T>(gating_b);
    auto output_w_ptr = get_ptr<T>(output_w);
    auto output_b_ptr = get_ptr<T>(output_b);
    TIMER_ED();
    TIMER_LOG("contiguous");
    TIMER_ST();

    // if (!do_gating)
    // {
    //     #define STR1(s) #s
    //     #define STR2(s) STR1(s)
    //     FILE* f;
    //     #define DUMP(name, len) \
    //     f = fopen( STR2(name)  ".bin", "wb"); \
    //     fwrite(name ## _ptr, len, sizeof(* name ## _ptr), f); \
    //     fclose(f);
    //     DUMP(q_data, B_t*Q_t*A_t)
    //     DUMP(m_data, B_t*Q_t*M_t)
    //     DUMP(bias, K_t)
    //     if(nonbatched_bias_ptr)
    //         DUMP(nonbatched_bias, B_t*K_t)
    //     DUMP(query_w, A_t*H_t*C_t)
    //     DUMP(key_w, M_t*H_t*C_t)
    //     DUMP(value_w, M_t*H_t*C_t)
    //     DUMP(output_w, C_t*H_t*O_t)
    //     DUMP(output_b, O_t)
    // }

    auto q = TensorWrapper({B_t, round_up(Q_t, 2 * svcnt<int>()), H_t, C_t}, get_dtype<T>());
    // auto q_ptr = new T[B_t*Q_t*H_t*C_t];
    auto q_ptr = get_ptr<T>(q);
    // memset(q_ptr, 0, sizeof(T) * B_t * round_up(Q_t, 2 * svcnt<int>()) * H_t * C_t);
    auto k = TensorWrapper({B_t, round_up(K_t, 2 * svcnt<int>()), H_t, C_t}, get_dtype<T>());
    // auto v_ptr = new T[B_t*K_t*H_t*C_t];
    auto k_ptr = get_ptr<T>(k);
    // memset(k_ptr, 0, sizeof(T) * B_t * round_up(K_t, 2 * svcnt<int>()) * H_t * C_t);
    auto v = TensorWrapper({B_t, round_up(K_t, 2), H_t, round_up(C_t, 2 * svcnt<int>())}, get_dtype<T>());
    // auto k_ptr = new T[B_t*K_t*H_t*C_t];
    auto v_ptr = get_ptr<T>(v);
    // memset(v_ptr, 0, sizeof(T) * B_t * K_t * H_t * round_up(C_t, 2 * svcnt<int>()));
    int omp_threads = omp_get_max_threads();
    bool use_sme = false;
    BlasSetNumThreads(1);
    TIMER_ED();
    TIMER_LOG("allocation");
    auto start = std::chrono::high_resolution_clock::now();
    int64_t BLOCK_BQ = 64;
    using data_t = sme_input_t<T, use_int8>;
    if (Q_t == K_t && q_data_ptr == m_data_ptr && C_t <= 32)
    {
        constexpr int64_t za_tile_M = 2;
        constexpr int64_t za_tile_N = 2;
        const int svl_32 = svcnt<int>();

        data_t q_w_pack[round_up(A_t, way<data_t>()) * H_t * round_up(C_t, 32)];
        data_t k_w_pack[round_up(A_t, way<data_t>()) * H_t * round_up(C_t, 32)];
        data_t v_w_pack[round_up(A_t, way<data_t>()) * H_t * round_up(C_t, 32)];
        INT8_ONLY_ARRAY(float, q_w_scales, H_t);
        INT8_ONLY_ARRAY(float, k_w_scales, H_t);
        INT8_ONLY_ARRAY(float, v_w_scales, H_t);
        if constexpr (std::is_same_v<T, __fp16>)
        {
            use_sme = true;
#pragma omp parallel for
            for (int h = 0; h < H_t; ++h)
            {
                data_t *real_query_w_ptr, *real_key_w_ptr, *real_value_w_ptr;
                int64_t pack_ld;
                INT8_ONLY_ARRAY(int8_t, q_w_quan, (A_t * C_t));
                INT8_ONLY_ARRAY(int8_t, k_w_quan, (A_t * C_t));
                INT8_ONLY_ARRAY(int8_t, v_w_quan, (A_t * C_t));
                if constexpr (use_int8)
                {
                    q_w_scales[h] =
                        quantize_per_tensor_fp16_to_int8(query_w_ptr + h * C_t, A_t, C_t, H_t * C_t, C_t, q_w_quan);
                    k_w_scales[h] =
                        quantize_per_tensor_fp16_to_int8(key_w_ptr + h * C_t, A_t, C_t, H_t * C_t, C_t, k_w_quan);
                    v_w_scales[h] =
                        quantize_per_tensor_fp16_to_int8(value_w_ptr + h * C_t, A_t, C_t, H_t * C_t, C_t, v_w_quan);
                    real_query_w_ptr = q_w_quan;
                    real_key_w_ptr = k_w_quan;
                    real_value_w_ptr = v_w_quan;
                    pack_ld = C_t;
                }
                else
                {
                    real_query_w_ptr = query_w_ptr + h * C_t;
                    real_key_w_ptr = key_w_ptr + h * C_t;
                    real_value_w_ptr = value_w_ptr + h * C_t;
                    pack_ld = H_t * C_t;
                }
                pack_to_sme(real_query_w_ptr,
                            q_w_pack + h * round_up(A_t, 2) * round_up(C_t, 32),
                            A_t,
                            C_t,
                            za_tile_M,
                            za_tile_N,
                            svl_32,
                            way<data_t>(),
                            pack_ld,
                            true);
                pack_to_sme(real_key_w_ptr,
                            k_w_pack + h * round_up(A_t, 2) * round_up(C_t, 32),
                            A_t,
                            C_t,
                            za_tile_M,
                            za_tile_N,
                            svl_32,
                            way<data_t>(),
                            pack_ld,
                            true);
                pack_to_sme(real_value_w_ptr,
                            v_w_pack + h * round_up(A_t, 2) * round_up(C_t, 32),
                            A_t,
                            C_t,
                            za_tile_M,
                            za_tile_N,
                            svl_32,
                            way<data_t>(),
                            pack_ld,
                            true);
            }
        }
        int64_t BLOCK_BQ = 64;
#pragma omp parallel for
        // for (int64_t bq = 0; bq < B_t * Q_t; bq += BLOCK_BQ)
        for (int64_t b = 0; b < B_t; ++b)
        {
            for (int64_t q = 0; q < Q_t; q += BLOCK_BQ)
            {
                int64_t bq = b * Q_t + q;
                // int64_t in_block_bq = std::min(BLOCK_BQ, B_t * Q_t - bq);
                int64_t in_block_bq = std::min(BLOCK_BQ, Q_t - q);
                if constexpr (std::is_same_v<__fp16, T>)
                {
                    data_t q_data_pack[BLOCK_BQ * round_up(A_t, way<data_t>())];
                    data_t *pack_q_data_src;

                    INT8_ONLY_ARRAY(int8_t, q_data_quan, BLOCK_BQ *A_t);
                    float32_t q_data_scale;
                    if constexpr (use_int8)
                    {
                        q_data_scale = quantize_per_tensor_fp16_to_int8(
                            q_data_ptr + bq * A_t, in_block_bq, A_t, A_t, A_t, q_data_quan);
                        pack_q_data_src = q_data_quan;
                    }
                    else
                    {
                        pack_q_data_src = q_data_ptr + bq * A_t;
                    }
                    pack_to_sme(pack_q_data_src,
                                q_data_pack,
                                in_block_bq,
                                A_t,
                                za_tile_M,
                                za_tile_N,
                                svl_32,
                                way<data_t>(),
                                A_t,
                                false);
                    for (int h = 0; h < H_t; ++h)
                    {
                        float scale_q = q_w_scales[h] * q_data_scale;
                        float scale_k = k_w_scales[h] * q_data_scale;
                        float scale_v = v_w_scales[h] * q_data_scale;
                        gemm_sme<za_tile_M, za_tile_N, M_TILE, data_t, T, ElementWiseMul<use_int8>>(
                            in_block_bq,
                            C_t,
                            A_t,
                            (T)(1. / sqrt(key_dim)),
                            q_data_pack,
                            -1,
                            q_w_pack + h * round_up(A_t, way<data_t>()) * round_up(C_t, 32),
                            -1,
                            (T)0,
                            q_ptr + b * round_up(Q_t, 2 * svcnt<int>()) * H_t * C_t +
                                h * round_up(Q_t, 2 * svcnt<int>()) * C_t + q * C_t,
                            C_t,
                            &scale_q);
                        gemm_sme<za_tile_M, za_tile_N, M_TILE, data_t, T, ElementWiseMul<use_int8>>(
                            in_block_bq,
                            C_t,
                            A_t,
                            (T)(1.),
                            q_data_pack,
                            -1,
                            k_w_pack + h * round_up(A_t, way<data_t>()) * round_up(C_t, 32),
                            -1,
                            (T)0,
                            k_ptr + b * round_up(Q_t, 2 * svcnt<int>()) * H_t * C_t +
                                h * round_up(Q_t, 2 * svcnt<int>()) * C_t + q * C_t,
                            C_t,
                            &scale_k);
                        gemm_sme<za_tile_M, za_tile_N, N_TILE, data_t, T, ElementWiseMul<use_int8>>(
                            in_block_bq,
                            C_t,
                            A_t,
                            (T)(1.),
                            q_data_pack,
                            -1,
                            v_w_pack + h * round_up(A_t, way<data_t>()) * round_up(C_t, 32),
                            -1,
                            (T)0,
                            v_ptr + b * round_up(Q_t, 2) * H_t * round_up(C_t, 2 * svcnt<int>()) +
                                h * round_up(Q_t, 2) * round_up(C_t, 2 * svcnt<int>()) +
                                q * round_up(C_t, 2 * svcnt<int>()),
                            C_t,
                            &scale_v);
                    }
                    // gemm(CblasRowMajor,
                    //      CblasNoTrans,
                    //      CblasNoTrans,
                    //      std::min(BLOCK_BQ, B_t * Q_t - bq),
                    //      H_t * C_t,
                    //      M_t,
                    //      (T)1.,
                    //      m_data_ptr + bq * M_t,
                    //      M_t,
                    //      value_w_ptr,
                    //      H_t * C_t,
                    //      (T)0,
                    //      v_ptr + bq * H_t * C_t,
                    //  H_t * C_t);
                }
                else
                {
                    gemm(CblasRowMajor,
                         CblasNoTrans,
                         CblasNoTrans,
                         in_block_bq,
                         H_t * C_t,
                         A_t,
                         (T)(1. / sqrt(key_dim)),
                         q_data_ptr + bq * A_t,
                         A_t,
                         query_w_ptr,
                         H_t * C_t,
                         (T)0,
                         q_ptr + bq * H_t * C_t,
                         H_t * C_t);

                    gemm(CblasRowMajor,
                         CblasNoTrans,
                         CblasNoTrans,
                         in_block_bq,
                         H_t * C_t,
                         M_t,
                         (T)1.,
                         m_data_ptr + bq * M_t,
                         M_t,
                         key_w_ptr,
                         H_t * C_t,
                         (T)0,
                         k_ptr + bq * H_t * C_t,
                         H_t * C_t);

                    gemm(CblasRowMajor,
                         CblasNoTrans,
                         CblasNoTrans,
                         in_block_bq,
                         H_t * C_t,
                         M_t,
                         (T)1.,
                         m_data_ptr + bq * M_t,
                         M_t,
                         value_w_ptr,
                         H_t * C_t,
                         (T)0,
                         v_ptr + bq * H_t * C_t,
                         H_t * C_t);
                }
            }
        }
    }
    else
    {
        int64_t BLOCK_BK = 64;
#pragma omp parallel for
        for (int64_t bq = 0; bq < B_t * Q_t; bq += BLOCK_BQ)
        {
            int64_t in_block_bq = std::min(BLOCK_BQ, B_t * Q_t - bq);
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 in_block_bq,
                 H_t * C_t,
                 A_t,
                 (T)(1. / sqrt(key_dim)),
                 q_data_ptr + bq * A_t,
                 A_t,
                 query_w_ptr,
                 H_t * C_t,
                 (T)0,
                 q_ptr + bq * H_t * C_t,
                 H_t * C_t);
        }
#pragma omp parallel for
        for (int64_t bk = 0; bk < B_t * K_t; bk += BLOCK_BK)
        {
            int64_t in_block_bk = std::min(BLOCK_BK, B_t * K_t - bk);
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 in_block_bk,
                 H_t * C_t,
                 M_t,
                 (T)1.,
                 m_data_ptr + bk * M_t,
                 M_t,
                 key_w_ptr,
                 H_t * C_t,
                 (T)0,
                 k_ptr + bk * H_t * C_t,
                 H_t * C_t);

            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 in_block_bk,
                 H_t * C_t,
                 M_t,
                 (T)1.,
                 m_data_ptr + bk * M_t,
                 M_t,
                 value_w_ptr,
                 H_t * C_t,
                 (T)0,
                 v_ptr + bk * H_t * C_t,
                 H_t * C_t);
        }
    }
    CHECK_FP(value_w_ptr, M_t * H_t * C_t);
    CHECK_FP(q_ptr, B_t * Q_t * H_t * C_t);
    CHECK_FP(k_ptr, B_t * K_t * H_t * C_t);
    CHECK_FP(v_ptr, B_t * K_t * H_t * C_t);

    // #pragma omp parallel sections
    // {
    //     #pragma omp section
    //     {
    //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*Q_t, H_t*C_t,
    //         A_t, (T)(1./sqrt(key_dim)),
    //             q_data_ptr, A_t, query_w_ptr,
    //             H_t*C_t, (T)0, q_ptr, H_t*C_t);
    //     }

    //     #pragma omp section
    //     {
    //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t,
    //         A_t, (T)1.,
    //             m_data_ptr, A_t, key_w_ptr,
    //             H_t*C_t, (T)0, k_ptr, H_t*C_t);
    //     }

    //     #pragma omp section
    //     {
    //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t,
    //         A_t, (T)1.,
    //             m_data_ptr, A_t, value_w_ptr,
    //             H_t*C_t, (T)0, v_ptr, H_t*C_t);
    //     }
    // }
    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> elapsed = end - start;
    fprintf(stderr, "[INFO] pass q,k,v: %lf\n", elapsed.count());

    // auto logits = TensorWrapper({B_t, H_t, Q_t, K_t}, get_dtype<T>());
    // auto logits_fp32 = TensorWrapper({B_t, H_t, Q_t, K_t}, get_dtype<float>());
    // auto logits_ptr = new T[B_t* H_t* Q_t*K_t];
    // auto logits_ptr = get_ptr<T>(logits);
    // auto logits_fp32_ptr =get_ptr<float>(logits_fp32);
    ed0 = std::chrono::high_resolution_clock::now();
    elapsed0 = ed0 - st0;
    fprintf(stderr, "[INFO] total %d time: %lf ms\n", __LINE__, elapsed0.count());

    BlasSetNumThreads(1);
    TIMER_ST()
    // bqhc,bkhc->bhqk
    std::vector<TimerStats> thread_stats(omp_get_max_threads());
    auto weighted_avg = TensorWrapper({B_t, Q_t, H_t, C_t}, get_dtype<T>());
    auto weighted_avg_ptr = get_ptr<T>(weighted_avg);
    auto packed_nonbatched_bias = (nonbatched_bias_ptr && use_sme)
                                      ? TensorWrapper({H_t, round_up(Q_t, 32), round_up(K_t, 2)}, get_dtype<T>())
                                      : TensorWrapper(nonbatched_bias);
    auto packed_nonbatched_bias_ptr = (nonbatched_bias_ptr && use_sme) ? get_ptr<T>(packed_nonbatched_bias) : nullptr;
    if (use_sme && packed_nonbatched_bias_ptr)
    {
#pragma omp parallel for
        for (int i = 0; i < H_t; ++i)
        {
            pack_to_sme(nonbatched_bias_ptr + i * Q_t * K_t,
                        packed_nonbatched_bias_ptr + i * round_up(Q_t, 32) * round_up(K_t, 2),
                        Q_t,
                        K_t,
                        2,
                        2,
                        svcnt<int>(),
                        way<__fp16>(),
                        K_t,
                        false);
        }
    }
    TIMER_ED()
    TIMER_LOG("pack nonbatched bias")
    fprintf(stderr, "use_sme: %d\n", use_sme);
    ed0 = std::chrono::high_resolution_clock::now();
    elapsed0 = ed0 - st0;
    fprintf(stderr, "[INFO] total %d time: %lf ms\n", __LINE__, elapsed0.count());

    // TensorWrapper logits_fp32({B_t, H_t, Q_t, round_up(K_t, 2)}, get_dtype<float>());
    // auto logits_fp32_ptr = get_ptr<float>(logits_fp32);
    start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for collapse(2)
    for (int64_t i = 0; i < B_t; ++i)
    {
        for (int64_t j = 0; j < H_t; ++j)
        {
            int tid = omp_get_thread_num();
            TimerStats &stats = thread_stats[tid];

            constexpr int64_t BLOCK_Q = 32;
            constexpr int64_t BLOCK_K = 64;
            for (int q = 0; q < Q_t; q += BLOCK_Q)
            {
                auto t_start = Clock::now();
                int in_block_q = std::min(BLOCK_Q, Q_t - q);

                float tmp_logits_fp32[BLOCK_Q * round_up(K_t, 2)];
                // memset(tmp_logits_fp32, 0, sizeof(float) * BLOCK_Q * round_up(K_t, 2));
                float *tmp_logits_fp32_ptr = (float *)tmp_logits_fp32;
                // float *tmp_logits_fp32_ptr = logits_fp32_ptr + i * H_t * Q_t * round_up(K_t, 2) +
                //                              j * Q_t * round_up(K_t, 2) + q * round_up(K_t, 2);
                T *tmp_logits_fp16_ptr = (T *)tmp_logits_fp32_ptr;
                T logits[BLOCK_Q * div_up(K_t, 2) * 2];
                T *logits_ptr = (T *)logits;
                // memset(logits_ptr, 0, sizeof(T) * BLOCK_Q * div_up(K_t, 2) * 2);

                // Bias Copy
                t_start = Clock::now();
                if (!use_sme)
                {
                    if (bias.size(0) == B_t)
                    {
                        for (int u = 0; u < in_block_q; ++u)
                        {
                            memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr + i * K_t, sizeof(*bias_ptr) * K_t);
                        }
                        // CHECK_FP(bias_ptr + i * K_t, K_t);
                    }
                    else
                    {
                        for (int u = 0; u < in_block_q; ++u)
                        {
                            memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr, sizeof(*bias_ptr) * K_t);
                        }
                        // CHECK_FP(bias_ptr, K_t);
                    }
                }
                stats.bias_copy_time += Duration(Clock::now() - t_start).count();
                if (use_sme && packed_nonbatched_bias_ptr)
                {
                    t_start = Clock::now();
                    memcpy(tmp_logits_fp32_ptr,
                           packed_nonbatched_bias_ptr + j * round_up(Q_t, 32) * round_up(K_t, 2) + q * round_up(K_t, 2),
                           sizeof(T) * round_up(in_block_q, 32) * round_up(K_t, 2));
                    stats.nonbatched_bias_time += Duration(Clock::now() - t_start).count();
                }
                // CHECK_FP(tmp_logits_fp32_ptr, round_up(in_block_q, 32) * round_up(K_t, 2));
                float softmax_buffer[BLOCK_Q * 2];
                SoftmaxMTileStage1Argv argv(K_t, bias.size(0) == B_t ? bias_ptr + i * K_t : bias_ptr, softmax_buffer);

                // GEMM
                t_start = Clock::now();
                if (use_sme)
                {
                    if constexpr (std::is_same_v<T, __fp16> && !use_int8)
                    // if constexpr (std::is_same_v<T, __fp16>)
                    {
                        // T q_pack[BLOCK_Q * C_t];
                        // T k_pack[round_up(K_t, 32) * C_t];
                        // pack_to_sme(q_ptr + i * Q_t * H_t * C_t + j * C_t + q * C_t * H_t,
                        //             q_pack,
                        //             in_block_q,
                        //             C_t,
                        //             2,
                        //             2,
                        //             svcnt<int>(),
                        //             way<T>(),
                        //             H_t * C_t,
                        //             false);
                        // pack_to_sme(k_ptr + i * K_t * H_t * C_t + j * C_t,
                        //             k_pack,
                        //             K_t,
                        //             C_t,
                        //             2,
                        //             2,
                        //             svcnt<int>(),
                        //             way<T>(),
                        //             H_t * C_t,
                        //             false);
                        // gemm_sme<2, 2, ROW_MAJOR>(
                        //     in_block_q, K_t, C_t, (T)1., q_pack, -1, k_pack, -1, (T)1., &tmp_logits_fp32_ptr[0], K_t);

                        gemm_sme<2, 2, M_TILE, T, T>(in_block_q,
                                                     K_t,
                                                     C_t,
                                                     (T)1.,
                                                     q_ptr + i * round_up(Q_t, 2 * svcnt<int>()) * H_t * C_t +
                                                         j * round_up(Q_t, 2 * svcnt<int>()) * C_t + q * C_t,
                                                     -1,
                                                     k_ptr + i * round_up(K_t, 2 * svcnt<int>()) * H_t * C_t +
                                                         j * round_up(K_t, 2 * svcnt<int>()) * C_t,
                                                     -1,
                                                     packed_nonbatched_bias_ptr ? (T)1. : 0,
                                                     &tmp_logits_fp16_ptr[0],
                                                     K_t,
                                                     &argv);
                        // CHECK_FP(tmp_logits_fp32_ptr, in_block_q * round_up(K_t, 2));
                        // CHECK_FP(tmp_logits_fp32_ptr, round_up(in_block_q, 32) * round_up(K_t, 2));
                    }
                    else if constexpr (std::is_same_v<T, __fp16> && use_int8)
                    {
                        int8_t q_pack[BLOCK_Q * round_up(C_t, 4)];
                        int8_t k_pack[round_up(K_t, SVL_sx2) * round_up(C_t, 4)];

                        float32_t q_scale = quantize_per_tensor_fp16_to_int8_continuous(
                            q_ptr + i * round_up(Q_t, 2 * svcnt<int>()) * H_t * C_t +
                                j * round_up(Q_t, 2 * svcnt<int>()) * C_t + q * C_t,
                            q_pack,
                            BLOCK_Q * round_up(C_t, 4),
                            in_block_q,
                            round_up(C_t, 4));
                        // float32_t q_scale = 1.0f;
                        float32_t k_scale = quantize_per_tensor_fp16_to_int8_continuous(
                            k_ptr + i * round_up(K_t, 2 * svcnt<int>()) * H_t * C_t +
                                j * round_up(K_t, 2 * svcnt<int>()) * C_t,
                            k_pack,
                            round_up(K_t, SVL_sx2) * round_up(C_t, 4),
                            in_block_q,
                            round_up(C_t, 4));
                        // float32_t k_scale = 1.0f;
                        float32_t scale = q_scale * k_scale;
                        gemm_sme<2, 2, M_TILE, int8_t, T, ElementWiseMul<true>>(in_block_q,
                                                                                K_t,
                                                                                C_t,
                                                                                (T)1.,
                                                                                q_pack,
                                                                                -1,
                                                                                k_pack,
                                                                                -1,
                                                                                packed_nonbatched_bias_ptr ? (T)1. : 0,
                                                                                &tmp_logits_fp16_ptr[0],
                                                                                K_t,
                                                                                &scale);
                    }
                }
                else
                {
                    gemm32(CblasRowMajor,
                           CblasNoTrans,
                           CblasTrans,
                           in_block_q,
                           K_t,
                           C_t,
                           (T)1.,
                           &q_ptr[i * Q_t * H_t * C_t + j * C_t + q * C_t * H_t],
                           C_t * H_t,
                           &k_ptr[i * K_t * H_t * C_t + j * C_t],
                           C_t * H_t,
                           (T)1.,
                           &tmp_logits_fp32_ptr[0],
                           K_t);
                }
                stats.gemm_time += Duration(Clock::now() - t_start).count();

                // Non-batched Bias Add
                if (nonbatched_bias_ptr && !use_sme)
                {
                    t_start = Clock::now();
                    for (int64_t u = 0; u < in_block_q * K_t; ++u)
                    {
                        tmp_logits_fp32_ptr[u] += nonbatched_bias_ptr[j * Q_t * K_t + q * K_t + u];
                    }
                    stats.nonbatched_bias_time += Duration(Clock::now() - t_start).count();
                }
                // CHECK_FP(tmp_logits_fp32_ptr, round_up(in_block_q, 32) * round_up(K_t, 2));
                // float pack_logits_fp32[BLOCK_Q * div_up(K_t, 2) * 2];
                if (use_sme)
                {
                    // pack_to_sme(tmp_logits_fp32_ptr,
                    //             pack_logits_fp32,
                    //             in_block_q,
                    //             K_t,
                    //             2,
                    //             2,
                    //             svcnt<int>(),
                    //             way<__fp16>(),
                    //             K_t,
                    //             false);
                    // CHECK_FP(pack_logits_fp32, round_up(in_block_q, 32) * div_up(K_t, 2) * 2);
                }

                // Softmax + Store
                t_start = Clock::now();
                if constexpr (std::is_same_v<T, __fp16>)
                {
                    if (use_sme)
                    {
                        auto cur_bias_ptr = bias.size(0) == B_t ? bias_ptr + i * K_t : bias_ptr;
                        // sve_softmax_16_M_tile(in_block_q, K_t, pack_logits_fp32, logits_ptr, cur_bias_ptr);
                        sve_softmax_16_M_tile_online(
                            in_block_q, K_t, tmp_logits_fp16_ptr, tmp_logits_fp16_ptr, cur_bias_ptr);
                        logits_ptr = tmp_logits_fp16_ptr;
                    }
                    else
                    {
                        sve_softmax_16(in_block_q, K_t, tmp_logits_fp32_ptr, logits_ptr);
                    }
                }
                else if constexpr (std::is_same_v<T, float>)
                {
                    sve_softmax(in_block_q, K_t, tmp_logits_fp32_ptr);
                    memcpy(logits_ptr, tmp_logits_fp32_ptr, sizeof(float) * in_block_q * K_t);
                }
                else
                {
                    std::cerr << __FILE__ << ":" << __LINE__ << " unsupported type\n";
                    throw nullptr;
                }
                CHECK_FP(logits_ptr, round_up(in_block_q, 32) * round_up(K_t, 2));
                stats.softmax_time += Duration(Clock::now() - t_start).count();
                t_start = Clock::now();
                if (use_sme)
                {
                    if constexpr (std::is_same_v<__fp16, T>)
                    {
                        // T logits_pack[BLOCK_Q * div_up(K_t, 2) * 2];
                        // T v_pack[div_up(K_t, 2) * div_up(C_t, 2 * 16) * 2 * 16 * 2];
                        // pack_to_sme(logits_ptr, logits_pack, in_block_q, K_t, 2, 2, svcnt<int>(), way<T>(), K_t, false);
                        // if (packed_nonbatched_bias_ptr)
                        // {
                        //     for (int u = 0; u < BLOCK_Q * div_up(K_t, 2) * 2; ++u)
                        //     {
                        //         logits_pack[u] += packed_nonbatched_bias_ptr[j * round_up(Q_t, 32) * round_up(K_t, 2) +
                        //                                                      q * round_up(K_t, 2) + u];
                        //     }
                        // }
                        // pack_to_sme(v_ptr + i * K_t * H_t * C_t + j * C_t,
                        //             v_pack,
                        //             K_t,
                        //             C_t,
                        //             2,
                        //             2,
                        //             svcnt<int>(),
                        //             way<T>(),
                        //             H_t * C_t,
                        //             true);
                        gemm_sme<2, 2, ROW_MAJOR>(in_block_q,
                                                  C_t,
                                                  K_t,
                                                  (T)1.,
                                                  logits_ptr,
                                                  //   logits_pack,
                                                  -1,
                                                  v_ptr + i * round_up(K_t, 2) * H_t * round_up(C_t, svcnt<int>() * 2) +
                                                      j * round_up(K_t, 2) * round_up(C_t, 2 * svcnt<int>()),
                                                  // v_pack,
                                                  -1,
                                                  (T)0.,
                                                  &weighted_avg_ptr[i * Q_t * H_t * C_t + j * C_t + q * H_t * C_t],
                                                  H_t * C_t);
                        // CHECK_FP(weighted_avg_ptr + i * Q_t * H_t * C_t + j * C_t + q * H_t * C_t,
                        //          in_block_q * H_t * C_t);
                    }
                }
                else
                {
                    gemm(CblasRowMajor,
                         CblasNoTrans,
                         CblasNoTrans,
                         in_block_q,
                         C_t,
                         K_t,
                         (T)1.,
                         //  &weights_ptr[i * H_t * Q_t * K_t + j * Q_t * K_t],
                         logits,
                         K_t,
                         &v_ptr[i * K_t * H_t * C_t + j * C_t],
                         C_t * H_t,
                         (T)0.,
                         &weighted_avg_ptr[i * Q_t * H_t * C_t + j * C_t + q * H_t * C_t],
                         H_t * C_t);
                }

                stats.v_time += Duration(Clock::now() - t_start).count();
            }
        }
    }
    CHECK_FP(weighted_avg_ptr, B_t * Q_t * H_t * C_t);
    end = std::chrono::high_resolution_clock::now();
    elapsed = (end - start);
    int tid = 0;
    std::cerr << "===== Timing Summary per Thread =====\n";
    for (auto &s : thread_stats)
    {
        std::cerr << "[Thread " << tid << "]\n"
                  << "  Bias copy time       : " << s.bias_copy_time << " ms\n"
                  << "  GEMM time            : " << s.gemm_time << " ms\n"
                  << "  Non-batched bias time: " << s.nonbatched_bias_time << " ms\n"
                  << "  Softmax + store time : " << s.softmax_time << " ms\n"
                  << "  weighted gemm time : " << s.v_time << " ms\n";
        tid++;
        break;
    }
    // 所有线程统计完毕后统一打印

    fprintf(stderr, "[INFO] pass logits: %lf\n", elapsed.count());

    // start = std::chrono::high_resolution_clock::now();
    // auto weights_ptr = logits_ptr;
    // fprintf(stderr, "[INFO] pass sigmoid: %lf\n", elapsed.count());
    // auto weighted_avg_ptr = new T[B_t*Q_t*H_t*C_t];
    //     auto weighted_avg = TensorWrapper({B_t, Q_t, H_t, C_t}, get_dtype<T>());
    //     auto weighted_avg_ptr = get_ptr<T>(weighted_avg);

    // #pragma omp parallel for
    //     for (int64_t i = 0; i < B_t; ++i)
    //     {
    //         for (int64_t j = 0; j < H_t; ++j)
    //         {
    //             omp_set_num_threads(1);
    //             gemm(CblasRowMajor,
    //                  CblasNoTrans,
    //                  CblasNoTrans,
    //                  Q_t,
    //                  C_t,
    //                  K_t,
    //                  (T)1.,
    //                  &weights_ptr[i * H_t * Q_t * K_t + j * Q_t * K_t],
    //                  K_t,
    //                  &v_ptr[i * K_t * H_t * C_t + j * C_t],
    //                  C_t * H_t,
    //                  (T)0.,
    //                  &weighted_avg_ptr[i * Q_t * H_t * C_t + j * C_t],
    //                  H_t * C_t);
    //         }
    //     }
    //     end = std::chrono::high_resolution_clock::now();
    //     elapsed = (end - start);
    //     fprintf(stderr, "[INFO] weighted gemm: %lf\n", elapsed.count());
    //     CHECK_FP(weighted_avg_ptr, B_t * Q_t * H_t * C_t);

    ed0 = std::chrono::high_resolution_clock::now();
    elapsed0 = ed0 - st0;
    fprintf(stderr, "[INFO] total %d time: %lf ms\n", __LINE__, elapsed0.count());
    BlasSetNumThreads(1);
    if (do_gating)
    {
        auto gate_values_ptr = new T[B_t * Q_t * H_t * V_t];

        start = std::chrono::high_resolution_clock::now();
        // #pragma omp parallel for
        //         for (int64_t i = 0; i < B_t * Q_t; ++i)
        //         {
        //             memcpy(gate_values_ptr + i * H_t * V_t, gating_b_ptr, sizeof(T) * H_t * V_t);
        //         }

#pragma omp parallel for
        for (int64_t bq = 0; bq < B_t * Q_t; bq += BLOCK_BQ)
        {
            int thread_id = omp_get_thread_num();
            for (int64_t i = 0; i < BLOCK_BQ; ++i)
            {
                memcpy(gate_values_ptr + i * H_t * V_t + thread_id * BLOCK_BQ * H_t * V_t,
                       gating_b_ptr,
                       sizeof(T) * H_t * V_t);
            }
            int64_t in_block_bq = std::min(BLOCK_BQ, B_t * Q_t - bq);
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 in_block_bq,
                 H_t * V_t,
                 A_t,
                 (T)1.,
                 q_data_ptr + bq * A_t,
                 A_t,
                 gating_w_ptr,
                 H_t * V_t,
                 (T)1.,
                 gate_values_ptr + thread_id * BLOCK_BQ * H_t * V_t,
                 H_t * V_t);
            sigmoid_serial(gate_values_ptr + thread_id * BLOCK_BQ * H_t * V_t, in_block_bq * H_t * V_t);
            for (int64_t i = 0; i < in_block_bq * H_t * V_t; ++i)
            {
                weighted_avg_ptr[i + bq * H_t * V_t] *= gate_values_ptr[i + thread_id * BLOCK_BQ * H_t * V_t];
            }
        }

        // start = std::chrono::high_resolution_clock::now();

        // // sigmoid
        // // #pragma omp parallel for
        // //         for (int64_t i = 0; i < B_t * Q_t * H_t * V_t; ++i)
        // //         {
        // //             gate_values_ptr[i] = (T)(1 / (1 + exp((float)-gate_values_ptr[i])));
        // //         }
        // sigmoid(gate_values_ptr, B_t * Q_t * H_t * V_t);
        // end = std::chrono::high_resolution_clock::now();
        // elapsed = (end - start);

        // fprintf(stderr, "[INFO] pass sigmoid: %lf\n", elapsed.count());
        // start = std::chrono::high_resolution_clock::now();
        omp_set_num_threads(omp_threads);

        // #pragma omp parallel for
        //         for (int64_t i = 0; i < B_t * Q_t * H_t * V_t; ++i)
        //         {
        //             weighted_avg_ptr[i] *= gate_values_ptr[i];
        //         }

        // end = std::chrono::high_resolution_clock::now();
        // elapsed = (end - start);

        // fprintf(stderr, "[INFO] pass weighted avg: %lf\n", elapsed.count());
        delete[] gate_values_ptr;
        end = std::chrono::high_resolution_clock::now();
        elapsed = (end - start);
        fprintf(stderr, "[INFO] pass gating gemm: %lf\n", elapsed.count());
    }
    ed0 = std::chrono::high_resolution_clock::now();
    elapsed0 = ed0 - st0;
    fprintf(stderr, "[INFO] total %d time: %lf ms\n", __LINE__, elapsed0.count());

    start = std::chrono::high_resolution_clock::now();

    auto output = TensorWrapper({B_t, Q_t, O_t}, get_dtype<T>());
    auto output_ptr = get_ptr<T>(output);
    CHECK_FP(weighted_avg_ptr, B_t * Q_t * H_t * C_t);

#pragma omp parallel for
    for (int64_t i = 0; i < B_t * Q_t; ++i)
    {
        memcpy(output_ptr + i * O_t, output_b_ptr, sizeof(T) * O_t);
    }

#pragma omp parallel for
    for (int64_t bq = 0; bq < B_t * Q_t; bq += BLOCK_BQ)
    {
        int64_t in_block_bq = std::min(B_t * Q_t - bq, BLOCK_BQ);
        gemm(CblasRowMajor,
             CblasNoTrans,
             CblasNoTrans,
             in_block_bq,
             O_t,
             H_t * C_t,
             (T)1.,
             weighted_avg_ptr + bq * H_t * C_t,
             H_t * C_t,
             output_w_ptr,
             O_t,
             (T)1.,
             output_ptr + bq * O_t,
             O_t);
    }

    end = std::chrono::high_resolution_clock::now();
    elapsed = (end - start);
    fprintf(stderr, "[INFO] pass output: %lf\n", elapsed.count());

    CHECK_FP(output_ptr, B_t * Q_t * O_t);
    BlasSetNumThreads(omp_threads);
    // delete [] q_ptr;
    // delete [] k_ptr;
    // delete [] v_ptr;
    // delete [] logits_ptr;
    // delete [] weighted_avg_ptr;
    ed0 = std::chrono::high_resolution_clock::now();
    elapsed0 = ed0 - st0;
    fprintf(stderr, "[INFO] total %d time: %lf ms\n", __LINE__, elapsed0.count());
    return output;
}
template TensorWrapper _fused_gating_attention_fwd<__bf16>(TensorWrapper q_data,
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
template TensorWrapper _fused_gating_attention_fwd<float>(TensorWrapper q_data,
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
template TensorWrapper _fused_gating_attention_fwd<__fp16>(TensorWrapper q_data,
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
template TensorWrapper _fused_gating_attention_fwd<__fp16, true>(TensorWrapper q_data,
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

template <typename T, typename ACT1 = T>
TensorWrapper _outer_product_mean_act(TensorWrapper left_act,  // [a,b,c]
                                      TensorWrapper right_act, // [a,d,e]
                                      TensorWrapper mask,      // [a, b, 1]
                                      TensorWrapper mask1,     // [b, d, 1]
                                      TensorWrapper output_w,  // [c,e,f]
                                      TensorWrapper output_b,  // [f]
                                      bool is_distributed)
{
    int rank = atoi(safe_getenv("RANK", "0"));
    int world_size = atoi(safe_getenv("WORLD_SIZE", "1"));
    bool do_gating = false; // for debug
    AT_ASSERTM(mask.size(2) == 1, "Shape of mask must be [b,d,1]");

    TIMER_SETUP()

    left_act = left_act.contiguous();
    right_act = right_act.contiguous();
    mask = mask.contiguous();
    // mask1 = mask1.contiguous();
    output_w = output_w.contiguous();
    output_b = output_b.contiguous();

    int64_t A_t = left_act.size(0);  // 5120
    int64_t B_t = left_act.size(1);  // 779
    int64_t C_t = left_act.size(2);  // 32
    int64_t D_t = right_act.size(1); // 779
    int64_t E_t = right_act.size(2); // 32
    int64_t F_t = output_w.size(2);  // 128

    auto left_act_ptr = get_ptr<T>(left_act);
    auto right_act_ptr = get_ptr<T>(right_act);
    auto mask_ptr = get_ptr<ACT1>(mask);
    // auto mask1_ptr = get_ptr<T>(mask1);
    auto output_w_ptr = get_ptr<ACT1>(output_w);
    auto output_b_ptr = get_ptr<ACT1>(output_b);

    auto act1 = TensorWrapper({B_t, D_t, C_t, E_t}, get_dtype<ACT1>());
    auto act2 = TensorWrapper({B_t, D_t, F_t}, get_dtype<ACT1>());

    auto act1_ptr = get_ptr<ACT1>(act1);
    auto act2_ptr = get_ptr<ACT1>(act2);

    // 'abc,ade->bdce'
    if constexpr (std::is_same_v<T, __fp16>)
    {
        // if constexpr (std::is_same_v<ACT1, __fp16>)
        {
            TensorWrapper packed_left_act = TensorWrapper({B_t, round_up(C_t, 32), round_up(A_t, 2)}, get_dtype<T>());
            TensorWrapper packed_right_act = TensorWrapper({D_t, round_up(E_t, 32), round_up(A_t, 2)}, get_dtype<T>());
            auto packed_left_act_ptr = get_ptr<T>(packed_left_act);
            auto packed_right_act_ptr = get_ptr<T>(packed_right_act);
            TIMER_ST()
#pragma omp parallel for
            for (int64_t i = 0; i < B_t; ++i)
            {
                pack_to_sme(left_act_ptr + i * C_t,
                            packed_left_act_ptr + i * round_up(C_t, 32) * round_up(A_t, 2),
                            A_t,
                            C_t,
                            2,
                            2,
                            svcnt<int>(),
                            way<T>(),
                            B_t * C_t,
                            true);
            }
#pragma omp parallel for
            for (int64_t i = 0; i < D_t; ++i)
            {
                pack_to_sme(right_act_ptr + i * E_t,
                            packed_right_act_ptr + i * round_up(E_t, 32) * round_up(A_t, 2),
                            A_t,
                            E_t,
                            2,
                            2,
                            svcnt<int>(),
                            way<T>(),
                            D_t * E_t,
                            true);
            }
            TIMER_ED()
            TIMER_LOG("pack left/right act")
            TIMER_ST()
#pragma omp parallel for collapse(2)
            for (int64_t i = 0; i < B_t; ++i)
            {
                // int64_t j = 0;
                for (int64_t j = 0; j < D_t; ++j)
                {
                    gemm_sme<2, 2, ROW_MAJOR>(C_t,
                                              E_t,
                                              A_t,
                                              (T)(1. / (A_t * D_t)),
                                              packed_left_act_ptr + i * round_up(C_t, 32) * round_up(A_t, 2),
                                              -1,
                                              packed_right_act_ptr + j * round_up(E_t, 32) * round_up(A_t, 2),
                                              -1,
                                              (T)0.,
                                              act1_ptr + i * D_t * C_t * E_t + j * C_t * E_t,
                                              E_t);
                }
            }
        }
    }
    else
    {
        TIMER_ST()
        if (A_t % 32 == 0)
        {
            constexpr int64_t U_t = 32;
            constexpr int64_t NUM_J_TILE = 32;

#pragma omp parallel for
            for (int i = 0; i < B_t; ++i)
            {
                for (int j0 = 0; j0 < NUM_J_TILE; ++j0)
                {
                    // T tmp_c[(D_t+NUM_J_TILE-1)/NUM_J_TILE*C_t*E_t] = {0};
                    for (int p = 0; p < A_t / U_t; ++p)
                    {
                        T tmp_a[U_t][32];
                        for (int u = 0; u < U_t; ++u)
                        {
                            for (int v = 0; v < 32; ++v)
                            {
                                tmp_a[u][v] = left_act_ptr[i * C_t + p * C_t * B_t * U_t + u * B_t * C_t + v];
                            }
                        }

                        // for (int j1 = 0; (D_t+1)/2*j0+j1 < D_t; ++j1)
                        // for (int j1 = 0; j1 < (D_t+1)/2; ++j1)
                        // for (int j1 = 0; (D_t+NUM_J_TILE-1)/NUM_J_TILE*j0+j1 < D_t; ++j1)
                        for (int j1 = 0; j1 < (D_t + NUM_J_TILE - 1) / NUM_J_TILE; ++j1)
                        // for (int j = 0; j < D_t; ++j)
                        {
                            int j = (D_t + NUM_J_TILE - 1) / NUM_J_TILE * j0 + j1;
                            if (j >= D_t)
                            {
                                break;
                            }
                            if (p == 0)
                            {
                                memset(act1_ptr + i * D_t * C_t * E_t + j * C_t * E_t, 0, sizeof(T) * C_t * E_t);
                            }
                            T tmp_b[U_t * E_t];
                            // T tmp_c[E_t*C_t];
                            for (int q = 0; q < U_t; ++q)
                            {
                                memcpy(&tmp_b[q * E_t],
                                       right_act_ptr + j * E_t + p * U_t * D_t * E_t + q * D_t * E_t,
                                       E_t * sizeof(T));
                            }
                            gemm(CblasRowMajor,
                                 CblasTrans,
                                 CblasNoTrans,
                                 C_t,
                                 E_t,
                                 U_t,
                                 (T)(1. / (A_t * D_t)),
                                 (T *)tmp_a,
                                 C_t,
                                 // right_act_ptr + j * E_t + p * U_t*D_t*E_t, D_t*E_t,
                                 tmp_b,
                                 E_t,
                                 (T)1.,
                                 act1_ptr + i * D_t * C_t * E_t + j * C_t * E_t,
                                 E_t
                                 // tmp_c + j1*C_t*E_t, E_t
                            );
                        }
                    }
                    // memcpy(act1_ptr + i*D_t*C_t*E_t + (D_t+NUM_J_TILE-1)/NUM_J_TILE*j0 * C_t*E_t,  tmp_c, (D_t+NUM_J_TILE-1)/NUM_J_TILE*C_t*E_t * sizeof(T));
                }
            }
        }
        else
        {
#pragma omp parallel for collapse(2)
            for (int i = 0; i < B_t; ++i)
            {
                for (int j = 0; j < D_t; ++j)
                {
                    omp_set_num_threads(1);
                    gemm(CblasRowMajor,
                         CblasTrans,
                         CblasNoTrans,
                         C_t,
                         E_t,
                         A_t,
                         (T)(1. / (A_t * D_t)),
                         left_act_ptr + i * C_t,
                         B_t * C_t,
                         right_act_ptr + j * E_t,
                         D_t * E_t,
                         (T)0.,
                         act1_ptr + i * D_t * C_t * E_t + j * C_t * E_t,
                         E_t);
                }
            }
        }
    }

    TIMER_ED()
    TIMER_LOG("act1")

    CHECK_FP(act1_ptr, B_t * D_t * C_t * E_t);

    TIMER_ST()
// 'bdce,cef->bdf'
#pragma omp parallel for
    for (int64_t i = 0; i < D_t * B_t; ++i)
    {
        memcpy(act2_ptr + i * F_t, output_b_ptr, sizeof(ACT1) * F_t);
    }

#pragma omp parallel for
    for (int64_t i = 0; i < B_t; ++i)
    {
        gemm(CblasRowMajor,
             CblasNoTrans,
             CblasNoTrans,
             D_t,
             F_t,
             C_t * E_t,
             (ACT1)1.,
             act1_ptr + i * D_t * C_t * E_t,
             C_t * E_t,
             output_w_ptr,
             F_t,
             (ACT1)(1. / (A_t * D_t)),
             act2_ptr + i * D_t * F_t,
             F_t);
    }

    CHECK_FP(act2_ptr, B_t * D_t * F_t);
    TIMER_ED()
    TIMER_LOG("act2")

    TIMER_ST()
    auto norm = TensorWrapper({B_t, D_t, 1}, get_dtype<ACT1>());
    auto norm_ptr = get_ptr<ACT1>(norm);
    BlasSetNumThreads(omp_get_max_threads());

    // abc,adc->bdc, but c == 1
    gemm(CblasRowMajor,
         CblasTrans,
         CblasNoTrans,
         B_t,
         D_t,
         A_t,
         (ACT1)1.,
         mask_ptr + rank * ((B_t + world_size - 1) / world_size),
         D_t,
         mask_ptr, // + rank * ((B_t + world_size - 1) / world_size),
         D_t,
         //  mask1_ptr,
         //  D_t,
         // mask_ptr, D_t,
         (ACT1)0.,
         norm_ptr,
         D_t);
    CHECK_FP(norm_ptr, B_t * D_t);

#pragma omp parallel for
    for (int64_t i = 0; i < B_t * D_t; ++i)
    {
        for (int j = 0; j < F_t; ++j)
        {
            act2_ptr[i * F_t + j] /= ((1e-3 + norm_ptr[i]) / (A_t * D_t));
        }
    }
    TIMER_ED()
    TIMER_LOG("norm")
    CHECK_FP(act2_ptr, B_t * D_t * F_t);
    return act2;
}

template <typename T>
TensorWrapper linear_sme(TensorWrapper x, TensorWrapper w, TensorWrapper b, bool x_packed, bool w_packed, bool b_packed)
{
}
template <typename T, bool use_int8 = false>
TensorWrapper _bmm(TensorWrapper a, TensorWrapper b, bool transpose)
{
    int64_t batch = a.size(0);
    int64_t m = transpose ? b.size(2) : a.size(1);
    int64_t n = transpose ? a.size(2) : b.size(1);
    int64_t k = transpose ? a.size(1) : a.size(2);
    a.contiguous();
    b.contiguous();
    auto c = TensorWrapper({batch, m, n}, get_dtype<T>());
    auto a_ptr = get_ptr<T>(a);
    auto b_ptr = get_ptr<T>(b);
    auto st = std::chrono::high_resolution_clock::now();
#pragma omp parallel for
    for (int64_t i = 0; i < batch; ++i)
    {
        if (!transpose)
        {
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasTrans,
                 m,
                 n,
                 k,
                 (T)1.,
                 a_ptr + i * m * k,
                 k,
                 b_ptr + i * n * k,
                 k,
                 (T)0.,
                 get_ptr<T>(c) + i * m * n,
                 n);
        }
        else
        {
            gemm(CblasRowMajor,
                 CblasTrans,
                 CblasNoTrans,
                 m,
                 n,
                 k,
                 (T)1.,
                 b_ptr + i * m * k,
                 m,
                 a_ptr + i * n * k,
                 n,
                 (T)0.,
                 get_ptr<T>(c) + i * m * n,
                 n);
        }
    }
    auto ed = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = ed - st;
    fprintf(stderr, "[INFO] batch_gemm %s: %lf ms\n", transpose ? "transpose" : "no transpose", elapsed.count());
    return c;
}
template <>
TensorWrapper _bmm<__fp16, true>(TensorWrapper a, TensorWrapper b, bool transpose)
{
    fprintf(stderr, "using _bmm<__fp16, true>\n");
    using T = __fp16;
    int64_t batch = a.size(0);
    int64_t m = transpose ? b.size(2) : a.size(1);
    int64_t n = transpose ? a.size(2) : b.size(1);
    int64_t k = transpose ? a.size(1) : a.size(2);
    a.contiguous();
    b.contiguous();
    auto c = TensorWrapper({batch, m, n}, get_dtype<T>());
    auto a_ptr = get_ptr<T>(a);
    auto b_ptr = get_ptr<T>(b);
    auto st = std::chrono::high_resolution_clock::now();
#pragma omp parallel for
    for (int64_t i = 0; i < batch; ++i)
    {
        if (!transpose)
        {
            auto *a_i8_ptr = new int8_t[m * k];
            auto *a_i8_pack_ptr = new int8_t[round_up(m, SVL_sx2) * round_up(k, 4)];
            auto *b_i8_ptr = new int8_t[n * k];
            auto *b_i8_pack_ptr = new int8_t[round_up(n, SVL_sx2) * round_up(k, 4)];
            float32_t scaleA = quantize_per_tensor_fp16_to_int8(a_ptr + i * m * k, m, k, k, k, a_i8_ptr);
            pack_to_sme(a_i8_ptr, a_i8_pack_ptr, m, k, 2, 2, SVL_s, 4, k, false);
            float32_t scaleB = quantize_per_tensor_fp16_to_int8(b_ptr + i * n * k, n, k, k, k, b_i8_ptr);
            pack_to_sme(b_i8_ptr, b_i8_pack_ptr, n, k, 2, 2, SVL_s, 4, k, false);
            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(
                m, n, k, (T)(1.), a_i8_pack_ptr, -1, b_i8_pack_ptr, -1, (T)0, get_ptr<T>(c) + i * m * n, n, &scale);
            delete[] a_i8_ptr;
            delete[] b_i8_ptr;
            delete[] a_i8_pack_ptr;
            delete[] b_i8_pack_ptr;
        }
        else
        {
            auto *a_i8_ptr = new int8_t[n * k];
            auto *a_i8_pack_ptr = new int8_t[round_up(n, SVL_sx2) * round_up(k, 4)];
            auto *b_i8_ptr = new int8_t[m * k];
            auto *b_i8_pack_ptr = new int8_t[round_up(m, SVL_sx2) * round_up(k, 4)];
            float32_t scaleA = quantize_per_tensor_fp16_to_int8(b_ptr + i * m * k, k, m, m, m, b_i8_ptr);
            pack_to_sme(b_i8_ptr, b_i8_pack_ptr, k, m, 2, 2, SVL_s, 4, m, true);
            float32_t scaleB = quantize_per_tensor_fp16_to_int8(a_ptr + i * n * k, k, n, n, n, a_i8_ptr);
            pack_to_sme(a_i8_ptr, a_i8_pack_ptr, k, n, 2, 2, SVL_s, 4, n, true);

            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(
                m, n, k, (T)(1.), b_i8_pack_ptr, -1, a_i8_pack_ptr, -1, (T)0, get_ptr<T>(c) + i * m * n, n, &scale);
            // gemm(CblasRowMajor,
            //      CblasTrans,
            //      CblasNoTrans,
            //      m,
            //      n,
            //      k,
            //      (T)1.,
            //      b_ptr + i * m * k,
            //      m,
            //      a_ptr + i * n * k,
            //      n,
            //      (T)0.,
            //      get_ptr<T>(c) + i * m * n,
            //      n);
            delete[] a_i8_ptr;
            delete[] b_i8_ptr;
            delete[] a_i8_pack_ptr;
            delete[] b_i8_pack_ptr;
        }
    }
    auto ed = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> elapsed = ed - st;
    fprintf(stderr, "[INFO] batch_gemm %s: %lf ms\n", transpose ? "transpose" : "no transpose", elapsed.count());
    return c;
}

template TensorWrapper _outer_product_mean_act<float>(TensorWrapper left_act,  // [a,b,c]
                                                      TensorWrapper right_act, // [a,d,e]
                                                      TensorWrapper mask,      // [a, b, 1]
                                                      TensorWrapper mask1,     // [b, d, 1]
                                                      TensorWrapper output_w,  // [c,e,f]
                                                      TensorWrapper output_b,  // [f]
                                                      bool is_distributed);
template TensorWrapper _outer_product_mean_act<__bf16>(TensorWrapper left_act,  // [a,b,c]
                                                       TensorWrapper right_act, // [a,d,e]
                                                       TensorWrapper mask,      // [a, b, 1]
                                                       TensorWrapper mask1,     // [b, d, 1]
                                                       TensorWrapper output_w,  // [c,e,f]
                                                       TensorWrapper output_b,  // [f]
                                                       bool is_distributed);
template TensorWrapper _outer_product_mean_act<__fp16>(TensorWrapper left_act,  // [a,b,c]
                                                       TensorWrapper right_act, // [a,d,e]
                                                       TensorWrapper mask,      // [a, b, 1]
                                                       TensorWrapper mask1,     // [b, d, 1]
                                                       TensorWrapper output_w,  // [c,e,f]
                                                       TensorWrapper output_b,  // [f]
                                                       bool is_distributed);
template TensorWrapper _outer_product_mean_act<__fp16, float>(TensorWrapper left_act,  // [a,b,c]
                                                              TensorWrapper right_act, // [a,d,e]
                                                              TensorWrapper mask,      // [a, b, 1]
                                                              TensorWrapper mask1,     // [b, d, 1]
                                                              TensorWrapper output_w,  // [c,e,f]
                                                              TensorWrapper output_b,  // [f]
                                                              bool is_distributed);
template void sigmoid<float>(float *v, int64_t len);
template void sigmoid<__bf16>(__bf16 *v, int64_t len);
template void sigmoid<__fp16>(__fp16 *v, int64_t len);
template TensorWrapper _bmm<float>(TensorWrapper a, TensorWrapper b, bool transpose);
template TensorWrapper _bmm<__bf16>(TensorWrapper a, TensorWrapper b, bool transpose);
template TensorWrapper _bmm<__fp16>(TensorWrapper a, TensorWrapper b, bool transpose);
template TensorWrapper _bmm<__fp16, true>(TensorWrapper a, TensorWrapper b, bool transpose);

template <typename T>
TensorWrapper _triangle_update(TensorWrapper act,
                               TensorWrapper mask,
                               TensorWrapper layer_norm_input_w,
                               TensorWrapper layer_norm_input_b,
                               TensorWrapper left_proj_w,
                               TensorWrapper left_proj_b,
                               TensorWrapper right_proj_w,
                               TensorWrapper right_proj_b,
                               TensorWrapper left_gate_w,
                               TensorWrapper left_gate_b,
                               TensorWrapper right_gate_w,
                               TensorWrapper right_gate_b,
                               TensorWrapper center_layer_norm_w,
                               TensorWrapper center_layer_norm_b,
                               TensorWrapper output_proj_w,
                               TensorWrapper output_proj_b,
                               TensorWrapper gating_w,
                               TensorWrapper gating_b,
                               bool is_distributed)
{
    auto act_ptr = get_ptr<T>(act);
    auto mask_ptr = get_ptr<T>(mask);
    auto layer_norm_input_w_ptr = get_ptr<T>(layer_norm_input_w);
    auto layer_norm_input_b_ptr = get_ptr<T>(layer_norm_input_b);
    auto left_proj_w_ptr = get_ptr<T>(left_proj_w);
    auto left_proj_b_ptr = get_ptr<T>(left_proj_b);
    auto right_proj_w_ptr = get_ptr<T>(right_proj_w);
    auto right_proj_b_ptr = get_ptr<T>(right_proj_b);
    auto left_gate_w_ptr = get_ptr<T>(left_gate_w);
    auto left_gate_b_ptr = get_ptr<T>(left_gate_b);
    auto right_gate_w_ptr = get_ptr<T>(right_gate_w);
    auto right_gate_b_ptr = get_ptr<T>(right_gate_b);
    auto center_layer_norm_w_ptr = get_ptr<T>(center_layer_norm_w);
    auto center_layer_norm_b_ptr = get_ptr<T>(center_layer_norm_b);
    auto output_proj_w_ptr = get_ptr<T>(output_proj_w);
    auto output_proj_b_ptr = get_ptr<T>(output_proj_b);
    auto gating_w_ptr = get_ptr<T>(gating_w);
    auto gating_b_ptr = get_ptr<T>(gating_b);
}

template <typename T, bool use_int8 = false>
TensorWrapper _linear_t(TensorWrapper input, TensorWrapper weight, TensorWrapper bias)
{
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    std::vector<long int> output_shape;
    int64_t M = 1;
    output_shape.push_back(weight.size(0));
    for (int i = 0; i < input.dim() - 1; ++i)
    {
        M *= input.size(i);
        output_shape.push_back(input.size(i));
    }
    int N = weight.size(0);
    int K = weight.size(1);

    auto output = TensorWrapper(output_shape, get_dtype<T>());

    auto input_ptr = get_ptr<T>(input);
    auto weight_ptr = get_ptr<T>(weight);
    auto bias_ptr = get_ptr<T>(bias);
    auto output_ptr = get_ptr<T>(output);

    TIMER_SETUP()
    TIMER_ST()
#pragma omp parallel for
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < M; ++j)
        {
            output_ptr[i * M + j] = bias_ptr[i];
        }
        // for (int j = 0; j < N; ++j)
        // {
        //     output_ptr[i*N+j] = bias_ptr[j];
        // }
    }
    TIMER_ED()
    TIMER_LOG("linear_t bias")

    TIMER_ST()
    int threads = omp_get_max_threads();
    int64_t M_block = (M + threads - 1) / threads;
#pragma omp parallel for
    for (int i = 0; i < threads; ++i)
    {
        int64_t real_M = std::min(M - i * M_block, M_block);
        omp_set_num_threads(1);
        if (real_M > 0)
        {
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasTrans,
                 N,
                 real_M,
                 K,
                 (T)1.,
                 weight_ptr,
                 K,
                 input_ptr + i * M_block * K,
                 K,
                 (T)1.,
                 output_ptr + i * M_block,
                 M);
        }
    }

    TIMER_ED()
    TIMER_LOG("linear_t gemm")

    return output;
}
template <>
TensorWrapper _linear_t<__fp16, true>(TensorWrapper input, TensorWrapper weight, TensorWrapper bias)
{
    using T = __fp16;
    fprintf(stderr, "_linear_t<__fp16, true>\n");
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    std::vector<long int> output_shape;
    int64_t M = 1;
    output_shape.push_back(weight.size(0));
    for (int i = 0; i < input.dim() - 1; ++i)
    {
        M *= input.size(i);
        output_shape.push_back(input.size(i));
    }
    int N = weight.size(0);
    int K = weight.size(1);

    auto output = TensorWrapper(output_shape, get_dtype<T>());

    auto input_ptr = get_ptr<T>(input);
    auto weight_ptr = get_ptr<T>(weight);
    auto bias_ptr = get_ptr<T>(bias);
    auto output_ptr = get_ptr<T>(output);

    TIMER_SETUP()
    TIMER_ST()
#pragma omp parallel for
    for (int i = 0; i < N; ++i)
    {
        for (int j = 0; j < M; ++j)
        {
            output_ptr[i * M + j] = bias_ptr[i];
        }
        // for (int j = 0; j < N; ++j)
        // {
        //     output_ptr[i*N+j] = bias_ptr[j];
        // }
    }
    TIMER_ED()
    TIMER_LOG("linear_t bias")

    TIMER_ST()
    int threads = omp_get_max_threads();
    int64_t M_block = (M + threads - 1) / threads;
#pragma omp parallel for
    for (int i = 0; i < threads; ++i)
    {
        int64_t real_M = std::min(M - i * M_block, M_block);
        omp_set_num_threads(1);
        if (real_M > 0)
        {
            auto *a_i8_ptr = new int8_t[N * K];
            auto *a_i8_pack_ptr = new int8_t[round_up(N, SVL_sx2) * round_up(K, 4)];
            auto *b_i8_ptr = new int8_t[N * K];
            auto *b_i8_pack_ptr = new int8_t[round_up(N, SVL_sx2) * round_up(K, 4)];

            float32_t scaleA = quantize_per_tensor_fp16_to_int8(weight_ptr, N, K, K, K, a_i8_ptr);
            pack_to_sme(a_i8_ptr, a_i8_pack_ptr, N, K, 2, 2, SVL_s, 4, K, false);
            float32_t scaleB = quantize_per_tensor_fp16_to_int8(input_ptr + i * M_block * K, real_M, K, K, K, b_i8_ptr);
            pack_to_sme(b_i8_ptr, b_i8_pack_ptr, real_M, K, 2, 2, SVL_s, 4, K, false);
            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(N,
                                                                       real_M,
                                                                       K,
                                                                       (T)(1.),
                                                                       a_i8_pack_ptr,
                                                                       -1,
                                                                       b_i8_pack_ptr,
                                                                       -1,
                                                                       (T)1.,
                                                                       output_ptr + i * M_block,
                                                                       M,
                                                                       &scale);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      N,
            //      real_M,
            //      K,
            //      (T)1.,
            //      weight_ptr,
            //      K,
            //      input_ptr + i * M_block * K,
            //      K,
            //      (T)1.,
            //      output_ptr + i * M_block,
            //      M);
        }
    }

    TIMER_ED()
    TIMER_LOG("linear_t gemm")

    return output;
}
template TensorWrapper _linear_t<float>(TensorWrapper input, TensorWrapper weight, TensorWrapper bias);
template TensorWrapper _linear_t<__fp16>(TensorWrapper input, TensorWrapper weight, TensorWrapper bias);
template TensorWrapper _linear_t<__bf16>(TensorWrapper input, TensorWrapper weight, TensorWrapper bias);
template TensorWrapper _linear_t<__fp16, true>(TensorWrapper input, TensorWrapper weight, TensorWrapper bias);

template <typename T>
void layer_norm_welford(T *input, T *output, int64_t num_elements, const T *gamma, const T *beta, float epsilon = 1e-6f)
{
    // 使用双精度计算提高数值稳定性
    double mean = 0.0;
    double m2 = 0.0;
    double count = 0.0;

    // 第一遍：计算均值
    for (int64_t i = 0; i < num_elements; ++i)
    {
        double x = static_cast<double>(input[i]);
        count += 1.0;
        double delta = x - mean;
        mean += delta / count;
    }

    // 第二遍：计算方差
    for (int64_t i = 0; i < num_elements; ++i)
    {
        double x = static_cast<double>(input[i]);
        double delta = x - mean;
        m2 += delta * delta;
    }

    // 计算标准差
    double variance = m2 / num_elements;
    double std_val = std::sqrt(variance + epsilon);

    // 应用归一化和仿射变换
    for (int64_t i = 0; i < num_elements; ++i)
    {
        double x = static_cast<double>(input[i]);
        double normalized = (x - mean) / std_val;
        output[i] = static_cast<T>(normalized * gamma[i] + beta[i]);
    }
}

template <typename T>
TensorWrapper _transition(TensorWrapper act,
                          TensorWrapper layer_norm_w,
                          TensorWrapper layer_norm_b,
                          TensorWrapper transition1_w,
                          TensorWrapper transition1_b,
                          TensorWrapper transition2_w,
                          TensorWrapper transition2_b)
{
    auto act_ptr = get_ptr<T>(act);
    auto layer_norm_w_ptr = get_ptr<T>(layer_norm_w);
    auto layer_norm_b_ptr = get_ptr<T>(layer_norm_b);
    auto transition1_w_ptr = get_ptr<T>(transition1_w);
    auto transition1_b_ptr = get_ptr<T>(transition1_b);
    auto transition2_w_ptr = get_ptr<T>(transition2_w);
    auto transition2_b_ptr = get_ptr<T>(transition2_b);
    TIMER_SETUP()
    TIMER_ST()

    int64_t M = 1;
    std::vector<int64_t> output_shape;
    for (int i = 0; i < act.dim() - 1; ++i)
    {
        M *= act.size(i);
        output_shape.push_back(act.size(i));
    }
    int64_t K = act.size(act.dim() - 1);
    int64_t N = transition1_w.size(0);

    T w1_pack[round_up(N, 32) * round_up(K, 2)];
    pack_to_sme(transition1_w_ptr, w1_pack, N, K, 2, 2, svcnt<int>(), way<T>(), K, false);

    int64_t K2 = N;
    int64_t N2 = transition2_w.size(0);
    T w2_pack[round_up(N2, 32) * round_up(K2, 2)];
    pack_to_sme(transition2_w_ptr, w2_pack, N2, K2, 2, 2, svcnt<int>(), way<T>(), K2, false);
    output_shape.push_back(N2);
    auto output = TensorWrapper(output_shape, get_dtype<T>());
    auto output_ptr = get_ptr<T>(output);
    TIMER_ED()
    TIMER_LOG("transition pack w")

    struct TransitionTimeStats
    {
        double layer_norm = 0;
        double pack = 0;
        double transition1 = 0;
        double transition2 = 0;
    };
    TIMER_ST()
    std::vector<TransitionTimeStats> time_stats(omp_get_max_threads());
    constexpr int64_t M_block = 64;
#pragma omp parallel for
    for (int64_t i = 0; i < M; i += M_block)
    {
        auto st = std::chrono::high_resolution_clock::now();
        int64_t real_M = std::min(M - i, M_block);
        T x_buffer[M_block * K];
        // for (int64_t ii = 0; ii < real_M; ++ii)
        // {
        //     T *input_ptr = act_ptr + i * K + ii * K;
        //     T *output_ptr = x_buffer + ii * K;

        //     layer_norm_welford<T>(input_ptr,        // 输入数据
        //                           output_ptr,       // 输出缓冲
        //                           K,                // 特征维度大小
        //                           layer_norm_w_ptr, // gamma 权重
        //                           layer_norm_b_ptr  // beta 偏置
        //     );
        // }
        for (int64_t ii = 0; ii < real_M; ++ii)
        {
            float x_sum = 0;
            float x2_sum = 0;
            for (int64_t k = 0; k < K; ++k)
            {
                x_sum += act_ptr[i * K + ii * K + k];
                x2_sum += act_ptr[i * K + ii * K + k] * act_ptr[i * K + ii * K + k];
            }
            float avg = x_sum / K;
            float std = std::sqrt(x2_sum / K - avg * avg + 1e-6f);
            for (int64_t k = 0; k < K; ++k)
            {
                x_buffer[ii * K + k] =
                    (act_ptr[i * K + ii * K + k] - avg) / std * layer_norm_w_ptr[k] + layer_norm_b_ptr[k];
            }
        }
        auto ed = std::chrono::high_resolution_clock::now();
        time_stats[omp_get_thread_num()].layer_norm +=
            std::chrono::duration_cast<std::chrono::microseconds>(ed - st).count();
        st = std::chrono::high_resolution_clock::now();
        T x_pack[round_up(M_block, 32) * round_up(K, 2)];
        pack_to_sme(x_buffer, x_pack, real_M, K, 2, 2, svcnt<int>(), way<T>(), K, false);

        T transition1[round_up(M_block, 32) * round_up(N, 2)];
        pack_to_sme(transition1_b_ptr, transition1, real_M, N, 2, 2, svcnt<int>(), way<T>(), 0, false);
        ed = std::chrono::high_resolution_clock::now();
        time_stats[omp_get_thread_num()].pack += std::chrono::duration_cast<std::chrono::microseconds>(ed - st).count();
        st = std::chrono::high_resolution_clock::now();
        struct RELU : public ElementWiseBase
        {
            RELU(void *argv)
            : ElementWiseBase(argv)
            {
            }
            FORCE_INLINE svfloat16_t operator()(svfloat16_t v) __arm_streaming_compatible
            {
                return svmax_m(svptrue_b8(), v, 0);
            }
        };
        gemm_sme<2, 2, M_TILE, T, T, RELU>(real_M, N, K, (T)1., x_pack, -1, w1_pack, -1, (T)1., transition1, N);

        ed = std::chrono::high_resolution_clock::now();
        time_stats[omp_get_thread_num()].transition1 +=
            std::chrono::duration_cast<std::chrono::microseconds>(ed - st).count();

        st = std::chrono::high_resolution_clock::now();

        for (int64_t ii = 0; ii < real_M; ++ii)
        {
            for (int64_t j = 0; j < N2; ++j)
            {
                output_ptr[i * N2 + ii * N2 + j] = transition2_b_ptr[j];
            }
        }

        gemm_sme<2, 2, ROW_MAJOR>(real_M, N2, K2, (T)1., transition1, -1, w2_pack, -1, (T)1., output_ptr + i * N2, N2);
        ed = std::chrono::high_resolution_clock::now();
        time_stats[omp_get_thread_num()].transition2 +=
            std::chrono::duration_cast<std::chrono::microseconds>(ed - st).count();
    }
    TIMER_ED()
    TIMER_LOG("transition gemm")

    // 输出时间统计
    for (int i = 0; i < omp_get_max_threads(); i++)
    {
        std::cout << "thread " << i << std::endl;
        std::cout << "layer_norm: " << time_stats[i].layer_norm << std::endl;
        std::cout << "pack: " << time_stats[i].pack << std::endl;
        std::cout << "transition1: " << time_stats[i].transition1 << std::endl;
        std::cout << "transition2: " << time_stats[i].transition2 << std::endl;
        break;
    }
    return output;
}
template TensorWrapper _transition<__fp16>(TensorWrapper act,
                                           TensorWrapper layer_norm_w,
                                           TensorWrapper layer_norm_b,
                                           TensorWrapper transition1_w,
                                           TensorWrapper transition1_b,
                                           TensorWrapper transition2_w,
                                           TensorWrapper transition2_b);

// template <typename T>
// PackedTensor layernorm_pack(TensorWrapper act, TensorWrapper layer_norm_w, TensorWrapper layer_norm_b)
// {
// }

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
                                                                 TensorWrapper mask)
{
    act.contiguous();
    auto act_ptr = get_ptr<T>(act);
    auto layer_norm_w_ptr = get_ptr<T>(layer_norm_w);
    auto layer_norm_b_ptr = get_ptr<T>(layer_norm_b);
    auto left_proj_w_ptr = get_ptr<T>(left_proj_w);
    auto left_proj_b_ptr = get_ptr<T>(left_proj_b);
    auto right_proj_w_ptr = get_ptr<T>(right_proj_w);
    auto right_proj_b_ptr = get_ptr<T>(right_proj_b);
    auto left_gate_w_ptr = get_ptr<T>(left_gate_w);
    auto left_gate_b_ptr = get_ptr<T>(left_gate_b);
    auto right_gate_w_ptr = get_ptr<T>(right_gate_w);
    auto right_gate_b_ptr = get_ptr<T>(right_gate_b);
    auto mask_ptr = get_ptr<T>(mask);

    std::vector<int64_t> output_shape = {left_proj_w.size(0), act.size(0), act.size(1)};
    auto left_proj = TensorWrapper(output_shape, get_dtype<T>());
    auto right_proj = TensorWrapper(output_shape, get_dtype<T>());

    T packed_left_proj_w[round_up(left_proj_w.size(0), 32) * round_up(left_proj_w.size(1), 2)];
    T packed_right_proj_w[round_up(left_proj_w.size(0), 32) * round_up(left_proj_w.size(1), 2)];
    T packed_left_gate_w[round_up(left_proj_w.size(0), 32) * round_up(left_proj_w.size(1), 2)];
    T packed_right_gate_w[round_up(left_proj_w.size(0), 32) * round_up(left_proj_w.size(1), 2)];

    TIMER_SETUP()
    TIMER_ST()
    pack_to_sme(left_proj_w_ptr,
                packed_left_proj_w,
                left_proj_w.size(0),
                left_proj_w.size(1),
                2,
                2,
                svcnt<int>(),
                way<T>(),
                left_proj_w.size(1),
                false);
    pack_to_sme(right_proj_w_ptr,
                packed_right_proj_w,
                right_proj_w.size(0),
                right_proj_w.size(1),
                2,
                2,
                svcnt<int>(),
                way<T>(),
                right_proj_w.size(1),
                false);
    pack_to_sme(left_gate_w_ptr,
                packed_left_gate_w,
                left_gate_w.size(0),
                left_gate_w.size(1),
                2,
                2,
                svcnt<int>(),
                way<T>(),
                left_gate_w.size(1),
                false);
    pack_to_sme(right_gate_w_ptr,
                packed_right_gate_w,
                right_gate_w.size(0),
                right_gate_w.size(1),
                2,
                2,
                svcnt<int>(),
                way<T>(),
                right_gate_w.size(1),
                false);

    TIMER_ED()
    TIMER_LOG("Triangle update stage1 pack")
    auto left_proj_ptr = get_ptr<T>(left_proj);
    auto right_proj_ptr = get_ptr<T>(right_proj);
    TIMER_ST()
    int64_t M = act.size(0) * act.size(1);
    int64_t K = act.size(2);
    int64_t N = left_proj_w.size(0);
    int threads = omp_get_max_threads();
    int64_t M_block = 64;
#pragma omp parallel for
    for (int i = 0; i < M; i += M_block)
    {
        int64_t real_M = std::min(M - i, M_block);
        if (real_M > 0)
        {
            T packed_act[round_up(M_block, 32) * round_up(K, 2)];
            pack_to_sme(act_ptr + i * K, packed_act, real_M, K, 2, 2, svcnt<int>(), way<T>(), K, false);
            T left_gate[M_block * N];
            T right_gate[M_block * N];
            for (int j = 0; j < N; ++j)
            {
                for (int ii = 0; ii < real_M; ++ii)
                {
                    left_gate[ii + j * M_block] = left_gate_b_ptr[j];
                    right_gate[ii + j * M_block] = right_gate_b_ptr[j];
                }
            }
            gemm_sme<2, 2, ROW_MAJOR>(
                N, real_M, K, (T)1., packed_left_gate_w, -1, packed_act, -1, (T)1., left_gate, M_block);
            gemm_sme<2, 2, ROW_MAJOR>(
                N, real_M, K, (T)1., packed_right_gate_w, -1, packed_act, -1, (T)1., right_gate, M_block);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      N,
            //      real_M,
            //      K,
            //      (T)1.,
            //      left_gate_w_ptr,
            //      K,
            //      act_ptr + i * K,
            //      K,
            //      (T)1.,
            //      left_gate,
            //      M_block);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      N,
            //      real_M,
            //      K,
            //      (T)1.,
            //      right_gate_w_ptr,
            //      K,
            //      act_ptr + i * K,
            //      K,
            //      (T)1.,
            //      right_gate,
            //      M_block);
            for (int j = 0; j < N; ++j)
            {
                for (int ii = 0; ii < real_M; ++ii)
                {
                    left_proj_ptr[i + ii + j * M] = left_proj_b_ptr[j];
                    right_proj_ptr[i + ii + j * M] = right_proj_b_ptr[j];
                }
            }
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      N,
            //      real_M,
            //      K,
            //      (T)1.,
            //      left_proj_w_ptr,
            //      K,
            //      act_ptr + i * K,
            //      K,
            //      (T)1.,
            //      left_proj_ptr + i,
            //      M);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      N,
            //      real_M,
            //      K,
            //      (T)1.,
            //      right_proj_w_ptr,
            //      K,
            //      act_ptr + i * K,
            //      K,
            //      (T)1.,
            //      right_proj_ptr + i,
            //      M);
            gemm_sme<2, 2, ROW_MAJOR>(
                N, real_M, K, (T)1., packed_left_proj_w, -1, packed_act, -1, (T)1., left_proj_ptr + i, M);
            gemm_sme<2, 2, ROW_MAJOR>(
                N, real_M, K, (T)1., packed_right_proj_w, -1, packed_act, -1, (T)1., right_proj_ptr + i, M);

            for (int j = 0; j < N; ++j)
            {
                for (int ii = 0; ii < real_M; ii += svcnt<T>())
                {
                    auto pg = svwhile_lt<T>(ii, real_M);
                    auto left_proj_v = svld1(pg, left_proj_ptr + i + ii + j * M);
                    auto right_proj_v = svld1(pg, right_proj_ptr + i + ii + j * M);
                    auto left_gate_v = svld1(pg, left_gate + ii + j * M_block);
                    auto right_gate_v = svld1(pg, right_gate + ii + j * M_block);
                    auto mask_v = svld1(pg, mask_ptr + i + ii);
                    left_gate_v = sv_sigmoid(left_gate_v);
                    right_gate_v = sv_sigmoid(right_gate_v);
                    left_proj_v = svmul_z(pg, svmul_z(pg, left_gate_v, left_proj_v), mask_v);
                    right_proj_v = svmul_z(pg, svmul_z(pg, right_gate_v, right_proj_v), mask_v);
                    svst1(pg, left_proj_ptr + i + ii + j * M, left_proj_v);
                    svst1(pg, right_proj_ptr + i + ii + j * M, right_proj_v);
                }
            }
        }
    }
    TIMER_ED()
    TIMER_LOG("triangle update stage1");

    return std::make_tuple(left_proj, right_proj);
}

// template std::tuple<TensorWrapper, TensorWrapper> _triangle_update_stage1<float>(TensorWrapper act,
//                                                                                  TensorWrapper layer_norm_w,
//                                                                                  TensorWrapper layer_norm_b,
//                                                                                  TensorWrapper left_proj_w,
//                                                                                  TensorWrapper left_proj_b,
//                                                                                  TensorWrapper right_proj_w,
//                                                                                  TensorWrapper right_proj_b,
//                                                                                  TensorWrapper left_gate_w,
//                                                                                  TensorWrapper left_gate_b,
//                                                                                  TensorWrapper right_gate_w,
//                                                                                  TensorWrapper right_gate_b,
//                                                                                  TensorWrapper mask);
template std::tuple<TensorWrapper, TensorWrapper> _triangle_update_stage1<__fp16>(TensorWrapper act,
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
// template std::tuple<TensorWrapper, TensorWrapper> _triangle_update_stage1<__bf16>(TensorWrapper act,
//                                                                                   TensorWrapper layer_norm_w,
//                                                                                   TensorWrapper layer_norm_b,
//                                                                                   TensorWrapper left_proj_w,
//                                                                                   TensorWrapper left_proj_b,
//                                                                                   TensorWrapper right_proj_w,
//                                                                                   TensorWrapper right_proj_b,
//                                                                                   TensorWrapper left_gate_w,
//                                                                                   TensorWrapper left_gate_b,
//                                                                                   TensorWrapper right_gate_w,
//                                                                                   TensorWrapper right_gate_b,
//                                                                                   TensorWrapper mask);

template <typename T>
TensorWrapper _layer_norm(TensorWrapper input, TensorWrapper w, TensorWrapper b)
{
    TIMER_SETUP()
    TIMER_ST()
    input.contiguous();
    auto input_ptr = get_ptr<T>(input);
    auto w_ptr = get_ptr<T>(w);
    auto b_ptr = get_ptr<T>(b);
    std::vector<int64_t> output_shape;
    for (int i = 0; i < input.dim(); ++i)
    {
        output_shape.push_back(input.size(i));
    }
    auto output = TensorWrapper(output_shape, get_dtype<T>());
    auto output_ptr = get_ptr<T>(output);

    int64_t M = 1;
    for (int i = 0; i < input.dim() - 1; ++i)
    {
        M *= input.size(i);
    }
    int64_t K = input.size(input.dim() - 1);

#pragma omp parallel for
    for (int64_t i = 0; i < M; ++i)
    {
        float x_sum = 0;
        float x2_sum = 0;
        // using sv_t = decltype(svld1(svptrue_b64(), input_ptr));
        // sv_t x_sum_v = svdup((T)0.f);
        // sv_t x2_sum_v = svdup((T)0.f);
        for (int64_t k = 0; k < K; k++)
        {
            x_sum += input_ptr[i * K + k];
            x2_sum += input_ptr[i * K + k] * input_ptr[i * K + k];
            // auto pg = svwhile_lt<T>(k, K);
            // auto x_v = svld1(pg, input_ptr + i * K + k);
            // x_sum_v = svadd_m(pg, x_sum_v, x_v);
            // x2_sum_v = svadd_m(pg, x2_sum_v, svmul_z(pg, x_v, x_v));
        }
        // x_sum = svaddv(svptrue_b8(), x_sum_v);
        // x2_sum = svaddv(svptrue_b8(), x2_sum_v);
        float avg = x_sum / K;
        float std = std::sqrt(x2_sum / K - avg * avg + 1e-6f);
        for (int64_t k = 0; k < K; ++k)
        {
            output_ptr[i * K + k] = (input_ptr[i * K + k] - avg) / std * w_ptr[k] + b_ptr[k];
            // auto pg = svwhile_lt<T>(k, K);
            // auto x_v = svld1(pg, input_ptr + i * K + k);
            // auto w_v = svld1(pg, w_ptr + k);
            // auto b_v = svld1(pg, b_ptr + k);
            // auto x_sub_avg = svsub_z(pg, x_v, avg);
            // auto x_sub_avg_div_std = svdiv_z(pg, x_sub_avg, std);
            // auto x_sub_avg_div_std_mul_w = svmla_z(pg, x_sub_avg_div_std, w_v, b_v);
            // svst1(pg, output_ptr + i * K + k, x_sub_avg_div_std_mul_w);
        }
    }
    TIMER_ED();
    TIMER_LOG("layer norm");
    return output;
}
template TensorWrapper _layer_norm<float>(TensorWrapper input, TensorWrapper w, TensorWrapper b);
template TensorWrapper _layer_norm<__fp16>(TensorWrapper input, TensorWrapper w, TensorWrapper b);
// template TensorWrapper _layer_norm<__bf16>(TensorWrapper input, TensorWrapper w, TensorWrapper b);

// template <typename O, typename T>
// PackedTensor _layer_norm_pack(TensorWrapper input, TensorWrapper w, TensorWrapper b)
// {
//     input.contiguous();
//     auto input_ptr = get_ptr<T>(input);
//     auto w_ptr = get_ptr<T>(w);
//     auto b_ptr = get_ptr<T>(b);
//     std::vector<int64_t> output_shape;
//     std::vector<int64_t> batch_shape;
//     int64_t batch = 1;
//     for (int i = 0; i < input.dim(); ++i)
//     {
//         output_shape.push_back(input.size(i));
//         if (i + 2 < input.dim())
//         {
//             batch_shape.push_back(input.size(i));
//         }
//     }
//     auto output = PackedTensor::empty(
//         output_shape, get_dtype<O>(), batch_shape, {input.size(input.dim() - 2)}, {input.size(input.dim() - 1)});
//     auto output_ptr = get_ptr<O>(output);
//     int64_t M = input.size(input.dim() - 2);
//     int64_t K = input.size(input.dim() - 1);

//     for (int64_t i = 0; i < batch; ++i)
//     {
//     }
// }

/* nouse */
// struct ElementWiseDequanSigmoidImpl : public ElementWiseBase
// {
//     ElementWiseDequanSigmoidImpl(void *argv)
//     : ElementWiseBase(argv)
//     {
//     }
//     FORCE_INLINE svfloat32_t operator()(svfloat32_t v) __arm_streaming_compatible
//     {
//         // float32_t scale = ((DequanSigmoidParams*)arg1)->scale;
//         // int j = ((DequanSigmoidParams*)arg1)->j;
//         // int N = ((DequanSigmoidParams*)arg1)->N;
//         // float16_t* c_ptr = ((DequanSigmoidParams*)arg1)->c_ptr;
//         // svfloat16_t c = svld1(svwhilelt_b16(j, N), c_ptr);
//         return sv_sigmoid(svmul_f32_m(svptrue_b8(), v, svdup_f32(*(float32_t *)arg1)));
//     }
// };

// template <bool use_int8>
// using ElementWiseDequanSigmoid = std::conditional_t<use_int8, ElementWiseDequanSigmoidImpl, void>;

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
                                            TensorWrapper outer_project_b)
{
    auto layer_norm_w_ptr = get_ptr<T>(layer_norm_w);
    auto layer_norm_b_ptr = get_ptr<T>(layer_norm_b);
    auto center_layer_norm_w_ptr = get_ptr<T>(center_layer_norm_w);
    auto center_layer_norm_b_ptr = get_ptr<T>(center_layer_norm_b);
    auto gating_linear_w_ptr = get_ptr<T>(gating_linear_w);
    auto gating_linear_b_ptr = get_ptr<T>(gating_linear_b);
    auto outer_project_w_ptr = get_ptr<T>(outer_project_w);
    auto outer_project_b_ptr = get_ptr<T>(outer_project_b);
    auto input_act_ptr = get_ptr<T>(input_act);

    TIMER_SETUP()
    fprintf(stderr, "using _TriangleMultiplication_step2\n");
    /* batch matmul */
    int64_t batch = left_proj_act.size(0);
    int64_t m = transpose ? right_proj_act.size(2) : left_proj_act.size(1);
    int64_t n = transpose ? left_proj_act.size(2) : right_proj_act.size(1);
    int64_t k = transpose ? left_proj_act.size(1) : left_proj_act.size(2);
    left_proj_act.contiguous();
    right_proj_act.contiguous();
    auto c = TensorWrapper({batch, m, n}, get_dtype<T>());
    auto a_ptr = get_ptr<T>(left_proj_act);
    auto b_ptr = get_ptr<T>(right_proj_act);
    auto c_ptr = get_ptr<T>(c);
    auto st = std::chrono::high_resolution_clock::now();
    TIMER_ST()
#pragma omp parallel for
    for (int64_t i = 0; i < batch; ++i)
    {
        if (!transpose)
        {
            // auto *a_i8_ptr = new int8_t[m * k];
            auto *a_i8_pack_ptr = new int8_t[round_up(m, SVL_sx2) * round_up(k, 4)];
            // auto *b_i8_ptr = new int8_t[n * k];
            auto *b_i8_pack_ptr = new int8_t[round_up(n, SVL_sx2) * round_up(k, 4)];
            // float32_t scaleA = quantize_per_tensor_fp16_to_int8(a_ptr + i * m * k, m, k, k, k, a_i8_ptr);
            float32_t scaleA =
                pack_to_sme<__fp16, int8_t, true>(a_ptr + i * m * k, a_i8_pack_ptr, m, k, 2, 2, SVL_s, 4, k, false);
            // pack_to_sme(a_i8_ptr, a_i8_pack_ptr, m, k, 2, 2, SVL_s, 4, k, false);
            // float32_t scaleB = quantize_per_tensor_fp16_to_int8(b_ptr + i * n * k, n, k, k, k, b_i8_ptr);
            // pack_to_sme(b_i8_ptr, b_i8_pack_ptr, n, k, 2, 2, SVL_s, 4, k, false);
            float32_t scaleB =
                pack_to_sme<__fp16, int8_t, true>(b_ptr + i * n * k, b_i8_pack_ptr, n, k, 2, 2, SVL_s, 4, k, false);
            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(
                m, n, k, (T)(1.), a_i8_pack_ptr, -1, b_i8_pack_ptr, -1, (T)0, get_ptr<T>(c) + i * m * n, n, &scale);
            // delete[] a_i8_ptr;
            // delete[] b_i8_ptr;
            delete[] a_i8_pack_ptr;
            delete[] b_i8_pack_ptr;
        }
        else
        {
            auto *a_i8_ptr = new int8_t[n * k];
            auto *a_i8_pack_ptr = new int8_t[round_up(n, SVL_sx2) * round_up(k, 4)];
            auto *b_i8_ptr = new int8_t[m * k];
            auto *b_i8_pack_ptr = new int8_t[round_up(m, SVL_sx2) * round_up(k, 4)];
            float32_t scaleA = quantize_per_tensor_fp16_to_int8(b_ptr + i * m * k, k, m, m, m, b_i8_ptr);
            pack_to_sme(b_i8_ptr, b_i8_pack_ptr, k, m, 2, 2, SVL_s, 4, m, true);
            float32_t scaleB = quantize_per_tensor_fp16_to_int8(a_ptr + i * n * k, k, n, n, n, a_i8_ptr);
            pack_to_sme(a_i8_ptr, a_i8_pack_ptr, k, n, 2, 2, SVL_s, 4, n, true);

            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(
                m, n, k, (T)(1.), b_i8_pack_ptr, -1, a_i8_pack_ptr, -1, (T)0, get_ptr<T>(c) + i * m * n, n, &scale);
            delete[] a_i8_ptr;
            delete[] b_i8_ptr;
            delete[] a_i8_pack_ptr;
            delete[] b_i8_pack_ptr;
        }
    }
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:bmm")

    TIMER_ST()
    /* permute */
    auto permute_c = TensorWrapper({m, n, batch}, get_dtype<T>());
    auto permute_c_ptr = get_ptr<T>(permute_c);
    bool nan_to_num = false;
#pragma omp parallel for collapse(2)
    for (int64_t c = 0; c < batch; ++c)
    {
        for (int64_t i = 0; i < m; ++i)
        {
            for (int64_t j = 0; j < n; ++j)
            {
                // input: [C][I][J] -> index = c * I * J + i * J + j
                // output: [I][J][C] -> index = i * J * C + j * C + c
                T tmp = *(c_ptr + c * m * n + i * n + j);
                if (std::isinf(tmp))
                {
                    nan_to_num = true;
                    permute_c_ptr[i * n * batch + j * batch + c] =
                        std::signbit(tmp) ? std::numeric_limits<__fp16>::max() : std::numeric_limits<__fp16>::min();
                }
                else if (std::isnan(tmp))
                {
                    nan_to_num = true;
                    permute_c_ptr[i * n * batch + j * batch + c] = 0.0f;
                }
                else
                {
                    permute_c_ptr[i * n * batch + j * batch + c] = tmp;
                }
            }
        }
    }
    if (nan_to_num)
    {
        std::cout << "_TriangleMultiplication_step2:: nan to num called\n";
    }
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:permute&nan_to_num")

    TIMER_ST()
    /* center_layer_norm */
    auto layer_norm_c = _layer_norm<T>(permute_c, center_layer_norm_w, center_layer_norm_b);
    /* output_projection */
    std::vector<long int> output_shape;
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:layernorm1")

    TIMER_ST()
    int64_t M = 1;

    for (int i = 0; i < layer_norm_c.dim() - 1; ++i)
    {
        M *= layer_norm_c.size(i);
        output_shape.push_back(layer_norm_c.size(i));
    }
    output_shape.push_back(outer_project_w.size(0));
    int N = outer_project_w.size(0);
    int K = outer_project_w.size(1);

    auto output = TensorWrapper(output_shape, get_dtype<T>());

    auto input_ptr = get_ptr<T>(layer_norm_c);
    auto weight_ptr = get_ptr<T>(outer_project_w);
    auto bias_ptr = get_ptr<T>(outer_project_b);
    auto output_ptr = get_ptr<T>(output);

#pragma omp parallel for
    for (int64_t i = 0; i < M; ++i)
    {
        for (int64_t j = 0; j < N; ++j)
        {
            output_ptr[i * N + j] = bias_ptr[j];
        }
    }

    int8_t weight_ptr_i8[N * K], weight_ptr_i8_packed[round_up(N, SVL_sx2) * round_up(K, 4)];
    float32_t scale_B = quantize_per_tensor_fp16_to_int8(weight_ptr, N, K, K, K, weight_ptr_i8);
    pack_to_sme(weight_ptr_i8, weight_ptr_i8_packed, N, K, 2, 2, SVL_s, 4, K, false);

    // input shape: 779 x 779 x 64
    // weight shape: 64 x 64
    // bias shape: 64
    int threads = omp_get_max_threads();
    int64_t M_block = (M + threads - 1) / threads;
#pragma omp parallel for
    for (int i = 0; i < threads; ++i)
    {
        int64_t real_M = std::min(M - i * M_block, M_block);
        omp_set_num_threads(1);
        if (real_M > 0)
        {
            int8_t input_ptr_i8[real_M * K], input_ptr_i8_packed[round_up(real_M, SVL_sx2) * round_up(K, 4)];
            float32_t scale_A =
                quantize_per_tensor_fp16_to_int8(input_ptr + i * M_block * K, real_M, K, K, K, input_ptr_i8);
            float32_t scale = scale_A * scale_B;
            pack_to_sme(input_ptr_i8, input_ptr_i8_packed, real_M, K, 2, 2, SVL_s, 4, K, false);

            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(real_M,
                                                                       N,
                                                                       K,
                                                                       (T)(1.),
                                                                       input_ptr_i8_packed,
                                                                       -1,
                                                                       weight_ptr_i8_packed,
                                                                       -1,
                                                                       (T)1.,
                                                                       output_ptr + i * M_block * N,
                                                                       N,
                                                                       &scale);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      real_M,
            //      N,
            //      K,
            //      (T)1.,
            //      input_ptr + i * M_block * K,
            //      K,
            //      weight_ptr,
            //      K,
            //      (T)1.,
            //      output_ptr + i * M_block * N,
            //      N);
        }
    }
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:gemm1")

    TIMER_ST()
    auto layer_norm_2 = _layer_norm<T>(input_act, layer_norm_w, layer_norm_b);
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:_layer_norm2")

    TIMER_ST()
    output_shape.clear();
    M = 1;
    for (int i = 0; i < layer_norm_2.dim() - 1; ++i)
    {
        M *= layer_norm_2.size(i);
        output_shape.push_back(layer_norm_2.size(i));
    }
    output_shape.push_back(gating_linear_w.size(0));
    N = gating_linear_w.size(0);
    K = gating_linear_w.size(1);

    auto output_gating = TensorWrapper(output_shape, get_dtype<T>());
    auto input_ptr2 = get_ptr<T>(layer_norm_2);
    auto output_gating_ptr = get_ptr<T>(output_gating);

    // TODO: reused weight statically packed
    int8_t gating_linear_w_i8[N * K], gating_linear_w_i8_packed[round_up(N, SVL_sx2) * round_up(K, 4)];
    scale_B = quantize_per_tensor_fp16_to_int8(gating_linear_w_ptr, N, K, K, K, gating_linear_w_i8);
    pack_to_sme(gating_linear_w_i8, gating_linear_w_i8_packed, N, K, 2, 2, SVL_s, 4, K, false);

#pragma omp parallel for
    for (int64_t i = 0; i < M; ++i)
    {
        for (int64_t j = 0; j < N; ++j)
        {
            output_gating_ptr[i * N + j] = gating_linear_b_ptr[j];
        }
    }
    M_block = (M + threads - 1) / threads;
#pragma omp parallel for
    for (int i = 0; i < threads; ++i)
    {
        int64_t real_M = std::min(M - i * M_block, M_block);
        omp_set_num_threads(1);
        if (real_M > 0)
        {
            int8_t input_ptr2_i8[real_M * K], input_ptr2_i8_packed[round_up(real_M, SVL_sx2) * round_up(K, 4)];

            float32_t scale_A =
                quantize_per_tensor_fp16_to_int8(input_ptr2 + i * M_block * K, real_M, K, K, K, input_ptr2_i8);
            float32_t scale = scale_A * scale_B;
            pack_to_sme(input_ptr2_i8, input_ptr2_i8_packed, real_M, K, 2, 2, SVL_s, 4, K, false);

            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(real_M,
                                                                       N,
                                                                       K,
                                                                       (T)(1.),
                                                                       input_ptr2_i8_packed,
                                                                       -1,
                                                                       gating_linear_w_i8_packed,
                                                                       -1,
                                                                       (T)1.,
                                                                       output_gating_ptr + i * M_block * N,
                                                                       N,
                                                                       &scale);
            // gemm(CblasRowMajor,
            //      CblasNoTrans,
            //      CblasTrans,
            //      real_M,
            //      N,
            //      K,
            //      (T)1.,
            //      input_ptr2 + i * M_block * K,
            //      K,
            //      gating_linear_w_ptr,
            //      K,
            //      (T)1.,
            //      output_gating_ptr + i * M_block * N,
            //      N);
            for (int64_t j = 0; j < real_M * N; j += SVL_sx2)
            {
                svfloat16_t a1 = svld1(svwhilelt_b16(j, real_M * N), output_ptr + i * M_block * N + j);
                svfloat16_t a2 = svld1(svwhilelt_b16(j, real_M * N), output_gating_ptr + i * M_block * N + j);
                a2 = sv_sigmoid(a2);
                a2 = svmul_f16_z(svwhilelt_b16(j, real_M * N), a1, a2);
                svst1(svwhilelt_b16(j, real_M * N), output_ptr + i * M_block * N + j, a2);
            }
            // for (int64_t j = 0; j < real_M; ++j)
            // {
            //     for (int64_t jj = 0; jj < N; jj += SVL_sx2)
            //     {
            //         svfloat16_t bias1 = svld1(svwhilelt_b16(jj, N), gating_linear_b_ptr + jj);
            //         svfloat16_t a1 = svld1(svwhilelt_b16(jj, N), output_ptr + (i * M_block + j) * N + jj);
            //         svfloat16_t a2 = svld1(svwhilelt_b16(jj, N), output_gating_ptr + (i * M_block + j) * N + jj);
            //         a2 = svadd_f16_z(svwhilelt_b16(jj, N), a2, bias1);
            //         a2 = svmul_f16_z(svwhilelt_b16(jj, N), a1, a2);
            //         svst1(svwhilelt_b16(jj, N), output_ptr + (i * M_block + j) * N + jj, a2);
            //     }
            // }
        }
    }
    TIMER_ED()
    TIMER_LOG("_TriangleMultiplication_step2:gemm2")
    // auto ed = std::chrono::high_resolution_clock::now();
    // std::chrono::duration<double, std::milli> elapsed = ed - st;
    // fprintf(stderr, "[INFO] batch_gemm %s: %lf ms\n", transpose ? "transpose" : "no transpose", elapsed.count());
    return output;
}

template TensorWrapper _TriangleMultiplication_step2<__fp16>(TensorWrapper input_act,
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