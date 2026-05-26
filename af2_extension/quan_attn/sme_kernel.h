#pragma once

#include "kernel_s8s8s32/const.h"
#include "sme_header.h"
#include "sme_quan_pack.h"
#include <arm_sve.h>
#include <cstdint>
#include <memory>
#include <ostream>

__arm_new("za") float32_t sme_kernel_s8s8s8(
    int8_t *A, int8_t *B, int8_t *C, int64_t M, int64_t N, int64_t K, float32_t *alpha) __arm_streaming;
// void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) SME_STATE;
void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n);
void pack_from_col_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n);

void store_pack_2x2_dequan(__fp16 *dst, float32_t factor) SME_STATE;
void store_pack_normal_dequan(
    __fp16 *dst, int64_t ld, int64_t in_block_m, int64_t in_block_n, int64_t max_n, float32_t alpha) SME_STATE;

void store_pack_2x2_dequan_col(__fp16 *dst, float32_t factor) SME_STATE;
// static float32_t quan_per_tensor_fp16toint8(const int64_t size, const float16_t *src, int8_t *dst) SME_STATE;
// static inline svint8_t cvti16toi8(svint16_t &z0, svint16_t &z1) {
//     svint16_t z2 = svuzp1_s16(z0, z1);
//     svint16_t z3 = svuzp2_s16(z0, z1);

//     svint8_t z4 = svqxtnb_s16(z2);
//     z4 = svqxtnt_s16(z4, z3);

//     return z4;
// }
// static inline svint8_t cvti16toi8_packed(svint16_t &z0, svint16_t &z1) {
//     svint8_t z4 = svqxtnb_s16(z0);
//     z4 = svqxtnt_s16(z4, z1);
//     return z4;
// }
// template <std::size_t Start, std::size_t Step, std::size_t... Is, class F>
// __attribute__((always_inline)) constexpr void loop_step(std::index_sequence<Is...>, F &&f) SME_STATE {
//     (f.template operator()<Start + Is * Step>(), ...);
// }

// #define CONSTEXPR_FOR_STEP_BEGIN(ITER, START, END, STEP)                                                                                             \
//     loop_step<START, STEP>(                                                       \
//         std::make_index_sequence<                                                 \
//             ((END) > (START)                                                      \
//                  ? (((END) - (START) + (STEP) - 1) / (STEP))                      \
//                  : 0)>{},                                                         \
//         [&]<std::size_t ITER>() SME_STATE __attribute__((always_inline)) {

// #define CONSTEXPR_FOR_STEP_END                                                                                                                       \
//     } );

// template <int64_t read_M> void sme_pack_fp16_SVLx4_kernel_1x8(float64_t *dst, float64_t *src, int ld, int M, int N) SME_STATE {

//     svfloat64_t a1, a2, a3, a4, a5, a6, a7, a8;
//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(SVL_d, read_M), 1)
//     a1 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 0);
//     a2 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 1);
//     a3 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 2);
//     a4 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 3);
//     a5 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 4);
//     a6 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 5);
//     a7 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 6);
//     a8 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 7);
//     svwrite_hor_za64_f64_m(0, za_in_idx, svptrue_b64(), a1);
//     svwrite_hor_za64_f64_m(1, za_in_idx, svptrue_b64(), a2);
//     svwrite_hor_za64_f64_m(2, za_in_idx, svptrue_b64(), a3);
//     svwrite_hor_za64_f64_m(3, za_in_idx, svptrue_b64(), a4);
//     svwrite_hor_za64_f64_m(4, za_in_idx, svptrue_b64(), a5);
//     svwrite_hor_za64_f64_m(5, za_in_idx, svptrue_b64(), a6);
//     svwrite_hor_za64_f64_m(6, za_in_idx, svptrue_b64(), a7);
//     svwrite_hor_za64_f64_m(7, za_in_idx, svptrue_b64(), a8);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_idx, 0, 8, 1)

//     a1 = svread_ver_za64_f64_m(a1, svptrue_b64(), za_idx, 0);
//     a2 = svread_ver_za64_f64_m(a2, svptrue_b64(), za_idx, 1);
//     a3 = svread_ver_za64_f64_m(a3, svptrue_b64(), za_idx, 2);
//     a4 = svread_ver_za64_f64_m(a4, svptrue_b64(), za_idx, 3);
//     a5 = svread_ver_za64_f64_m(a5, svptrue_b64(), za_idx, 4);
//     a6 = svread_ver_za64_f64_m(a6, svptrue_b64(), za_idx, 5);
//     a7 = svread_ver_za64_f64_m(a7, svptrue_b64(), za_idx, 6);
//     a8 = svread_ver_za64_f64_m(a8, svptrue_b64(), za_idx, 7);

//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 0) * SVL_d * 4, a1);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 1) * SVL_d * 4, a2);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 2) * SVL_d * 4, a3);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 3) * SVL_d * 4, a4);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 4) * SVL_d * 4, a5);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 5) * SVL_d * 4, a6);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 6) * SVL_d * 4, a7);
//     svst1(svptrue_b64(), dst + (za_idx * SVL_d + 7) * SVL_d * 4, a8);

//     CONSTEXPR_FOR_STEP_END
// }

// template <int64_t read_M> void sme_pack_fp16_SVLx4_kernel_2x4(float64_t *dst, float64_t *src, int ld, int M, int N) SME_STATE {

//     svfloat64_t a1, a2, a3, a4, a5, a6, a7, a8;
//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(SVL_d, read_M), 1)
//     a1 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 0);
//     a2 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 1);
//     a3 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 2);
//     a4 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 3);

//     svwrite_hor_za64_f64_m(0, za_in_idx, svptrue_b64(), a1);
//     svwrite_hor_za64_f64_m(1, za_in_idx, svptrue_b64(), a2);
//     svwrite_hor_za64_f64_m(2, za_in_idx, svptrue_b64(), a3);
//     svwrite_hor_za64_f64_m(3, za_in_idx, svptrue_b64(), a4);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(0l, std::min(SVL_d, read_M - SVL_d)), 1)
//     a5 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 4);
//     a6 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 5);
//     a7 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 6);
//     a8 = svld1(svptrue_b64(), src + za_in_idx * ld + SVL_d * 7);
//     svwrite_hor_za64_f64_m(4, za_in_idx, svptrue_b64(), a5);
//     svwrite_hor_za64_f64_m(5, za_in_idx, svptrue_b64(), a6);
//     svwrite_hor_za64_f64_m(6, za_in_idx, svptrue_b64(), a7);
//     svwrite_hor_za64_f64_m(7, za_in_idx, svptrue_b64(), a8);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, 8, 1)
//     a1 = svread_ver_za64_f64_m(a1, svptrue_b64(), 0, za_in_idx);
//     a5 = svread_ver_za64_f64_m(a5, svptrue_b64(), 4, za_in_idx);

//     a2 = svread_ver_za64_f64_m(a2, svptrue_b64(), 1, za_in_idx);
//     a6 = svread_ver_za64_f64_m(a6, svptrue_b64(), 5, za_in_idx);

//     a3 = svread_ver_za64_f64_m(a3, svptrue_b64(), 2, za_in_idx);
//     a7 = svread_ver_za64_f64_m(a7, svptrue_b64(), 6, za_in_idx);

//     a4 = svread_ver_za64_f64_m(a4, svptrue_b64(), 3, za_in_idx);
//     a8 = svread_ver_za64_f64_m(a8, svptrue_b64(), 7, za_in_idx);

//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4, a1);
//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d, a5);

//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4, a2);
//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d, a6);

//     svst1(svptrue_b64(), dst + (2 * SVL_d + za_in_idx) * SVL_d * 4, a3);
//     svst1(svptrue_b64(), dst + (2 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d, a7);

//     svst1(svptrue_b64(), dst + (3 * SVL_d + za_in_idx) * SVL_d * 4, a4);
//     svst1(svptrue_b64(), dst + (3 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d, a8);

//     CONSTEXPR_FOR_STEP_END
// }

// template <int64_t read_M> void sme_pack_fp16_SVLx4_kernel_4x2(float64_t *dst, float64_t *src, int ld, int M, int N) SME_STATE {
//     svfloat64_t a1, a2, a3, a4, a5, a6, a7, a8;
//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(SVL_d, read_M), 1)
//     a1 = svld1(svptrue_b64(), src + 0 * SVL_d + za_in_idx * ld + SVL_d * 0);
//     a2 = svld1(svptrue_b64(), src + 0 * SVL_d + za_in_idx * ld + SVL_d * 1);

//     svwrite_hor_za64_f64_m(0, za_in_idx, svptrue_b64(), a1);
//     svwrite_hor_za64_f64_m(1, za_in_idx, svptrue_b64(), a2);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(0l, std::min(SVL_d, read_M - SVL_d * 1)), 1)
//     a3 = svld1(svptrue_b64(), src + 1 * SVL_d + za_in_idx * ld + SVL_d * 0);
//     a4 = svld1(svptrue_b64(), src + 1 * SVL_d + za_in_idx * ld + SVL_d * 1);

//     svwrite_hor_za64_f64_m(2, za_in_idx, svptrue_b64(), a3);
//     svwrite_hor_za64_f64_m(3, za_in_idx, svptrue_b64(), a4);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(0l, std::min(SVL_d, read_M - SVL_d * 2)), 1)
//     a5 = svld1(svptrue_b64(), src + 2 * SVL_d + za_in_idx * ld + SVL_d * 0);
//     a6 = svld1(svptrue_b64(), src + 2 * SVL_d + za_in_idx * ld + SVL_d * 1);

//     svwrite_hor_za64_f64_m(4, za_in_idx, svptrue_b64(), a5);
//     svwrite_hor_za64_f64_m(5, za_in_idx, svptrue_b64(), a6);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, std::min(0l, std::min(SVL_d, read_M - SVL_d * 3)), 1)
//     a7 = svld1(svptrue_b64(), src + 3 * SVL_d + za_in_idx * ld + SVL_d * 0);
//     a8 = svld1(svptrue_b64(), src + 3 * SVL_d + za_in_idx * ld + SVL_d * 1);

//     svwrite_hor_za64_f64_m(6, za_in_idx, svptrue_b64(), a7);
//     svwrite_hor_za64_f64_m(7, za_in_idx, svptrue_b64(), a8);
//     CONSTEXPR_FOR_STEP_END

//     CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, 8, 1)
//     a1 = svread_ver_za64_f64_m(a1, svptrue_b64(), 0, za_in_idx);
//     a2 = svread_ver_za64_f64_m(a2, svptrue_b64(), 2, za_in_idx);
//     a3 = svread_ver_za64_f64_m(a3, svptrue_b64(), 4, za_in_idx);
//     a4 = svread_ver_za64_f64_m(a4, svptrue_b64(), 6, za_in_idx);

//     a5 = svread_ver_za64_f64_m(a5, svptrue_b64(), 1, za_in_idx);
//     a6 = svread_ver_za64_f64_m(a6, svptrue_b64(), 3, za_in_idx);
//     a7 = svread_ver_za64_f64_m(a7, svptrue_b64(), 5, za_in_idx);
//     a8 = svread_ver_za64_f64_m(a8, svptrue_b64(), 7, za_in_idx);

//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 0, a1);
//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 1, a2);
//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 2, a3);
//     svst1(svptrue_b64(), dst + (0 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 3, a4);

//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 0, a5);
//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 1, a6);
//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 2, a7);
//     svst1(svptrue_b64(), dst + (1 * SVL_d + za_in_idx) * SVL_d * 4 + SVL_d * 3, a8);
//     CONSTEXPR_FOR_STEP_END
// }

// __arm_new("za") void sme_pack_fp16_SVLx4(__fp16 *dst, __fp16 *src, int64_t ld, int64_t M, int64_t N) __arm_streaming_compatible;

// template <bool packed, bool ziped = true> static float32_t quan_per_tensor_fp16toint8(const int64_t size, const __fp16 *src, int8_t *dst) SME_STATE
// {
template <bool packed, bool ziped = true>
static float32_t quan_per_tensor_fp16toint8(const int64_t size, const __fp16 *src, int8_t *dst)
{
    __fp16 global_a_max = find_absmax_sve(src, size);
    __fp16 scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;

    svfloat16_t sv_scale = svdup_f16(scale);
    for (int64_t i = 0; i < size; i += SVL_sx4)
    {
        svbool_t pg1 = svwhilelt_b16(i, size);
        svbool_t pg2 = svwhilelt_b16(i + SVL_sx2, size);
        svfloat16_t vec1 = svld1(pg1, src + i);
        svfloat16_t vec2 = svld1(pg2, src + i + SVL_sx2);
        vec1 = svdiv_z(pg1, vec1, sv_scale);
        vec2 = svdiv_z(pg2, vec2, sv_scale);
        // optional round
        // vec1 = svrinta_z(pg1, vec1);
        // vec2 = svrinta_z(pg2, vec2);
        svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
        svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);
        svint8_t res;
        if constexpr (packed && ziped)
        {
            res = svqxtnb_s16(int_vec1);
            res = svqxtnt_s16(res, int_vec2);
        }
        else
        {
            svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
            svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
            res = svqxtnb_s16(z2);
            res = svqxtnt_s16(res, z3);
        }
        svbool_t pg_b = svwhilelt_b8(i, size);
        svst1_s8(pg_b, dst + i, res);
    }
    return static_cast<float32_t>(scale);
}

// __arm_new("za") void sme_gemm_kernel(__fp16 *A, __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming;
// inline svint8_t cvti16toi8_packed(svint16_t &z0, svint16_t &z1) {
//     svint8_t z4 = svqxtnb_s16(z0);
//     z4 = svqxtnt_s16(z4, z1);
//     return z4;
// }
// #define ENABLE_TIMER
#undef ENABLE_TIMER
#include "timer.h"

enum class PackPolicy : std::uint8_t
{
    NoPack,       // 直接把结果写进 C 矩阵
    PackRowMajor, // 先打包成行主序缓冲区
    PackColMajor  // 先打包成列主序缓冲区
};

// RowMajor NoTrans, NoTrans = MxK KxN
template <bool A_packed, bool A_ziped, bool B_packed, bool B_ziped, PackPolicy res_topack, bool transA, bool transB>
__arm_new("za") void sme_gemm_kernel(
    const __fp16 *A, const __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming
{
    asm volatile("smstart");
    TIMER_SETUP();

    /* ---------- 计算填充尺寸 ---------- */
    const int64_t pad_M = round_up(M, SVL_sx2);
    const int64_t pad_K = round_up(K, 4);
    const int64_t pad_N = round_up(N, SVL_sx2);

    /* ---------- 量化 + 打包 A ---------- */
    std::unique_ptr<int8_t[]> A_pack(new int8_t[pad_M * pad_K]);
    float32_t scale_A = 1.f;

    if constexpr (A_packed)
    {
        TIMER_ST()
        scale_A = quan_per_tensor_fp16toint8<A_packed, A_ziped>(pad_M * pad_K, A, A_pack.get());
        TIMER_ED()
        TIMER_LOG("quantize A");
    }
    else
    {
        TIMER_ST()
        std::vector<int8_t> A_tmp(M * K);
        scale_A = quan_per_tensor_fp16toint8<A_packed, A_ziped>(M * K, A, A_tmp.data());
        if constexpr (transA)
        {
            std::cout << "why A is trans? " << std::endl;
            pack_from_col_major(A_pack.get(), A_tmp.data(), M, K, M);
        }
        else
        {
            pack_from_row_major(A_pack.get(), A_tmp.data(), K, M, K);
        }
        // if (K == 256 && !A_packed && !A_ziped) {
        //     // std::cout << "using specified quantization and pack for 256 " << std::endl;
        //     scale_A = quan_per_tensor_fp16toint8_ld256(M, A, A_pack.get());
        // } else if (K == 128 && !A_packed && !A_ziped) {
        //     // std::cout << "using specified quantization and pack for 128 " << std::endl;
        //     scale_A = quan_per_tensor_fp16toint8_ld128(M, A, A_pack.get());
        // } else {
        //     std::vector<int8_t> A_tmp(M * K);
        //     scale_A = quan_per_tensor_fp16toint8<A_packed, A_ziped>(M * K, A, A_tmp.data());
        //     if constexpr (transA) {
        //         std::cout << "why A is trans? " << std::endl;
        //         pack_from_col_major(A_pack.get(), A_tmp.data(), M, K, M);
        //     } else {
        //         pack_from_row_major(A_pack.get(), A_tmp.data(), K, M, K);
        //     }
        // }

        TIMER_ED()
        TIMER_LOG("quantize pack A");
    }

    /* ---------- 量化 + 打包 B ---------- */
    std::unique_ptr<int8_t[]> B_pack(new int8_t[pad_N * pad_K]);
    float32_t scale_B = 1.f;

    if constexpr (B_packed)
    {
        TIMER_ST()
        scale_B = quan_per_tensor_fp16toint8<B_packed, B_ziped>(pad_N * pad_K, B, B_pack.get());
        TIMER_ED()
        TIMER_LOG("quantize B");
    }
    else
    {
        TIMER_ST()
        std::vector<int8_t> B_tmp(N * K);
        scale_B = quan_per_tensor_fp16toint8<B_packed, B_ziped>(N * K, B, B_tmp.data());
        if constexpr (transB)
        {
            // std::cout << "MxK NxK" << std::endl;
            pack_from_row_major(B_pack.get(), B_tmp.data(), K, N, K);
        }
        else
        {
            // std::cout << "MxK KxN" << std::endl;
            pack_from_col_major(B_pack.get(), B_tmp.data(), N, K, N);
        }
        TIMER_ED()
        TIMER_LOG("quantize pack B");
    }

    const float32_t deq_scale = scale_A * scale_B;
    if constexpr (res_topack == PackPolicy::NoPack)
    {
        TIMER_ST()
        for (int64_t i = 0; i < pad_M; i += SVL_sx2)
        {
            const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数
            for (int64_t j = 0; j < pad_N; j += SVL_sx2)
            {
                svzero_za();
                gemm_kernel_fp32_2x2<int8_t>(A_pack.get() + i * pad_K, B_pack.get() + j * pad_K, pad_K);
                store_pack_normal_dequan(C + i * N + j,
                                         N,     // ld
                                         cur_m, // 行数
                                         j,     // 列起点
                                         N,     // N stride
                                         deq_scale);
            }
        }
        TIMER_ED()
        TIMER_LOG("sme cal C NoPack");
    }
    else if constexpr (res_topack == PackPolicy::PackRowMajor)
    {
        TIMER_ST()
        __fp16 *stC = C;
        // Packing result in row major format
        for (int64_t i = 0; i < pad_M; i += SVL_sx2)
        {
            const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数
            for (int64_t j = 0; j < pad_N; j += SVL_sx2)
            {
                svzero_za();
                gemm_kernel_fp32_2x2<int8_t>(A_pack.get() + i * pad_K, B_pack.get() + j * pad_K, pad_K);
                store_pack_2x2_dequan(stC, deq_scale); // 4 za tile, each 16 SVLs
                stC += SVL_s * 64;
            }
        }
        TIMER_ED()
        TIMER_LOG("sme cal C PackRowMajor");
    }
    else if constexpr (res_topack == PackPolicy::PackColMajor)
    {
        TIMER_ST()
        __fp16 *stC = C;
        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            for (int64_t i = 0; i < pad_M; i += SVL_sx2)
            {
                const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数
                svzero_za();
                gemm_kernel_fp32_2x2<int8_t>(A_pack.get() + i * pad_K, B_pack.get() + j * pad_K, pad_K);
                store_pack_2x2_dequan_col(stC, deq_scale);
                stC += SVL_s * 64;
            }
        }
        TIMER_ED()
        TIMER_LOG("sme cal C PackColMajor");
    }
    else
    {
        static_assert(res_topack == PackPolicy::NoPack || res_topack == PackPolicy::PackRowMajor ||
                          res_topack == PackPolicy::PackColMajor,
                      "Invalid packing policy for result.");
    }

    asm volatile("smstop");
}

// void cal_C_wrapper(const int8_t *tileA, const int8_t *tileB, int64_t calK, __fp16 *tileC, int ldc, int64_t cur_m, int64_t cur_n, int64_t N,
//                    float32_t deq_scale) SME_STATE;
// template <PackPolicy res_topack>
// __arm_new("za") void cal_C_wrapper(const int8_t *tileA, const int8_t *tileB, int64_t calK, __fp16 *tileC, int ldc, int64_t cur_m, int64_t cur_n,
//                                    int64_t M, int64_t N, float32_t deq_scale) __arm_streaming {
template <PackPolicy res_topack>
void cal_C_wrapper(const int8_t *tileA,
                   const int8_t *tileB,
                   int64_t calK,
                   __fp16 *tileC,
                   __fp16 *tileC_colMajor,
                   int ldc,
                   int64_t cur_m,
                   int64_t cur_n,
                   int64_t M,
                   int64_t N,
                   float32_t deq_scale) SME_STATE
{
    const int64_t pad_N = round_up(N, SVL_sx2);
    if constexpr (res_topack == PackPolicy::NoPack)
    {
        // asm volatile("smstart");
        TIMER_ST()
        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            svzero_za();
            gemm_kernel_fp32_2x2<int8_t>(tileA, tileB + j * calK, calK);
            store_pack_normal_dequan(tileC + j,
                                     N,     // ld
                                     cur_m, // 行数
                                     j,     // 列起点
                                     N,     // N stride
                                     deq_scale);
        }
        TIMER_ED()
        TIMER_LOG("sme cal C NoPack");
    }
    else if constexpr (res_topack == PackPolicy::PackRowMajor)
    {
        // asm volatile("smstart");
        TIMER_ST()
        __fp16 *stC = tileC;
        // Packing result in row major format
        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            svzero_za();
            gemm_kernel_fp32_2x2<int8_t>(tileA, tileB + j * calK, calK);
            store_pack_2x2_dequan(stC, deq_scale); // 4 za tile, each 16 SVLs
            stC += SVL_s * 2 * SVL_s * 2;
        }

        TIMER_ED()
        TIMER_LOG("sme cal C PackRowMajor");
    }
    else if constexpr (res_topack == PackPolicy::PackColMajor)
    {
        TIMER_ST()
        // std::cout << "tiled PackColMajor is not available now" << std::endl;
        __fp16 *stC = tileC_colMajor;
        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            // const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数
            svzero_za();
            gemm_kernel_fp32_2x2<int8_t>(tileA, tileB + j * calK, calK);
            store_pack_2x2_dequan_col(stC, deq_scale);
            stC += round_up(M, SVL_s * 2) * SVL_s * 2; // !!! very big cross
        }
        TIMER_ED()
        TIMER_LOG("sme cal C PackColMajor");
    }
    else
    {
        static_assert(res_topack == PackPolicy::NoPack || res_topack == PackPolicy::PackRowMajor ||
                          res_topack == PackPolicy::PackColMajor,
                      "Invalid packing policy for result.");
    }
}

template <bool A_packed, bool A_ziped, bool B_packed, bool B_ziped, PackPolicy res_topack, bool transA, bool transB>
__arm_new("za") void sme_gemm_kernel_tiled_kernel(const __fp16 *tileA,
                                                  int lda,
                                                  const int8_t *B_pack,
                                                  float32_t scale_B,
                                                  __fp16 *C,
                                                  int ldc,
                                                  int64_t cur_m,
                                                  int64_t N,
                                                  int64_t K) __arm_streaming
{
    const int64_t pad_K = round_up(K, 4);
    const int64_t pad_N = round_up(N, SVL_sx2);
    std::unique_ptr<int8_t[]> A_pack(new int8_t[SVL_sx2 * pad_K]);
    float32_t scale_A = 1.f;
    if constexpr (A_packed)
    {
        TIMER_ST()
        scale_A = quan_per_tensor_fp16toint8<A_packed, A_ziped>(cur_m * pad_K, tileA, A_pack.get());
        TIMER_ED()
        TIMER_LOG("quantize A");
    }
    else
    {
        TIMER_ST()
        if (K == 256 && !A_packed && !A_ziped)
        {
            // std::cout << "using specified quantization and pack for 256 " << std::endl;
            scale_A = quan_per_tensor_fp16toint8_ld256(cur_m, tileA, A_pack.get());
        }
        else if (K == 128 && !A_packed && !A_ziped)
        {
            // std::cout << "using specified quantization and pack for 128 " << std::endl;
            scale_A = quan_per_tensor_fp16toint8_ld128(cur_m, tileA, A_pack.get());
        }
        else
        {
            std::vector<int8_t> A_tmp(SVL_sx2 * K);
            scale_A = quan_per_tensor_fp16toint8<A_packed, A_ziped>(cur_m * K, tileA, A_tmp.data());
            if constexpr (transA)
            {
                // std::cout << "why A is trans? " << std::endl;
                pack_from_col_major(A_pack.get(), A_tmp.data(), cur_m, K, cur_m);
            }
            else
            {
                pack_from_row_major(A_pack.get(), A_tmp.data(), K, cur_m, K);
            }
        }

        TIMER_ED()
        TIMER_LOG("quantize pack A");
    }
    const float32_t deq_scale = scale_A * scale_B;
    if constexpr (res_topack == PackPolicy::NoPack)
    {
        // asm volatile("smstart");
        TIMER_ST()
        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            svzero_za();
            gemm_kernel_fp32_2x2<int8_t>(A_pack.get(), B_pack + j * pad_K, pad_K);
            store_pack_normal_dequan(C + j, // C + i * N + j,
                                     N,     // ld
                                     cur_m, // 行数
                                     j,     // 列起点
                                     N,     // N stride
                                     deq_scale);
            // cal_C_wrapper(A_pack.get(), B_pack.get() + j * pad_K, pad_K, C + i * N + j, N, cur_m, j, N, deq_scale);
            // cal_C_wrapper(A_pack.get(), B_pack + j * pad_K, pad_K, C + j, N, cur_m, j, N, deq_scale);
        }
        TIMER_ED()
        TIMER_LOG("sme cal C NoPack");
    }
    else if constexpr (res_topack == PackPolicy::PackRowMajor)
    {
        // asm volatile("smstart");
        TIMER_ST()
        __fp16 *stC = C;
        // Packing result in row major format

        for (int64_t j = 0; j < pad_N; j += SVL_sx2)
        {
            const int8_t *pack_B = B_pack + j * pad_K;
            svzero_za();
            gemm_kernel_fp32_2x2<int8_t>(A_pack.get(), pack_B, pad_K);
            store_pack_2x2_dequan(stC, deq_scale); // 4 za tile, each 16 SVLs
            stC += SVL_s * 2 * SVL_s * 2;
        }

        TIMER_ED()
        TIMER_LOG("sme cal C PackRowMajor");
    }
    else if constexpr (res_topack == PackPolicy::PackColMajor)
    {
        TIMER_ST()
        // std::cout << "tiled PackColMajor is not available now" << std::endl;
        // __fp16 *stC = C;
        // for (int64_t j = 0; j < pad_N; j += SVL_sx2) {
        //     for (int64_t i = 0; i < pad_M; i += SVL_sx2) {
        //         const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数
        //         svzero_za();
        //         gemm_kernel_fp32_2x2<int8_t>(A_pack.get() + i * pad_K, B_pack.get() + j * pad_K, pad_K);
        //         store_pack_2x2_dequan_col(stC, deq_scale);
        //         stC += SVL_s * 2 * SVL_s * 2;
        //     }
        // }
        TIMER_ED()
        TIMER_LOG("sme cal C PackColMajor");
    }
    else
    {
        static_assert(res_topack == PackPolicy::NoPack || res_topack == PackPolicy::PackRowMajor ||
                          res_topack == PackPolicy::PackColMajor,
                      "Invalid packing policy for result.");
    }
}

template <PackPolicy pack_form>
__arm_new("za") float32_t sme_quan_pack_new_za(
    const __fp16 *src, int ld, int8_t *dst, int M, int pad_M, int N, int pad_N) __arm_streaming_compatible
{
    float32_t scale = 1.f;
    TIMER_ST()
    if constexpr (pack_form == PackPolicy::PackRowMajor)
    {
        if (N == 256)
        {
            // std::cout << "using specified quantization and pack for 256 " << std::endl;
            scale = quan_per_tensor_fp16toint8_ld256(M, src, dst);
        }
        else if (N == 128)
        {
            // std::cout << "using specified quantization and pack for 128 " << std::endl;
            scale = quan_per_tensor_fp16toint8_ld128(M, src, dst);
        }
        else
        {
            std::vector<int8_t> tmp(pad_M * pad_N);
            scale = quan_per_tensor_fp16toint8<false, false>(M * N, src, tmp.data());
            pack_from_row_major(dst, tmp.data(), N, M, N);
        }
    }
    else if constexpr (pack_form == PackPolicy::PackColMajor)
    {
        std::vector<int8_t> tmp(pad_M * pad_N);
        scale = quan_per_tensor_fp16toint8<false, false>(M * N, src, tmp.data());
        pack_from_col_major(dst, tmp.data(), M, N, M);
    }
    else
    {
        static_assert(pack_form == PackPolicy::PackRowMajor || pack_form == PackPolicy::PackColMajor,
                      "Invalid packing policy for input.");
    }
    TIMER_ED()
    TIMER_LOG("quantize pack B");
    return scale;
}

template <bool packed, bool ziped, PackPolicy pack_form>
float32_t sme_quan_pack_wrapper(const __fp16 *src, int ld, int8_t *dst, int M, int pad_M, int N, int pad_N) SME_STATE
{
    // asm volatile("smstart");
    // 测试, 要么sme_gemm_kernel_tiled开始时带一个, 要么这带一个
    float32_t scale = 1.f;
    // int64_t pad_M = round_up(int64_t x, int64_t y)
    if constexpr (packed)
    {
        TIMER_ST()
        scale = quan_per_tensor_fp16toint8<packed, ziped>(pad_M * pad_N, src, dst);
        TIMER_ED()
        TIMER_LOG("quantize B");
    }
    else
    {
        TIMER_ST()
        if constexpr (pack_form == PackPolicy::PackRowMajor)
        {
            if (N == 256 && !ziped)
            {
                // std::cout << "using specified quantization and pack for 256 " << std::endl;
                scale = quan_per_tensor_fp16toint8_ld256(M, src, dst);
            }
            else if (N == 128 && !ziped)
            {
                // std::cout << "using specified quantization and pack for 128 " << std::endl;
                scale = quan_per_tensor_fp16toint8_ld128(M, src, dst);
            }
            else
            {
                std::vector<int8_t> tmp(pad_M * pad_N);
                scale = quan_per_tensor_fp16toint8<packed, ziped>(M * N, src, tmp.data());
                pack_from_row_major(dst, tmp.data(), N, M, N);
            }
            // } else if (N == 128 && !ziped) {
            //     // std::cout << "using specified quantization and pack for 128 " << std::endl;
            //     scale = quan_per_tensor_fp16toint8_ld128(M, src, dst);
            // } else {
            //     std::vector<int8_t> tmp(SVL_sx2 * N);
            //     scale = quan_per_tensor_fp16toint8<packed, ziped>(M * N, src, tmp.data());
            //     pack_from_row_major(dst, tmp.data(), N, M, N);
            // }
            // std::vector<int8_t> tmp(SVL_sx2 * pad_N);
            // scale = quan_per_tensor_fp16toint8<packed, ziped>(M * N, src, tmp.data());
            // pack_from_row_major(dst, tmp.data(), N, M, N);
        }
        else if constexpr (pack_form == PackPolicy::PackColMajor)
        {
            // std::cout << "pack with a PackColMajor form" << std::endl;
            std::vector<int8_t> tmp(pad_M * pad_N);
            scale = quan_per_tensor_fp16toint8<packed, ziped>(M * N, src, tmp.data());
            pack_from_col_major(dst, tmp.data(), ld, M, N);
        }
        else
        {
            static_assert(pack_form == PackPolicy::PackRowMajor || pack_form == PackPolicy::PackColMajor,
                          "Invalid packing policy for input.");
        }
        TIMER_ED()
        TIMER_LOG("quantize pack B");
    }
    return scale;
}

__arm_new("za") void quan_per_block(const __fp16 *A,
                                    int lda,
                                    float32_t *scales_ptr,
                                    int8_t *A_i8,
                                    int64_t M,
                                    int64_t pad_M,
                                    int64_t K,
                                    int64_t pad_K) __arm_streaming_compatible;


template <bool A_packed, bool A_ziped, bool B_packed, bool B_ziped, PackPolicy res_topack, bool transA, bool transB>
__arm_new("za") void sme_gemm_kernel_tiled(const int8_t *A_i8,
                                           int lda,
                                           float32_t *scale_A_ptr,
                                           const __fp16 *B,
                                           int ldb,
                                           __fp16 *C,
                                           int ldc,
                                           int64_t M,
                                           int64_t N,
                                           int64_t K) __arm_streaming_compatible
{
    // void sme_gemm_kernel_tiled(const __fp16 *A, int lda, const __fp16 *B, int ldb, __fp16 *C, int ldc, int64_t M, int64_t N, int64_t K) {
    asm volatile("smstart");
    TIMER_SETUP();

    /* ---------- 计算填充尺寸 ---------- */
    const int64_t pad_M = round_up(M, SVL_sx2);
    const int64_t pad_K = round_up(K, 4);
    const int64_t pad_N = round_up(N, SVL_sx2);

    /* ---------- 量化 + 打包 B ---------- */
    std::unique_ptr<int8_t[]> B_pack(new int8_t[pad_N * pad_K]);
    float32_t scale_B = 1.f;

    if constexpr (transB)
    {
        // N x K
        scale_B = sme_quan_pack_wrapper<B_packed, B_ziped, PackPolicy::PackRowMajor>(
            B, ldb, B_pack.get(), N, pad_N, K, pad_K);
    }
    else
    {
        // K x N
        scale_B = sme_quan_pack_wrapper<B_packed, B_ziped, PackPolicy::PackColMajor>(
            B, ldb, B_pack.get(), K, pad_K, N, pad_N);
    }

    float32_t scale_A = 1.f;
    for (int64_t i = 0; i < M; i += SVL_sx2)
    {
        const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i);
        const float32_t deq_scale = scale_A_ptr[i / SVL_sx2] * scale_B;
        cal_C_wrapper<res_topack>(
            A_i8 + i * pad_K, B_pack.get(), pad_K, C + i * N, C + i * SVL_sx2, N, cur_m, 0, M, N, deq_scale);
    }

    // asm volatile("smstop");
}

template <bool A_packed, bool A_ziped, bool B_packed, bool B_ziped, PackPolicy res_topack, bool transA, bool transB>
__arm_new("za") void sme_gemm_kernel_tiled(const __fp16 *A,
                                           int lda,
                                           const __fp16 *B,
                                           int ldb,
                                           __fp16 *C,
                                           int ldc,
                                           int64_t M,
                                           int64_t N,
                                           int64_t K) __arm_streaming_compatible
{
    // void sme_gemm_kernel_tiled(const __fp16 *A, int lda, const __fp16 *B, int ldb, __fp16 *C, int ldc, int64_t M, int64_t N, int64_t K) {
    asm volatile("smstart");
    TIMER_SETUP();

    /* ---------- 计算填充尺寸 ---------- */
    const int64_t pad_M = round_up(M, SVL_sx2);
    const int64_t pad_K = round_up(K, 4);
    const int64_t pad_N = round_up(N, SVL_sx2);

    /* ---------- 量化 + 打包 B ---------- */
    std::unique_ptr<int8_t[]> B_pack(new int8_t[pad_N * pad_K]);
    float32_t scale_B = 1.f;

    if constexpr (transB)
    {
        // N x K
        scale_B = sme_quan_pack_wrapper<B_packed, B_ziped, PackPolicy::PackRowMajor>(
            B, ldb, B_pack.get(), N, pad_N, K, pad_K);
    }
    else
    {
        // K x N
        scale_B = sme_quan_pack_wrapper<B_packed, B_ziped, PackPolicy::PackColMajor>(
            B, ldb, B_pack.get(), K, pad_K, N, pad_N);
    }

    float32_t scale_A = 1.f;
    for (int64_t i = 0; i < M; i += SVL_sx2)
    {
        const __fp16 *tileA = A + i * lda;
        std::unique_ptr<int8_t[]> A_pack(new int8_t[SVL_sx2 * pad_K]);
        const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i);
        scale_A = sme_quan_pack_wrapper<A_packed, A_ziped, PackPolicy::PackRowMajor>(
            tileA, lda, A_pack.get(), cur_m, round_up(cur_m, SVL_sx2), K, pad_K);
        const float32_t deq_scale = scale_A * scale_B;
        cal_C_wrapper<res_topack>(
            A_pack.get(), B_pack.get(), pad_K, C + i * N, C + i * SVL_sx2, N, cur_m, 0, M, N, deq_scale);
    }

    // asm volatile("smstop");
}

// template <bool A_packed, bool B_packed, bool res_topack>
// __arm_new("za") void sme_gemm_kernel(const __fp16 *A, const __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming {
//     asm volatile("smstart");

//     /* ---------- 计算填充尺寸 ---------- */
//     const int64_t pad_M = round_up(M, SVL_sx2);
//     const int64_t pad_K = round_up(K, 4);
//     const int64_t pad_N = round_up(N, SVL_sx2);

//     /* ---------- 量化 + 打包 A ---------- */
//     std::unique_ptr<int8_t[]> A_pack(new int8_t[pad_M * pad_K]);
//     float32_t scale_A = 1.f;

//     if constexpr (A_packed) {
//         scale_A = quan_per_tensor_fp16toint8<A_packed>(pad_M * pad_K, A, A_pack.get());
//     } else {
//         std::vector<int8_t> A_tmp(M * K);
//         scale_A = quan_per_tensor_fp16toint8<A_packed>(M * K, A, A_tmp.data());
//         pack_from_row_major(A_pack.get(), A_tmp.data(), K, M, K);
//     }

//     /* ---------- 量化 + 打包 B ---------- */
//     std::unique_ptr<int8_t[]> B_pack(new int8_t[pad_N * pad_K]);
//     float32_t scale_B = 1.f;

//     if constexpr (B_packed) {
//         scale_B = quan_per_tensor_fp16toint8<B_packed>(pad_N * pad_K, B, B_pack.get());
//     } else {
//         std::vector<int8_t> B_tmp(N * K);
//         scale_B = quan_per_tensor_fp16toint8<B_packed>(N * K, B, B_tmp.data());
//         pack_from_row_major(B_pack.get(), B_tmp.data(), K, N, K);
//     }

//     const float32_t deq_scale = scale_A * scale_B;

//     /* ---------- 主循环 ---------- */
//     for (int64_t i = 0; i < pad_M; i += SVL_sx2) {
//         const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i); // 真实行数

//         for (int64_t j = 0; j < pad_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(A_pack.get() + i * pad_K, B_pack.get() + j * pad_K, pad_K);
//             if constexpr (res_topack) {
//                 store_pack_2x2_dequan(C + i * pad_N + j, deq_scale);
//             } else {
//                 store_pack_normal_dequan(C + i * N + j,
//                                          N,     // ld
//                                          cur_m, // 行数
//                                          j,     // 列起点
//                                          N,     // N stride
//                                          deq_scale);
//             }
//         }
//     }

//     asm volatile("smstop");
// }

// __arm_new("za") void sme_gemm_kernel(__fp16 *A, __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2), padding_K = round_up(K, 4), padding_N = round_up(N, SVL_sx2);

//     if constexpr (A_packed) {
//         int8_t *A_i8_packed = new int8_t[padding_M * padding_K];
//         float32_t scale_A = quan_per_tensor_fp16toint8(M * K, A, A_i8_packed);
//     } else {
//         int8_t *A_i8 = new int8_t[M * K];
//         int8_t *A_i8_packed = new int8_t[padding_M * padding_K];
//         float32_t scale_A = quan_per_tensor_fp16toint8(M * K, A, A_i8);
//         pack_from_row_major(A_i8_packed, A_i8, K, M, K);
//         delete[] A_i8;
//     }
//     if constexpr (B_packed) {
//         int8_t *B_i8_packed = new int8_t[padding_N * padding_K];
//         float32_t scale_B = quan_per_tensor_fp16toint8(N * K, B, B_i8_packed);
//     } else {
//         int8_t *B_i8 = new int8_t[N * K];
//         int8_t *B_i8_packed = new int8_t[padding_N * padding_K];
//         float32_t scale_B = quan_per_tensor_fp16toint8(N * K, B, B_i8);
//         pack_from_row_major(B_i8_packed, B_i8, K, N, K);
//         delete[] B_i8;
//     }

//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(A_i8_packed + i * padding_K, B_i8_packed + j * padding_K, padding_K);
//             int64_t in_block_m = i + SVL_sx2 <= M ? SVL_sx2 : M % SVL_sx2;
//             if constexpr (res_topack) {
//                 store_pack_normal_dequan(C + i * N + j, N, in_block_m, j, N, scale_A * scale_B);
//             } else {
//                 store_pack_2x2_dequan(C + i * N + j, N, in_block_m, j, N, scale_A * scale_B);
//             }
//         }
//     }
//     delete[] A_i8_packed;
//     delete[] B_i8_packed;
//     return;
// }
