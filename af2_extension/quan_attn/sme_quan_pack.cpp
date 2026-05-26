#include "../common/sve_blas.h"
#include "kernel_s8s8s32/const.h"
#include <arm_sme.h>
#include <arm_sve.h>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <memory>
#include <ostream>
#define SVL_b 64
#define SVL_h 32
#define SVL_s 16
#define SVL_d 8

#define SME_STATE __arm_streaming __arm_inout("za")

template <std::size_t Start, std::size_t Step, std::size_t... Is, class F>
__attribute__((always_inline)) constexpr void loop_step(std::index_sequence<Is...>, F &&f) SME_STATE {
    (f.template operator()<Start + Is * Step>(), ...);
}

#define CONSTEXPR_FOR_STEP_BEGIN(ITER, START, END, STEP)                                                                                             \
    loop_step<START, STEP>(                                                       \
        std::make_index_sequence<                                                 \
            ((END) > (START)                                                      \
                 ? (((END) - (START) + (STEP) - 1) / (STEP))                      \
                 : 0)>{},                                                         \
        [&]<std::size_t ITER>() SME_STATE __attribute__((always_inline)) {

#define CONSTEXPR_FOR_STEP_END                                                                                                                       \
    } );

float32_t quan_per_tensor_fp16toint8_ld256(const int64_t M, const __fp16 *src, int8_t *dst) SME_STATE {
// __arm_new("za") float32_t quan_per_tensor_fp16toint8_ld256(const int64_t M, const __fp16 *src, int8_t *dst) __arm_streaming {
    __fp16 global_a_max = find_absmax_sve(src, M * 256);
    __fp16 scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
    // asm volatile("smstart");
    constexpr int ld16 = 256;
    constexpr int ld32 = ld16 / 2;
    constexpr int ld64 = ld16 / 4;
    svfloat16_t sv_scale = svdup_f16(scale);
    int8_t *buffer_i8 = new int8_t[256];
    int32_t *buffer_i32 = reinterpret_cast<int32_t *>(buffer_i8);
    int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);
    svint32_t a1, a2, a3, a4;
    for (int64_t i = 0; i < M; i += SVL_s * 2) {
        // quan & load2za
        for (int64_t ii = 0; ii < SVL_s * 2 && i + ii < M; ii += SVL_s) {
            CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
            if (i + ii + za_in_idx < M) {
                for (int64_t j = 0; j < 256; j += SVL_h * 2) {
                    svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
                    svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
                    vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
                    vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
                    svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
                    svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
                    svint8_t res;
                    // nopacked && noziped
                    svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
                    svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
                    res = svqxtnb_s16(z2);
                    res = svqxtnt_s16(res, z3);
                    svst1(svptrue_b8(), buffer_i8 + j, res);
                }
                a1 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 0);
                a2 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 1);
                a3 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 2);
                a4 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 3);
                svwrite_hor_za32_s32_m(0, za_in_idx, svptrue_b32(), a1);
                svwrite_hor_za32_s32_m(1, za_in_idx, svptrue_b32(), a2);
                svwrite_hor_za32_s32_m(2, za_in_idx, svptrue_b32(), a3);
                svwrite_hor_za32_s32_m(3, za_in_idx, svptrue_b32(), a4);
            }

            CONSTEXPR_FOR_STEP_END

            // write back
            CONSTEXPR_FOR_STEP_BEGIN(za_idx, 0, 4, 1)
            CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
            a1 = svread_ver_za32_s32_m(a1, svptrue_b32(), za_idx, za_in_idx);
            // a2 = svread_ver_za32_s32_m(a2, svptrue_b32(), za_idx, 1);
            // a3 = svread_ver_za32_s32_m(a3, svptrue_b32(), za_idx, 2);
            // a4 = svread_ver_za32_s32_m(a4, svptrue_b32(), za_idx, 3);

            svst1(svptrue_b32(), dst_i32 + i * SVL_s * 4 + (za_idx * SVL_s + za_in_idx) * SVL_s * 2 + ii, a1);
            // svst1(svptrue_b32(), dst_i32 + (za_idx * SVL_s + 1) * SVL_s * 2, a2);
            // svst1(svptrue_b32(), dst_i32 + (za_idx * SVL_s + 2) * SVL_s * 2, a3);
            // svst1(svptrue_b32(), dst_i32 + (za_idx * SVL_s + 3) * SVL_s * 2, a4);
            CONSTEXPR_FOR_STEP_END
            CONSTEXPR_FOR_STEP_END
        }
    }
    delete[] buffer_i8;
    // asm volatile("smstop");
    return static_cast<float32_t>(scale);
}

float32_t quan_per_tensor_fp16toint8_ld128(const int64_t M, const __fp16 *src, int8_t *dst) SME_STATE {
// __arm_new("za") float32_t quan_per_tensor_fp16toint8_ld128(const int64_t M, const __fp16 *src, int8_t *dst) __arm_streaming {
    __fp16 global_a_max = find_absmax_sve(src, M * 128);
    __fp16 scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
    // asm volatile("smstart");
    constexpr int ld16 = 128;
    constexpr int ld32 = ld16 / 2;
    constexpr int ld64 = ld16 / 4;
    svfloat16_t sv_scale = svdup_f16(scale);
    int8_t *buffer_i8 = new int8_t[128]; // overwrite when second use
    int32_t *buffer_i32 = reinterpret_cast<int32_t *>(buffer_i8);
    int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);
    svint32_t a1, a2, a3, a0;
    for (int64_t i = 0; i < M; i += SVL_s * 2) {
        CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
        constexpr int64_t ii = 0;
        if (i + ii + za_in_idx < M) {
            for (int64_t j = 0; j < 128; j += SVL_h * 2) {
                svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
                svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
                vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
                vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
                svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
                svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
                svint8_t res;

                svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
                svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
                res = svqxtnb_s16(z2);
                res = svqxtnt_s16(res, z3);

                svst1(svptrue_b8(), buffer_i8 + j, res);
            }
            a0 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 0);
            a1 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 1);

            svwrite_hor_za32_s32_m(0, za_in_idx, svptrue_b32(), a0);
            svwrite_hor_za32_s32_m(1, za_in_idx, svptrue_b32(), a1);
        }
        CONSTEXPR_FOR_STEP_END

        CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
        constexpr int64_t ii = SVL_s;
        if (i + ii + za_in_idx < M) {
            for (int64_t j = 0; j < 128; j += SVL_h * 2) {
                svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
                svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
                vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
                vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
                svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
                svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
                svint8_t res;

                svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
                svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
                res = svqxtnb_s16(z2);
                res = svqxtnt_s16(res, z3);

                svst1(svptrue_b8(), buffer_i8 + j, res);
            }
            a0 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 0);
            a1 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 1);

            svwrite_hor_za32_s32_m(2, za_in_idx, svptrue_b32(), a0);
            svwrite_hor_za32_s32_m(3, za_in_idx, svptrue_b32(), a1);
        }
        CONSTEXPR_FOR_STEP_END
        // write back
        CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
        a0 = svread_ver_za32_s32_m(a0, svptrue_b32(), 0, za_in_idx);
        a2 = svread_ver_za32_s32_m(a2, svptrue_b32(), 2, za_in_idx);
        a1 = svread_ver_za32_s32_m(a1, svptrue_b32(), 1, za_in_idx);
        a3 = svread_ver_za32_s32_m(a3, svptrue_b32(), 3, za_in_idx);

        svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (0 * SVL_s + za_in_idx) * SVL_s * 2 + 0, a0);
        svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (0 * SVL_s + za_in_idx) * SVL_s * 2 + SVL_s, a2);
        svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (1 * SVL_s + za_in_idx) * SVL_s * 2 + 0, a1);
        svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (1 * SVL_s + za_in_idx) * SVL_s * 2 + SVL_s, a3);
        CONSTEXPR_FOR_STEP_END
    }
    delete[] buffer_i8;
    // asm volatile("smstop");
    return static_cast<float32_t>(scale);
}

// __arm_new("za") float32_t quan_per_tensor_fp16toint8_ld128(const int64_t M, const __fp16 *src, int8_t *dst) __arm_streaming {
//     __fp16 global_a_max = find_absmax_sve(src, M * 128);
//     __fp16 scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;
//     asm volatile("smstart");
//     constexpr int ld16 = 128;
//     constexpr int ld32 = ld16 / 2;
//     constexpr int ld64 = ld16 / 4;
//     svfloat16_t sv_scale = svdup_f16(scale);
//     int8_t *buffer_i8 = new int8_t[256]; // 128 x 2
//     int32_t *buffer_i32 = reinterpret_cast<int32_t *>(buffer_i8);
//     int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);
//     svint32_t a1, a2, a3, a4;
//     for (int64_t i = 0; i < M; i += SVL_s * 2) {
//         // quan & load2za
//         // for (int64_t ii = 0; ii < SVL_s * 2 && i + ii < M; ii += SVL_s) {
//         //      for (int64_t j = 0; j < 128; j += SVL_h * 2) {
//         //         svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
//         //         svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
//         //         vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
//         //         vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
//         //         svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//         //         svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
//         //         svint8_t res;

//         //         svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
//         //         svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
//         //         res = svqxtnb_s16(z2);
//         //         res = svqxtnt_s16(res, z3);

//         //         svst1(svptrue_b8(), buffer_i8 + j, res);
//         //     }
//         // }
//         CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
//         constexpr int64_t ii = 0;
//         if (i + ii + za_in_idx < M) {
//             for (int64_t j = 0; j < 128; j += SVL_h * 2) {
//                 svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
//                 svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
//                 vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
//                 vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
//                 svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//                 svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
//                 svint8_t res;

//                 svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
//                 svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
//                 res = svqxtnb_s16(z2);
//                 res = svqxtnt_s16(res, z3);

//                 svst1(svptrue_b8(), buffer_i8 + j, res);
//             }
//             a1 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 0);
//             a2 = svld1(svptrue_b32(), buffer_i32 + SVL_s * 1);

//             svwrite_hor_za32_s32_m(0, za_in_idx, svptrue_b32(), a1);
//             svwrite_hor_za32_s32_m(1, za_in_idx, svptrue_b32(), a2);
//         }
//         CONSTEXPR_FOR_STEP_END

//         CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
//         constexpr int64_t ii = SVL_s;
//         if (i + ii + za_in_idx < M) {
//             for (int64_t j = 0; j < 128; j += SVL_h * 2) {
//                 svfloat16_t vec1 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 0);
//                 svfloat16_t vec2 = svld1(svptrue_b16(), src + (i + ii + za_in_idx) * ld16 + j + SVL_h * 1);
//                 vec1 = svdiv_z(svptrue_b16(), vec1, sv_scale);
//                 vec2 = svdiv_z(svptrue_b16(), vec2, sv_scale);
//                 svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//                 svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);
//                 svint8_t res;

//                 svint16_t z2 = svuzp1_s16(int_vec1, int_vec2);
//                 svint16_t z3 = svuzp2_s16(int_vec1, int_vec2);
//                 res = svqxtnb_s16(z2);
//                 res = svqxtnt_s16(res, z3);

//                 svst1(svptrue_b8(), buffer_i8 + 128 + j, res);
//             }
//             a3 = svld1(svptrue_b32(), buffer_i32 + 128 + SVL_s * 0);
//             a4 = svld1(svptrue_b32(), buffer_i32 + 128 + SVL_s * 1);

//             svwrite_hor_za32_s32_m(2, za_in_idx, svptrue_b32(), a3);
//             svwrite_hor_za32_s32_m(3, za_in_idx, svptrue_b32(), a4);
//         }
//         CONSTEXPR_FOR_STEP_END
//         // write back
//         CONSTEXPR_FOR_STEP_BEGIN(za_in_idx, 0, SVL_s, 1)
//         a1 = svread_ver_za32_s32_m(a1, svptrue_b32(), 0, za_in_idx);
//         a2 = svread_ver_za32_s32_m(a2, svptrue_b32(), 2, za_in_idx);
//         a3 = svread_ver_za32_s32_m(a3, svptrue_b32(), 1, za_in_idx);
//         a4 = svread_ver_za32_s32_m(a4, svptrue_b32(), 3, za_in_idx);

//         svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (0 * SVL_s + za_in_idx) * SVL_s * 2 + 0, a1);
//         svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (0 * SVL_s + za_in_idx) * SVL_s * 2 + SVL_s, a2);
//         svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (1 * SVL_s + za_in_idx) * SVL_s * 2 + 0, a3);
//         svst1(svptrue_b32(), dst_i32 + i * SVL_s * 2 + (1 * SVL_s + za_in_idx) * SVL_s * 2 + SVL_s, a4);
//         CONSTEXPR_FOR_STEP_END
//     }
//     delete[] buffer_i8;
//     asm volatile("smstop");
//     return static_cast<float32_t>(scale);
// }