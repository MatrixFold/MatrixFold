#pragma once
#include "../common/sve_blas.h"
#include <arm_sme.h>
#include <arm_sve.h>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <utility>

#define SME_STATE __arm_streaming __arm_inout("za")
#define INIT_SME_STATE __arm_new("za") __arm_streaming

#define CONSTEXPR_FOR_BEGIN(ITER, RANGE)                                                                                                             \
    loop(std::make_index_sequence<RANGE>{}, [&]<size_t ITER>() SME_STATE __attribute__((always_inline))                \
    {

#define CONSTEXPR_FOR_END                                                                                                                            \
    }                                                                                                                                                \
    );

inline int64_t div_up(int64_t x, int64_t y) { return (x + y - 1) / y; }                          // 计算 ⌈x / y⌉
inline int64_t round_up(int64_t x, int64_t y) { return div_up(x, y) * y; }                       // 把 x “向上对齐”到 y 的整数倍
inline int64_t round_down(int64_t x, int64_t y) { return (y <= 0 or x <= 0) ? 0 : (x / y) * y; } // 把 x “向下对齐”到 y 的整数倍, 最低为0

#define ROW_ORDERED_INDEX(idx_i, idx_j, M1, N) ((idx_i) * (N) + (idx_j) * (M1))
#define COL_ORDERED_INDEX(idx_i, idx_j, M, N1) ((idx_i) * (N1) + (idx_j) * (M))

/* ============================= pack ============================= */
// void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) SME_STATE;
// void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n);
// void store_pack_normal(int32_t *dst, int64_t ld, int64_t in_block_m, svbool_t pg_n1, svbool_t pg_n2) SME_STATE;
// void store_pack_2x2(int32_t *dst) SME_STATE;
// svfloat32_t store_pack_2x2_findmax(float16_t *dst, float32_t factor) SME_STATE;

/* ============================= cal ============================= */
template <typename T> void gemm_kernel_fp32_2x2(const T *A, const T *B, int64_t K) SME_STATE {
    using vec_t = typename sve_vec<T>::type;
    svbool_t pgt = pgall<T>();
    // asm volatile("smstart");
    // std::cout << "arm_streaming_mode:" << __arm_in_streaming_mode() << std::endl;
    assert(K % 4 == 0 && "k % 4 != 0");
    for (int64_t i = 0; i < K / 4; ++i) {
        vec_t a0 = svld1(pgt, A + i * svcnt<T>() * 2);
        vec_t a1 = svld1(pgt, A + i * svcnt<T>() * 2 + svcnt<T>());
        vec_t b0 = svld1(pgt, B + i * svcnt<T>() * 2);
        vec_t b1 = svld1(pgt, B + i * svcnt<T>() * 2 + svcnt<T>());
        // std::cout << "arm_streaming_mode:" << __arm_in_streaming_mode() << std::endl;
        svmopa_za32_m(0, pgt, pgt, a0, b0);
        svmopa_za32_m(1, pgt, pgt, a0, b1);
        svmopa_za32_m(2, pgt, pgt, a1, b0);
        svmopa_za32_m(3, pgt, pgt, a1, b1);
    }
}
