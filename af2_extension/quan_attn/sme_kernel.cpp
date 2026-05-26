#include "sme_kernel.h"
#include "kernel_s8s8s32/const.h"
#include "kernel_s8s8s32/utils.h"
#include "sme_header.h"
#include <arm_sme.h>
#include <arm_sve.h>
#include <cstdint>

// static svint8_t cvti16toi8(svint16_t &z0, svint16_t &z1) {
//     svint16_t z2 = svuzp1_s16(z0, z1);
//     svint16_t z3 = svuzp2_s16(z0, z1);

//     svint8_t z4 = svqxtnb_s16(z2);
//     z4 = svqxtnt_s16(z4, z3);

//     return z4;
// }

// static float32_t quan_per_tensor(const int64_t size, const float16_t *src, int8_t *dst) SME_STATE {
//     float16_t global_a_max = find_absmax_sve(src, size);
//     float16_t scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;

//     svfloat16_t sv_scale = svdup_f16(scale);
//     for (int64_t i = 0; i < size; i += SVL_sx4) {
//         svbool_t pg1 = svwhilelt_b16(i, size);
//         svbool_t pg2 = svwhilelt_b16(i + SVL_sx2, size);
//         svfloat16_t vec1 = svld1(pg1, src + i);
//         svfloat16_t vec2 = svld1(pg2, src + i + SVL_sx2);
//         vec1 = svdiv_z(pg1, vec1, sv_scale);
//         vec2 = svdiv_z(pg2, vec2, sv_scale);
//         // optional round
//         // vec1 = svrinta_z(pg1, vec1);
//         // vec2 = svrinta_z(pg2, vec2);
//         svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
//         svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);
//         svint8_t res = cvti16toi8(int_vec1, int_vec2);
//         svbool_t pg_b = svwhilelt_b8(i, size);
//         svst1_s8(pg_b, dst + i, res);
//     }
//     return static_cast<float32_t>(scale);
// }

void store_pack_normal_dequan(__fp16 *dst, int64_t ld, int64_t in_block_m, int64_t in_block_n, int64_t max_n, float32_t alpha) SME_STATE {
    svint32_t c_32_0, c_32_1;
    svfloat32_t c_32_0_f, c_32_1_f;
    svbool_t pgt = pgall<float>();
    svfloat32_t vec_alpha = svdup_f32(alpha);

    svbool_t pg_n1 = svwhilelt_b32(in_block_n, max_n), pg_n2 = svwhilelt_b32(in_block_n + SVL_s, max_n);
    svbool_t pg_n3 = svwhilelt_b16(in_block_n, max_n);
#pragma unroll
    for (int64_t i = 0; i < SVL_s && i < in_block_m; ++i) {
        c_32_0 = svread_hor_za32_m(c_32_0, pg_n1, 0, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pg_n2, 1, i);
        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_0_f = svmul_f32_z(pg_n1, c_32_0_f, vec_alpha);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_1_f = svmul_f32_z(pg_n2, c_32_1_f, vec_alpha);

        svfloat32_t c1 = svuzp1(c_32_0_f, c_32_1_f);
        svfloat32_t c2 = svuzp2(c_32_0_f, c_32_1_f);
        svfloat16_t d = svcvt_f16_z(svptrue_b16(), c1);
        d = svcvtnt_f16_m(d, svptrue_b16(), c2);

        svst1(pg_n3, dst + i * ld, d);
    }
    __fp16 *dst_SVL = dst + SVL_s * ld;
#pragma unroll
    for (int64_t i = 0; i < SVL_s && i + SVL_s < in_block_m; ++i) {
        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 2, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 3, i);
        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_0_f = svmul_f32_z(pg_n1, c_32_0_f, vec_alpha);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_1_f = svmul_f32_z(pg_n2, c_32_1_f, vec_alpha);

        svfloat32_t c1 = svuzp1(c_32_0_f, c_32_1_f);
        svfloat32_t c2 = svuzp2(c_32_0_f, c_32_1_f);
        svfloat16_t d = svcvt_f16_z(svptrue_b16(), c1);
        d = svcvtnt_f16_m(d, svptrue_b16(), c2);
        svst1(pg_n3, dst_SVL + i * ld, d);
    }
}

// __arm_new("za") void sme_gemm_kernel(__fp16 *A, __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2), padding_K = round_up(K, 4), padding_N = round_up(N, SVL_sx2);

//     int8_t *A_i8 = new int8_t[M * K];
//     int8_t *A_i8_packed = new int8_t[padding_M * padding_K];
//     float32_t scale_A = quan_per_tensor(M * K, A, A_i8);
//     pack_from_row_major(A_i8_packed, A_i8, K, M, K);
//     delete[] A_i8;

//     int8_t *B_i8 = new int8_t[N * K];
//     int8_t *B_i8_packed = new int8_t[padding_N * padding_K];
//     float32_t scale_B = quan_per_tensor(N * K, B, B_i8);
//     pack_from_row_major(B_i8_packed, B_i8, K, N, K);
//     delete[] B_i8;

//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(A_i8_packed + i * padding_K, B_i8_packed + j * padding_K, padding_K);
//             int64_t in_block_m = i + SVL_sx2 <= M ? SVL_sx2 : M % SVL_sx2;
//             store_pack_normal_dequan(C + i * N + j, N, in_block_m, j, N, scale_A * scale_B);
//         }
//     }
//     // std::cout << "C_packed" << std::endl;
//     // print_matrix_2d<int32_t, int32_t>(pack2x2, padding_N * padding_M / SVL_s, SVL_s, SVL_s);
//     delete[] A_i8_packed;
//     delete[] B_i8_packed;
//     // delete[] pack2x2;
//     return;
// }

// __arm_new("za") void sme_gemm_kernel_pack_res(__fp16 *A, __fp16 *B, __fp16 *C, int64_t M, int64_t N, int64_t K) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2), padding_K = round_up(K, 4), padding_N = round_up(N, SVL_sx2);

//     int8_t *A_i8 = new int8_t[M * K];
//     int8_t *A_i8_packed = new int8_t[padding_M * padding_K];
//     float32_t scale_A = quan_per_tensor(M * K, A, A_i8);
//     pack_from_row_major(A_i8_packed, A_i8, K, M, K);
//     delete[] A_i8;

//     int8_t *B_i8 = new int8_t[N * K];
//     int8_t *B_i8_packed = new int8_t[padding_N * padding_K];
//     float32_t scale_B = quan_per_tensor(N * K, B, B_i8);
//     pack_from_row_major(B_i8_packed, B_i8, K, N, K);
//     delete[] B_i8;

//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(A_i8_packed + i * padding_K, B_i8_packed + j * padding_K, padding_K);
//             int64_t in_block_m = i + SVL_sx2 <= M ? SVL_sx2 : M % SVL_sx2;
//             store_pack_normal_dequan(C + i * N + j, N, in_block_m, j, N, scale_A * scale_B);
//         }
//     }
//     delete[] A_i8_packed;
//     delete[] B_i8_packed;
//     return;
// }

// __arm_new("za") float32_t
//     sme_kernel_s8s8s32_cal(int8_t *pack_A, int8_t *pack_B, float16_t *C, int64_t M, int64_t N, int64_t K, float32_t *alpha) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2), padding_K = round_up(K, 4), padding_N = round_up(N, SVL_sx2);
//     svfloat32_t vec_max = svdup_f32(0.0f), tmp;
//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(pack_A + i * padding_K, pack_B + j * padding_K, padding_K);
//             tmp = store_pack_2x2_findmax(C + i * padding_N + j * SVL_sx2, *alpha);
//             vec_max = svmax_f32_m(svptrue_b32(), vec_max, tmp);
//         }
//     }
//     float32_t max_val = svmaxv_f32(svptrue_b32(), vec_max);
//     return max_val;
// }

// ld:ori ld; in_block_m & in_block_n: ori m & n
// void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) SME_STATE {
void pack_from_row_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) {
    int64_t n4 = in_block_n & ~3;  // 向下取整到 4 的倍数
    int64_t tail = in_block_n & 3; // 剩余 0~3 个
    int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);

    int64_t padding_N = round_up(in_block_n, 4);
    for (int64_t i = 0; i < in_block_m; i += SVL_sx2) {
        for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
            for (int64_t iii = 0; iii < SVL_s && i + ii + iii < in_block_m; ++iii) {
                for (int64_t j = 0; j < n4; j += 4) {
                    int32_t *src_i32 = reinterpret_cast<int32_t *>(src + (i + ii + iii) * ld + j);
                    int64_t buffer_offset = (ROW_ORDERED_INDEX(i, 0, SVL_sx2, padding_N) + COL_ORDERED_INDEX(ii, j, SVL_sx2, 4) + iii * 4) >> 2;
                    dst_i32[buffer_offset] = *src_i32;
                }

                if (n4 < in_block_n) {
                    int64_t j = n4;
                    int64_t buffer_offset = (ROW_ORDERED_INDEX(i, 0, SVL_sx2, padding_N) + COL_ORDERED_INDEX(ii, j, SVL_sx2, 4) + iii * 4) >> 2;
                    // 手工把 4 个 byte 打包成一个 int32_t：超出边界的用 0
                    int32_t packed = 0;
                    for (int64_t k = 0; k < 4; ++k) {
                        int64_t idx = j + k;
                        int8_t v = 0;
                        if (idx < in_block_n) {
                            v = src[(i + ii + iii) * ld + idx];
                        }
                        // 将 v 放到第 k 个 byte 位 (注意：低位存 j, 高位存 j+3)
                        packed |= (int32_t(uint8_t(v)) << (k * 8));
                    }
                    dst_i32[buffer_offset] = packed;
                }
            }
        }
    }
}

// void pack_from_col_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) {

//     const int64_t pad_M = round_up(in_block_m, 4);
//     const int64_t pad_N = round_up(in_block_n, SVL_sx2);
//     const int64_t pad_N_64 = round_down(in_block_n, SVL_sx4);

//     for (int64_t j = 0; j < pad_N_64; j += SVL_sx4) {
//         for (int64_t i = 0; i < pad_M; i += 4) {
//             svbool_t pg = svwhilelt_b8(j, in_block_n);
//             svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
//             svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
//             svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
//             svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
//             svint8_t z5, z6, z7, z8;
//             z5 = svzip1(z1, z2);
//             z6 = svzip2(z1, z2);
//             z7 = svzip1(z3, z4);
//             z8 = svzip2(z3, z4);
//             svint16_t z9 = svreinterpret_s16(z5);
//             svint16_t z10 = svreinterpret_s16(z6);
//             svint16_t z11 = svreinterpret_s16(z7);
//             svint16_t z12 = svreinterpret_s16(z8);

//             svint16_t z13 = svzip1(z9, z11); // store1 s16
//             svint16_t z14 = svzip2(z9, z11);
//             svint16_t z15 = svzip1(z10, z12);
//             svint16_t z16 = svzip2(z10, z12);

//             svint8_t z17 = svreinterpret_s8(z13);
//             svint8_t z18 = svreinterpret_s8(z14);
//             svint8_t z19 = svreinterpret_s8(z15);
//             svint8_t z20 = svreinterpret_s8(z16);
//             svst1(svptrue_b8(), dst, z17);
//             dst += SVL_sx4;
//             svst1(svptrue_b8(), dst, z18);
//             dst += SVL_sx4;
//             svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
//             svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
//         }
//     }
//     if (in_block_n - pad_N_64 == 0) {
//         return;
//     } else if (in_block_n - pad_N_64 < SVL_sx2) {
//         int64_t j = pad_N_64;
//         for (int64_t i = 0; i < pad_M; i += 4) {
//             svbool_t pg = svwhilelt_b8(j, in_block_n);
//             svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
//             svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
//             svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
//             svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
//             svint8_t z5, z6, z7, z8;
//             z5 = svzip1(z1, z2);
//             z7 = svzip1(z3, z4);
//             svint16_t z9 = svreinterpret_s16(z5);
//             svint16_t z11 = svreinterpret_s16(z7);

//             svint16_t z13 = svzip1(z9, z11); // store1 s16
//             svint16_t z14 = svzip2(z9, z11);

//             svint8_t z17 = svreinterpret_s8(z13);
//             svint8_t z18 = svreinterpret_s8(z14);
//             svst1(svptrue_b8(), dst, z17);
//             dst += SVL_sx4;
//             svst1(svptrue_b8(), dst, z18);
//             dst += SVL_sx4;
//         }
//     } else {
//         int64_t j = pad_N_64;
//         for (int64_t i = 0; i < pad_M; i += 4) {
//             svbool_t pg = svwhilelt_b8(j, in_block_n);
//             svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
//             svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
//             svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
//             svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
//             svint8_t z5, z6, z7, z8;
//             z5 = svzip1(z1, z2);
//             z6 = svzip2(z1, z2);
//             z7 = svzip1(z3, z4);
//             z8 = svzip2(z3, z4);
//             svint16_t z9 = svreinterpret_s16(z5);
//             svint16_t z10 = svreinterpret_s16(z6);
//             svint16_t z11 = svreinterpret_s16(z7);
//             svint16_t z12 = svreinterpret_s16(z8);

//             svint16_t z13 = svzip1(z9, z11); // store1 s16
//             svint16_t z14 = svzip2(z9, z11);
//             svint16_t z15 = svzip1(z10, z12);
//             svint16_t z16 = svzip2(z10, z12);

//             svint8_t z17 = svreinterpret_s8(z13);
//             svint8_t z18 = svreinterpret_s8(z14);
//             svint8_t z19 = svreinterpret_s8(z15);
//             svint8_t z20 = svreinterpret_s8(z16);
//             svst1(svptrue_b8(), dst, z17);
//             dst += SVL_sx4;
//             svst1(svptrue_b8(), dst, z18);
//             dst += SVL_sx4;
//             svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
//             svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
//         }
//     }
// }
__arm_new("za") void quan_per_block(const __fp16 *A,
                                    int lda,
                                    float32_t *scales_ptr,
                                    int8_t *A_i8,
                                    int64_t M,
                                    int64_t pad_M,
                                    int64_t K,
                                    int64_t pad_K) __arm_streaming_compatible
{
    std::unique_ptr<int8_t[]> A_pack(new int8_t[SVL_sx2 * pad_K]);
    for (int64_t i = 0; i < M; i += SVL_sx2)
    {
        const int64_t cur_m = std::min<int64_t>(SVL_sx2, M - i);
        scales_ptr[i / SVL_sx2] = sme_quan_pack_wrapper<false, false, PackPolicy::PackRowMajor>(
            A + i * lda, lda, A_i8 + i * pad_K, cur_m, round_up(cur_m, SVL_sx2), K, pad_K);
    }
}

// SVLx4
void pack_from_col_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) {

    const int64_t pad_M = round_up(in_block_m, 4);
    const int64_t pad_N = round_up(in_block_n, SVL_sx2);
    const int64_t pad_N_64 = round_down(in_block_n, SVL_sx4);
    int64_t j = 0;
    // ld one int8 = SVL_sx4
    for (; j + SVL_sx4 <= in_block_n; j += SVL_sx4) {
        for (int64_t i = 0; i < pad_M; i += 4) {
            svbool_t pg = svwhilelt_b8(j, in_block_n);
            svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
            svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
            svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
            svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
            svint8_t z5, z6, z7, z8;
            z5 = svzip1(z1, z2);
            z6 = svzip2(z1, z2);
            z7 = svzip1(z3, z4);
            z8 = svzip2(z3, z4);
            svint16_t z9 = svreinterpret_s16(z5);
            svint16_t z10 = svreinterpret_s16(z6);
            svint16_t z11 = svreinterpret_s16(z7);
            svint16_t z12 = svreinterpret_s16(z8);

            svint16_t z13 = svzip1(z9, z11); // store1 s16
            svint16_t z14 = svzip2(z9, z11);
            svint16_t z15 = svzip1(z10, z12);
            svint16_t z16 = svzip2(z10, z12);

            svint8_t z17 = svreinterpret_s8(z13);
            svint8_t z18 = svreinterpret_s8(z14);
            svint8_t z19 = svreinterpret_s8(z15);
            svint8_t z20 = svreinterpret_s8(z16);
            svst1(svptrue_b8(), dst, z17);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst, z18);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
        }
    }
    if (j + SVL_sx4 == in_block_n) {
        for (int64_t i = 0; i < pad_M; i += 4) {
            svbool_t pg = svwhilelt_b8(j, in_block_n);
            svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
            svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
            svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
            svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
            svint8_t z5, z6, z7, z8;
            z5 = svzip1(z1, z2);
            z6 = svzip2(z1, z2);
            z7 = svzip1(z3, z4);
            z8 = svzip2(z3, z4);
            svint16_t z9 = svreinterpret_s16(z5);
            svint16_t z10 = svreinterpret_s16(z6);
            svint16_t z11 = svreinterpret_s16(z7);
            svint16_t z12 = svreinterpret_s16(z8);

            svint16_t z13 = svzip1(z9, z11); // store1 s16
            svint16_t z14 = svzip2(z9, z11);
            svint16_t z15 = svzip1(z10, z12);
            svint16_t z16 = svzip2(z10, z12);

            svint8_t z17 = svreinterpret_s8(z13);
            svint8_t z18 = svreinterpret_s8(z14);
            svint8_t z19 = svreinterpret_s8(z15);
            svint8_t z20 = svreinterpret_s8(z16);
            svst1(svptrue_b8(), dst, z17);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst, z18);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
        }
        return;
    } else if (j + SVL_sx2 < in_block_n) {
        for (int64_t i = 0; i < pad_M; i += 4) {
            svbool_t pg = svwhilelt_b8(j, in_block_n);
            svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
            svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
            svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
            svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
            svint8_t z5, z6, z7, z8;
            z5 = svzip1(z1, z2);
            z6 = svzip2(z1, z2);
            z7 = svzip1(z3, z4);
            z8 = svzip2(z3, z4);
            svint16_t z9 = svreinterpret_s16(z5);
            svint16_t z10 = svreinterpret_s16(z6);
            svint16_t z11 = svreinterpret_s16(z7);
            svint16_t z12 = svreinterpret_s16(z8);

            svint16_t z13 = svzip1(z9, z11); // store1 s16
            svint16_t z14 = svzip2(z9, z11);
            svint16_t z15 = svzip1(z10, z12);
            svint16_t z16 = svzip2(z10, z12);

            svint8_t z17 = svreinterpret_s8(z13);
            svint8_t z18 = svreinterpret_s8(z14);
            svint8_t z19 = svreinterpret_s8(z15);
            svint8_t z20 = svreinterpret_s8(z16);
            svst1(svptrue_b8(), dst, z17);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst, z18);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
            svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
        }
    } else if (j + SVL_sx2 >= in_block_n) {
        for (int64_t i = 0; i < pad_M; i += 4) {
            svbool_t pg = svwhilelt_b8(j, in_block_n);
            svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
            svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
            svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
            svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
            svint8_t z5, z6, z7, z8;
            z5 = svzip1(z1, z2);
            z7 = svzip1(z3, z4);
            svint16_t z9 = svreinterpret_s16(z5);
            svint16_t z11 = svreinterpret_s16(z7);

            svint16_t z13 = svzip1(z9, z11); // store1 s16
            svint16_t z14 = svzip2(z9, z11);

            svint8_t z17 = svreinterpret_s8(z13);
            svint8_t z18 = svreinterpret_s8(z14);
            svst1(svptrue_b8(), dst, z17);
            dst += SVL_sx4;
            svst1(svptrue_b8(), dst, z18);
            dst += SVL_sx4;
        }
    }
}

// __arm_new("za") void sme_pack_fp16_SVLx4(__fp16 *dst, __fp16 *src, int64_t ld, int64_t M, int64_t N) __arm_streaming_compatible {
//     float64_t *dst_f64 = reinterpret_cast<float64_t *>(dst);
//     float64_t *src_f64 = reinterpret_cast<float64_t *>(src);
//     int64_t ld64 = ld / 4;
//     int64_t pad_M = round_up(M, SVL_d * 4);
//     int64_t pad_N = round_up(N, 64);

//     assert(N == 256 && "N must be 256");
//     for (int64_t i = 0; i < M; i += SVL_d * 4) {                          // for za parallel SVL_s x 2 -> SVL_d x 4
//         for (int64_t ii = 0; ii < SVL_d * 4 && i + ii < M; ii += SVL_d) { // pack with a step of SVL_d
//             // for (int j = 0; j < N; j += SVL_d * 8) {
//             int j = 0;
//             int read_M = std::min(SVL_d, M - i - ii);
//             switch (read_M) {
//             case 1:
//                 sme_pack_fp16_SVLx4_kernel_1x8<1>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 2:
//                 sme_pack_fp16_SVLx4_kernel_1x8<2>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 3:
//                 sme_pack_fp16_SVLx4_kernel_1x8<3>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 4:
//                 sme_pack_fp16_SVLx4_kernel_1x8<4>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 5:
//                 sme_pack_fp16_SVLx4_kernel_1x8<5>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 6:
//                 sme_pack_fp16_SVLx4_kernel_1x8<6>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 7:
//                 sme_pack_fp16_SVLx4_kernel_1x8<7>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             case 8:
//                 sme_pack_fp16_SVLx4_kernel_1x8<8>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64 + j, ld64, M, N);
//                 break;
//             default:;
//             }
//         }
//     }
// }

// __arm_new("za") void sme_pack_fp16_SVLx4(__fp16 *dst, __fp16 *src, int64_t ld, int64_t M, int64_t N) __arm_streaming_compatible {
//     float64_t *dst_f64 = reinterpret_cast<float64_t *>(dst);
//     float64_t *src_f64 = reinterpret_cast<float64_t *>(src);
//     int64_t ld64 = ld / 4;
//     int64_t pad_M = round_up(M, SVL_d * 4);
//     int64_t pad_N = round_up(N, 64);

//     assert(N == 256 && "N must be 256");
//     if (N == 256) {
//         for (int64_t i = 0; i < M; i += SVL_d * 4) {                          // for za parallel SVL_s x 2 -> SVL_d x 4
//             for (int64_t ii = 0; ii < SVL_d * 4 && i + ii < M; ii += SVL_d) { // pack with a step of SVL_d
//                 int read_M = std::min(SVL_d, M - i - ii);
//                 switch (read_M) {
//                 case 1:
//                     sme_pack_fp16_SVLx4_kernel_1x8<1>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 2:
//                     sme_pack_fp16_SVLx4_kernel_1x8<2>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 3:
//                     sme_pack_fp16_SVLx4_kernel_1x8<3>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 4:
//                     sme_pack_fp16_SVLx4_kernel_1x8<4>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 5:
//                     sme_pack_fp16_SVLx4_kernel_1x8<5>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 6:
//                     sme_pack_fp16_SVLx4_kernel_1x8<6>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 7:
//                     sme_pack_fp16_SVLx4_kernel_1x8<7>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 8:
//                     sme_pack_fp16_SVLx4_kernel_1x8<8>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 default:;
//                 }
//             }
//         }
//     } else if (N == 128) {
//         for (int64_t i = 0; i < M; i += SVL_d * 4) {                              // for za parallel SVL_s x 2 -> SVL_d x 4
//             for (int64_t ii = 0; ii < SVL_d * 4 && i + ii < M; ii += SVL_d * 2) { // pack with a step of SVL_d
//                 int read_M = std::min(SVL_d * 2, M - i - ii);
//                 switch (read_M) {
//                 case 1:
//                     sme_pack_fp16_SVLx4_kernel_2x4<1>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 2:
//                     sme_pack_fp16_SVLx4_kernel_2x4<2>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 3:
//                     sme_pack_fp16_SVLx4_kernel_2x4<3>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 4:
//                     sme_pack_fp16_SVLx4_kernel_2x4<4>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 5:
//                     sme_pack_fp16_SVLx4_kernel_2x4<5>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 6:
//                     sme_pack_fp16_SVLx4_kernel_2x4<6>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 7:
//                     sme_pack_fp16_SVLx4_kernel_2x4<7>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 8:
//                     sme_pack_fp16_SVLx4_kernel_2x4<8>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 default:;
//                 }
//             }
//         }
//     } else if (N == 64) {
//         for (int64_t i = 0; i < M; i += SVL_d * 4) {                              // for za parallel SVL_s x 2 -> SVL_d x 4
//             for (int64_t ii = 0; ii < SVL_d * 4 && i + ii < M; ii += SVL_d * 4) { // pack with a step of SVL_d
//                 int read_M = std::min(SVL_d * 4, M - i - ii);
//                 switch (read_M) {
//                 case 1:
//                     sme_pack_fp16_SVLx4_kernel_4x2<1>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 2:
//                     sme_pack_fp16_SVLx4_kernel_4x2<2>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 3:
//                     sme_pack_fp16_SVLx4_kernel_4x2<3>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 4:
//                     sme_pack_fp16_SVLx4_kernel_4x2<4>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 5:
//                     sme_pack_fp16_SVLx4_kernel_4x2<5>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 6:
//                     sme_pack_fp16_SVLx4_kernel_4x2<6>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 7:
//                     sme_pack_fp16_SVLx4_kernel_4x2<7>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 case 8:
//                     sme_pack_fp16_SVLx4_kernel_4x2<8>(dst_f64 + i * 64 + ii, src_f64 + (i + ii) * ld64, ld64, M, N);
//                     break;
//                 default:;
//                 }
//             }
//         }
//     } else {
//         throw std::runtime_error("unsupported N pack, check (b,q,a)'s a");
//     }
// }

// void pack_from_col_major(int8_t *dst, int8_t *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) {
//     int64_t pad_M = round_up(in_block_m, 4);
//     int64_t pad_N = round_up(in_block_n, SVL_sx2);

//     // step in pad_N >= 64
//     if (pad_N < SVL_sx4) {
//         for (int64_t j = 0; j < pad_N; j += SVL_sx4) {
//             for (int64_t i = 0; i < pad_M; i += 4) {
//                 svbool_t pg = svwhilelt_b8(j, in_block_n);
//                 svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
//                 svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
//                 svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
//                 svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
//                 svint8_t z5, z6, z7, z8;
//                 z5 = svzip1(z1, z2);
//                 z7 = svzip1(z3, z4);
//                 svint16_t z9 = svreinterpret_s16(z5);
//                 svint16_t z11 = svreinterpret_s16(z7);

//                 svint16_t z13 = svzip1(z9, z11); // store1 s16
//                 svint16_t z14 = svzip2(z9, z11);

//                 svint8_t z17 = svreinterpret_s8(z13);
//                 svint8_t z18 = svreinterpret_s8(z14);
//                 svst1(svptrue_b8(), dst, z17);
//                 dst += SVL_sx4;
//                 svst1(svptrue_b8(), dst, z18);
//                 dst += SVL_sx4;
//             }
//         }
//     } else {
//         for (int64_t j = 0; j < pad_N; j += SVL_sx4) {

//             for (int64_t i = 0; i < pad_M; i += 4) {
//                 svbool_t pg = svwhilelt_b8(j, in_block_n);
//                 svint8_t z1 = i < in_block_m ? svld1_s8(pg, src + i * ld + j) : svdup_s8(0);
//                 svint8_t z2 = i + 1 < in_block_m ? svld1_s8(pg, src + (i + 1) * ld + j) : svdup_s8(0);
//                 svint8_t z3 = i + 2 < in_block_m ? svld1_s8(pg, src + (i + 2) * ld + j) : svdup_s8(0);
//                 svint8_t z4 = i + 3 < in_block_m ? svld1_s8(pg, src + (i + 3) * ld + j) : svdup_s8(0);
//                 svint8_t z5, z6, z7, z8;
//                 z5 = svzip1(z1, z2);
//                 z6 = svzip2(z1, z2);
//                 z7 = svzip1(z3, z4);
//                 z8 = svzip2(z3, z4);
//                 svint16_t z9 = svreinterpret_s16(z5);
//                 svint16_t z10 = svreinterpret_s16(z6);
//                 svint16_t z11 = svreinterpret_s16(z7);
//                 svint16_t z12 = svreinterpret_s16(z8);

//                 svint16_t z13 = svzip1(z9, z11); // store1 s16
//                 svint16_t z14 = svzip2(z9, z11);
//                 svint16_t z15 = svzip1(z10, z12);
//                 svint16_t z16 = svzip2(z10, z12);

//                 svint8_t z17 = svreinterpret_s8(z13);
//                 svint8_t z18 = svreinterpret_s8(z14);
//                 svint8_t z19 = svreinterpret_s8(z15);
//                 svint8_t z20 = svreinterpret_s8(z16);
//                 svst1(svptrue_b8(), dst, z17);
//                 dst += SVL_sx4;
//                 svst1(svptrue_b8(), dst, z18);
//                 dst += SVL_sx4;
//                 svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2, z19);
//                 svst1(svptrue_b8(), dst - SVL_sx4 * 2 + pad_M * SVL_sx2 + SVL_sx4, z20);
//             }
//         }
//     }
// }

void store_pack_normal(int32_t *dst, int64_t ld, int64_t in_block_m, svbool_t pg_n1, svbool_t pg_n2) SME_STATE {
    svint32_t c_32_0, c_32_1;
    svbool_t pgt = pgall<float>();
#pragma unroll
    for (int64_t i = 0; i < SVL_s && i < in_block_m; ++i) {
        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 0, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 1, i);
        svst1(pg_n1, dst + i * ld, c_32_0);
        svst1(pg_n2, dst + i * ld + SVL_s, c_32_1);
    }
    int32_t *dst_SVL = dst + SVL_s * ld;
#pragma unroll
    for (int64_t i = 0; i < SVL_s && i + SVL_s < in_block_m; ++i) {
        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 2, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 3, i);
        svst1(pg_n1, dst_SVL + i * ld, c_32_0);
        svst1(pg_n2, dst_SVL + i * ld + SVL_s, c_32_1);
    }
}

svfloat32_t store_pack_2x2_findmax(float16_t *dst, float32_t factor) SME_STATE {
    svint32_t c_32_0, c_32_1, c_32_2, c_32_3;
    svfloat32_t c_32_0_f, c_32_1_f, c_32_2_f, c_32_3_f;
    svfloat16_t c_16_0_f, c_16_1_f;
    svbool_t pgt = svptrue_b8();
    svfloat32_t fp32max = svdup_f32(0.0f);
    svfloat32_t svfactor = svdup_f32(factor);
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 0, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 0, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 0, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 0, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_0_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_1_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_2_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_3_f));

        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 2, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 2, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 2, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 2, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_0_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_1_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_2_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_3_f));
    }
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 1, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 1, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 1, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 1, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_0_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_1_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_2_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_3_f));

        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 3, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 3, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 3, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 3, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_0_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_1_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_2_f));
        fp32max = svmax_f32_m(pgt, fp32max, svabs_f32_z(pgt, c_32_3_f));
    }

    return fp32max;
}

void store_pack_2x2_dequan_col(__fp16 *dst, float32_t factor) SME_STATE {
    svint32_t c_32_0, c_32_1, c_32_2, c_32_3;
    svfloat32_t c_32_0_f, c_32_1_f, c_32_2_f, c_32_3_f;
    svfloat16_t c_16_0_f, c_16_1_f;
    svbool_t pgt = svptrue_b8();
    svfloat32_t fp32max = svdup_f32(0.0f);
    svfloat32_t svfactor = svdup_f32(factor);
    __fp16 *dst_tmp = dst;
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 0, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 0, i + 1);
        c_32_2 = svread_hor_za32_m(c_32_2, pgt, 0, i + 2);
        c_32_3 = svread_hor_za32_m(c_32_3, pgt, 0, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 1, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 1, i + 1);
        c_32_2 = svread_hor_za32_m(c_32_2, pgt, 1, i + 2);
        c_32_3 = svread_hor_za32_m(c_32_3, pgt, 1, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;
    }
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 2, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 2, i + 1);
        c_32_2 = svread_hor_za32_m(c_32_2, pgt, 2, i + 2);
        c_32_3 = svread_hor_za32_m(c_32_3, pgt, 2, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        c_32_0 = svread_hor_za32_m(c_32_0, pgt, 3, i);
        c_32_1 = svread_hor_za32_m(c_32_1, pgt, 3, i + 1);
        c_32_2 = svread_hor_za32_m(c_32_2, pgt, 3, i + 2);
        c_32_3 = svread_hor_za32_m(c_32_3, pgt, 3, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;
    }
    return;
}

void store_pack_2x2_dequan(__fp16 *dst, float32_t factor) SME_STATE {
    svint32_t c_32_0, c_32_1, c_32_2, c_32_3;
    svfloat32_t c_32_0_f, c_32_1_f, c_32_2_f, c_32_3_f;
    svfloat16_t c_16_0_f, c_16_1_f;
    svbool_t pgt = svptrue_b8();
    svfloat32_t fp32max = svdup_f32(0.0f);
    svfloat32_t svfactor = svdup_f32(factor);
    __fp16 *dst_tmp = dst;
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 0, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 0, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 0, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 0, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 2, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 2, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 2, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 2, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;
    }
    for (int64_t i = 0; i < SVL_s; i += 4) {
        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 1, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 1, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 1, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 1, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;

        c_32_0 = svread_ver_za32_m(c_32_0, pgt, 3, i);
        c_32_1 = svread_ver_za32_m(c_32_1, pgt, 3, i + 1);
        c_32_2 = svread_ver_za32_m(c_32_2, pgt, 3, i + 2);
        c_32_3 = svread_ver_za32_m(c_32_3, pgt, 3, i + 3);

        c_32_0_f = svcvt_f32_s32_z(pgt, c_32_0);
        c_32_1_f = svcvt_f32_s32_z(pgt, c_32_1);
        c_32_2_f = svcvt_f32_s32_z(pgt, c_32_2);
        c_32_3_f = svcvt_f32_s32_z(pgt, c_32_3);

        c_32_0_f = svmul_f32_z(pgt, c_32_0_f, svfactor);
        c_32_1_f = svmul_f32_z(pgt, c_32_1_f, svfactor);
        c_32_2_f = svmul_f32_z(pgt, c_32_2_f, svfactor);
        c_32_3_f = svmul_f32_z(pgt, c_32_3_f, svfactor);

        c_16_0_f = svcvt_f16_f32_m(c_16_0_f, pgt, c_32_0_f);
        c_16_0_f = svcvtnt_f16_f32_m(c_16_0_f, pgt, c_32_2_f);
        c_16_1_f = svcvt_f16_f32_m(c_16_1_f, pgt, c_32_1_f);
        c_16_1_f = svcvtnt_f16_f32_m(c_16_1_f, pgt, c_32_3_f);

        svst1_f16(pgt, dst, c_16_0_f);
        dst += SVL_sx2;
        svst1_f16(pgt, dst, c_16_1_f);
        dst += SVL_sx2;
    }
    return;
}

void store_pack_2x2(int32_t *dst) SME_STATE {
    svint32_t c_32_0, c_32_1;
    svbool_t pgt = pgall<float>();

    for (int64_t i = 0; i < SVL_s; i += 4) {
#pragma unroll
        for (int64_t way = 0; way < 4; way++) {
            c_32_0 = svread_ver_za32_m(c_32_0, pgt, 0, i + way);
            svst1(pgt, dst, c_32_0);
            dst += SVL_s;
        }
#pragma unroll
        for (int64_t way = 0; way < 4; way++) {
            c_32_1 = svread_ver_za32_m(c_32_1, pgt, 2, i + way);
            svst1(pgt, dst, c_32_1);
            dst += SVL_s;
        }
    }
    for (int64_t i = 0; i < SVL_s; i += 4) {
#pragma unroll
        for (int64_t way = 0; way < 4; way++) {
            c_32_0 = svread_ver_za32_m(c_32_0, pgt, 1, i + way);
            svst1(pgt, dst, c_32_0);
            dst += SVL_s;
        }
#pragma unroll
        for (int64_t way = 0; way < 4; way++) {
            c_32_1 = svread_ver_za32_m(c_32_1, pgt, 3, i + way);
            svst1(pgt, dst, c_32_1);
            dst += SVL_s;
        }
    }
}

// __arm_new("za") float32_t sme_kernel_s8s8s8(int8_t *A, int8_t *B, int8_t *C, int64_t M, int64_t N, int64_t K, float32_t *alpha) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2);
//     int64_t padding_K = round_up(K, 4);
//     int64_t padding_N = round_up(N, SVL_sx2);
//     int8_t *pack_A = new int8_t[padding_M * padding_K]();
//     int8_t *pack_B = new int8_t[padding_N * padding_K]();
//     pack_from_row_major(pack_A, A, K, M, K);
//     pack_from_row_major(pack_B, B, K, N, K);

//     float16_t *pack2x2 = new float16_t[padding_M * padding_N]();
//     svfloat32_t vec_max = svdup_f32(0.0f), tmp;
//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(pack_A + i * padding_K, pack_B + j * padding_K, padding_K);
//             tmp = store_pack_2x2_findmax(pack2x2 + i * padding_N + j * SVL_sx2, *alpha);
//             vec_max = svmax_f32_m(svptrue_b32(), vec_max, tmp);
//         }
//     }
//     // std::cout << "C_sme(fp16)" << std::endl;
//     // print_matrix_2d<float16_t, float32_t>(pack2x2, padding_M, padding_N, padding_N);

//     delete[] pack_A;
//     delete[] pack_B;
//     float32_t max_val = svmaxv_f32(svptrue_b32(), vec_max);
//     float32_t scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
//     svfloat16_t sv_scale = svdup_n_f16(static_cast<__fp16>(scale));
//     sv_scale = svadd_z(svptrue_b16(), sv_scale, svdup_n_f16(fp16_eps));
//     for (int64_t i = 0; i < padding_M * padding_N; i += SVL_sx4) {
//         svfloat16_t vec1 = svld1(svptrue_b16(), pack2x2 + i);
//         svfloat16_t vec2 = svld1(svptrue_b16(), pack2x2 + i + SVL_sx2);

//         vec1 = svdiv_f16_z(svptrue_b16(), vec1, sv_scale);
//         vec2 = svdiv_f16_z(svptrue_b16(), vec2, sv_scale);

//         /* optional round */
//         svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//         svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);

//         svint8_t res = cvti16toi8_packed(int_vec1, int_vec2);
//         svst1_s8(svptrue_b8(), C + i, res);
//     }

//     delete[] pack2x2;

//     return scale;
// }

// __arm_new("za") float32_t sme_kernel_init(int8_t *A, int8_t *B, int8_t *C, int64_t M, int64_t N, int64_t K, float32_t* alpha) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2);
//     int64_t padding_K = round_up(K, 4);
//     int64_t padding_N = round_up(N, SVL_sx2);
//     int8_t *pack_A = new int8_t[padding_M * padding_K]();
//     int8_t *pack_B = new int8_t[padding_N * padding_K]();
//     pack_from_row_major(pack_A, A, K, M, K);
//     pack_from_row_major(pack_B, B, K, N, K);

//     float16_t *pack2x2 = new float16_t[padding_M * padding_N]();
//     svfloat32_t vec_max = svdup_f32(0.0f), tmp;
//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(pack_A + i * padding_K, pack_B + j * padding_K, padding_K);
//             tmp = store_pack_2x2_findmax(pack2x2 + i * padding_N + j * SVL_sx2, *alpha);
//             vec_max = svmax_f32_m(svptrue_b32(), vec_max, tmp);
//         }
//     }
//     std::cout << "C_sme(fp16)" << std::endl;
//     print_matrix_2d<float16_t, float32_t>(pack2x2, padding_M, padding_N, padding_N);

//     delete[] pack_A;
//     delete[] pack_B;
//     float32_t max_val = svmaxv_f32(svptrue_b32(), vec_max);
//     float32_t scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
//     svfloat16_t sv_scale = svdup_n_f16(static_cast<__fp16>(scale));
//     sv_scale = svadd_z(svptrue_b16(), sv_scale, svdup_n_f16(fp16_eps));
//     for (int64_t i = 0; i < padding_M * padding_N; i += SVL_sx4) {
//         svfloat16_t vec1 = svld1(svptrue_b16(), pack2x2 + i);
//         svfloat16_t vec2 = svld1(svptrue_b16(), pack2x2 + i + SVL_sx2);

//         vec1 = svdiv_f16_z(svptrue_b16(), vec1, sv_scale);
//         vec2 = svdiv_f16_z(svptrue_b16(), vec2, sv_scale);

//         /* optional round */
//         svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//         svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);

//         svint8_t res = cvti16toi8_packed(int_vec1, int_vec2);
//         svst1_s8(svptrue_b8(), C + i, res);
//     }

//     delete[] pack2x2;

//     return scale;
// }

// __arm_new("za") float32_t sme_kernel_pass(int8_t *A, int8_t *B, int8_t *C, int64_t M, int64_t N, int64_t K, float32_t* alpha) __arm_streaming {
//     asm volatile("smstart");
//     int64_t padding_M = round_up(M, SVL_sx2);
//     int64_t padding_K = round_up(K, 4);
//     int64_t padding_N = round_up(N, SVL_sx2);
//     int8_t *pack_A = new int8_t[padding_M * padding_K]();
//     int8_t *pack_B = new int8_t[padding_N * padding_K]();
//     pack_from_row_major(pack_A, A, K, M, K);
//     pack_from_row_major(pack_B, B, K, N, K);

//     float16_t *pack2x2 = new float16_t[padding_M * padding_N]();
//     svfloat32_t vec_max = svdup_f32(0.0f), tmp;
//     for (int64_t i = 0; i < padding_M; i += SVL_sx2) {
//         for (int64_t j = 0; j < padding_N; j += SVL_sx2) {
//             svzero_za();
//             gemm_kernel_fp32_2x2<int8_t>(pack_A + i * padding_K, pack_B + j * padding_K, padding_K);
//             tmp = store_pack_2x2_findmax(pack2x2 + i * padding_N + j * SVL_sx2, *alpha);
//             vec_max = svmax_f32_m(svptrue_b32(), vec_max, tmp);
//         }
//     }
//     std::cout << "C_sme(fp16)" << std::endl;
//     print_matrix_2d<float16_t, float32_t>(pack2x2, padding_M, padding_N, padding_N);

//     delete[] pack_A;
//     delete[] pack_B;
//     float32_t max_val = svmaxv_f32(svptrue_b32(), vec_max);
//     float32_t scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
//     svfloat16_t sv_scale = svdup_n_f16(static_cast<__fp16>(scale));
//     sv_scale = svadd_z(svptrue_b16(), sv_scale, svdup_n_f16(fp16_eps));
//     for (int64_t i = 0; i < padding_M * padding_N; i += SVL_sx4) {
//         svfloat16_t vec1 = svld1(svptrue_b16(), pack2x2 + i);
//         svfloat16_t vec2 = svld1(svptrue_b16(), pack2x2 + i + SVL_sx2);

//         vec1 = svdiv_f16_z(svptrue_b16(), vec1, sv_scale);
//         vec2 = svdiv_f16_z(svptrue_b16(), vec2, sv_scale);

//         /* optional round */
//         svint16_t int_vec1 = svcvt_s16_f16_z(svptrue_b16(), vec1);
//         svint16_t int_vec2 = svcvt_s16_f16_z(svptrue_b16(), vec2);

//         svint8_t res = cvti16toi8_packed(int_vec1, int_vec2);
//         svst1_s8(svptrue_b8(), C + i, res);
//     }

//     delete[] pack2x2;

//     return scale;
// }

__arm_new("za") void cal_C_wrapper(const int8_t *tileA, const int8_t *tileB, int64_t calK, __fp16 *tileC, int ldc, int64_t cur_m, int64_t cur_n,
                                   int64_t N, float32_t deq_scale) __arm_streaming {
    // void cal_C_wrapper(const int8_t *tileA, const int8_t *tileB, int64_t calK, __fp16 *tileC, int ldc, int64_t cur_m, int64_t cur_n, int64_t N,
    //    float32_t deq_scale) SME_STATE {
    asm volatile("smstart");
    svzero_za();
    gemm_kernel_fp32_2x2<int8_t>(tileA, tileB, calK);
    store_pack_normal_dequan(tileC,
                             ldc,   // ld
                             cur_m, // 行数
                             cur_n, // 列起点
                             N,     // N stride
                             deq_scale);
}