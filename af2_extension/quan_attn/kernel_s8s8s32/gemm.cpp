#include "gemm.h"
#include "const.h"
#include "quan_kernel.h"
#include "utils.h"
#include <arm_sve.h>
#include <cstdint>
#include <cstring>
#include <iostream>

#ifdef ENABLE_TIMER
#    include <chrono>
#    include <cstdio>
#    define TIMER_SETUP()                                                                                                                            \
        auto start = std::chrono::high_resolution_clock::now();                                                                                      \
        auto end = std::chrono::high_resolution_clock::now();                                                                                        \
        std::chrono::duration<double, std::milli> elapsed = end - start;

#    define TIMER_ST() start = std::chrono::high_resolution_clock::now();
#    define TIMER_ED()                                                                                                                               \
        end = std::chrono::high_resolution_clock::now();                                                                                             \
        elapsed = end - start;

#    define TIMER_LOG(fmt) std::fprintf(stderr, "[INFO] " fmt ": %8.3f ms\n", elapsed.count());
#else
#    define TIMER_SETUP()
#    define TIMER_ST()
#    define TIMER_ED()
#    define TIMER_LOG(fmt)
#endif

void af2_gemm_s8s8s32_alpha(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, float *C_int32, const float *alpha) {
    float sp[32 * 16];
    save2sp(sp);

    constexpr int64_t SVL_s = 16;

    int64_t padding_M = GET_PADDINGED(M, SVL_s); // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, 4 * SVL_s);
    int64_t padding_K = GET_PADDINGED(K, 4);

    // assert(padding_K == K);

    int64_t lda = K, ldb = N, ldc = N;

    int8_t *buffer_B = new int8_t[padding_N * K]; // init to zero for padding
    int32_t *A_int32 = reinterpret_cast<int32_t *>(A);

    int8_t *buffer_A_16x4 = new int8_t[64]();
    int32_t *buffer_A_16x4_i32 = reinterpret_cast<int32_t *>(buffer_A_16x4);
    // cal C[0:L2_M_TILE, :]
    // asm volatile ("smstart");
    for (int64_t j = 0; j < N; j += 4 * SVL_s) {
        // reset_za_tiles();
        asm volatile("smstart");
        for (int64_t k = 0; k < K; k += 4) {
            // pack A for 1 ZA Tile to tmp_buffer

            // int8_t* buffer_A_16x4 = new int8_t[64]();
            // int32_t* buffer_A_16x4_i32 =
            // reinterpret_cast<int32_t*>(buffer_A_16x4);
            memset(buffer_A_16x4, 0, 64 * sizeof(int8_t));
            for (int64_t i = 0; i < SVL_s; i += SVL_s) { // only once
                for (int64_t ii = 0; ii < SVL_s && i + ii < M; ++ii) {
                    // int64_t buffer_offset = ROW_ORDERED_INDEX(i+ii, k, SVL_s, K);
                    // buffer_A_int32[buffer_offset / 4] = A_int32[((i + ii) *
                    // lda + k) / 4];
                    int64_t buffer_offset = ii;
                    buffer_A_16x4_i32[buffer_offset] = A_int32[((i + ii) * lda + k) / 4];
                }
            }
            // pack B for 4 ZA Tile to buffer
            for (int64_t jj = 0; jj < 4 * SVL_s; jj += SVL_s) {
                for (int64_t jjj = 0; jjj < SVL_s; ++jjj) {
                    if (jj + jjj < N && jj + jjj < padding_N) {
                        for (int64_t kk = 0; kk < 4; ++kk) {
                            int64_t buffer_offset = COL_ORDERED_INDEX(k, j, K, 4 * SVL_s) + ROW_ORDERED_INDEX(0, jj, 4, SVL_s) +
                                                    COL_ORDERED_INDEX(kk, jjj, 4,
                                                                      1); // k * 4 * SVL_s + j * K + jj * 4
                            buffer_B[buffer_offset] = B[(k + kk) * ldb + j + jj + jjj];
                        }
                    } else {
                        for (int64_t kk = 0; kk < 4; ++kk) {
                            int64_t buffer_offset = COL_ORDERED_INDEX(k, j, K, 4 * SVL_s) + ROW_ORDERED_INDEX(0, jj, 4, SVL_s) +
                                                    COL_ORDERED_INDEX(kk, jjj, 4,
                                                                      1); // k * 4 * SVL_s + j * K + jj * 4
                            buffer_B[buffer_offset] = 0;
                        }
                    }
                }
            }
            smopa_16x64(buffer_A_16x4, buffer_B + COL_ORDERED_INDEX(k, j, K, 4 * SVL_s));
        }
        svbool_t pg1 = svwhilelt_b32(j, j + SVL_s);
        svbool_t pg2 = svwhilelt_b32(j + SVL_s, j + 2 * SVL_s);
        svbool_t pg3 = svwhilelt_b32(j + 2 * SVL_s, j + 3 * SVL_s);
        svbool_t pg4 = svwhilelt_b32(j + 3 * SVL_s, j + 4 * SVL_s);
        int64_t loop_max_idx = (SVL_s < M) ? SVL_s : M;
        store_i32_16x64_padding(C_int32 + j, ldc, SVL_s, *alpha, pg1, pg2, pg3,
                                pg4); // we didn't mind padding_M, just let it go, but alloc a
                                      // bigger padddinged buffer of res_C
        asm volatile("smstop");
    }
    // asm volatile ("smstop");
    delete[] buffer_A_16x4;

    // cal C[L2_M_TILE:, :]
    int8_t *buffer_A_16x4_row = new int8_t[SVL_s * K]();
    int32_t *buffer_A_16x4_i32_row = reinterpret_cast<int32_t *>(buffer_A_16x4_row);
    // asm volatile ("smstart");
    for (int64_t i = SVL_s; i < M; i += SVL_s) {
        for (int64_t j = 0; j < N; j += 4 * SVL_s) {
            // reset_za_tiles();
            asm volatile("smstart");
            for (int64_t k = 0; k < K; k += 4) {

                if (j == 0) {
                    for (int64_t ii = 0; ii < SVL_s && i + ii < M; ++ii) {
                        int64_t buffer_offset = k / 4 * SVL_s + ii; // ROW_ORDERED_INDEX(0, k, SVL_s / 4, K) + ii;
                        buffer_A_16x4_i32_row[buffer_offset] = A_int32[((i + ii) * lda + k) / 4];
                    }
                }

                smopa_16x64(buffer_A_16x4_row + k * SVL_s, buffer_B + COL_ORDERED_INDEX(k, j, K, 4 * SVL_s));
            }
            svbool_t pg1 = svwhilelt_b32(j, j + SVL_s);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, j + 2 * SVL_s);
            svbool_t pg3 = svwhilelt_b32(j + 2 * SVL_s, j + 3 * SVL_s);
            svbool_t pg4 = svwhilelt_b32(j + 3 * SVL_s, j + 4 * SVL_s);
            int64_t loop_max_idx = i + SVL_s <= M ? SVL_s : M % SVL_s;
            store_i32_16x64_padding(C_int32 + i * ldc + j, ldc, loop_max_idx, *alpha, pg1, pg2, pg3, pg4);
            asm volatile("smstop");
        }
    }
    // asm volatile ("smstop");
    delete_arrays(buffer_A_16x4_row, buffer_B);
    restoresp(sp);

    return;
}

// need debug
void af2_gemm_s8s8s32_transB(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32) {
    float sp[32 * 16];
    save2sp(sp);

    constexpr int64_t SVL_s = 16;

    int64_t padding_M = GET_PADDINGED(M, SVL_s); // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, 4 * SVL_s);
    int64_t padding_K = GET_PADDINGED(K, 4);

    // assert(padding_K == K);

    int64_t lda = K, ldb = K, ldc = N;

    int8_t *buffer_B = new int8_t[padding_N * K]; // init to zero for padding
    int32_t *A_int32 = reinterpret_cast<int32_t *>(A);

    int8_t *buffer_A = new int8_t[2 * SVL_s * K]();
    int32_t *buffer_A_i32 = reinterpret_cast<int32_t *>(buffer_A);
    // cal C[0:L2_M_TILE, :]
    // asm volatile ("smstart");
    for (int64_t j = 0; j < N; j += 2 * SVL_s) {
        // reset_za_tiles();
        asm volatile("smstart");
        for (int64_t k = 0; k < K; k += 4) {
            // pack A for 2 ZA Tile to tmp_buffer
            if (j == 0) {
                for (int64_t i = 0; i < 2 * SVL_s; i += 2 * SVL_s) { // only once
                    for (int64_t ii = 0; ii < 2 * SVL_s; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, 2 * SVL_s, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
            }

            // pack B for 2 ZA Tile to buffer
            for (int64_t jj = 0; jj < 2 * SVL_s; jj += SVL_s) {
                for (int64_t jjj = 0; jjj < SVL_s; ++jjj) {
                    if (jj + jjj < N && jj + jjj < padding_N) {
                        for (int64_t kk = 0; kk < 4; ++kk) {
                            int64_t buffer_offset =
                                COL_ORDERED_INDEX(j, 0, N, K) + COL_ORDERED_INDEX(jj, k, 2 * SVL_s, 4) + ROW_ORDERED_INDEX(jjj, kk, 1, 4);
                            buffer_B[buffer_offset] = B[(j + jj + jjj) * ldb + k + kk];
                        }
                    } else {
                        for (int64_t kk = 0; kk < 4; ++kk) {
                            int64_t buffer_offset = COL_ORDERED_INDEX(j, 0, N, K) + COL_ORDERED_INDEX(jj, k, 2 * SVL_s, 4) +
                                                    ROW_ORDERED_INDEX(jjj, kk, 1, 4); // j * K + jj * 4 +
                                                                                      // 2*SVL_s*k + jjj * 4 + kk
                            buffer_B[buffer_offset] = 0;
                        }
                    }
                }
            }
            int64_t buffer_A_offset = k * 2 * SVL_s, buffer_B_offset = COL_ORDERED_INDEX(j, 0, N, K) + k * 2 * SVL_s;
            smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
        }
        svbool_t pg1 = svwhilelt_b32(j, j + SVL_s);
        svbool_t pg2 = svwhilelt_b32(j + SVL_s, j + 2 * SVL_s);

        int64_t loop_max_idx1 = SVL_s <= M ? SVL_s : M % SVL_s;
        int64_t loop_max_idx2 = 2 * SVL_s <= M ? SVL_s : M % SVL_s;
        store_i32_32x32_padding(C_int32 + j, ldc, loop_max_idx1, loop_max_idx2, pg1,
                                pg2); // we didn't mind padding_M, just let it go, but alloc a
                                      // bigger padddinged buffer of res_C
        asm volatile("smstop");
    }
    // asm volatile ("smstop");

    // cal C[L2_M_TILE:, :]
    // asm volatile ("smstart");
    for (int64_t i = 2 * SVL_s; i < M; i += 2 * SVL_s) {
        for (int64_t j = 0; j < N; j += 2 * SVL_s) {
            // reset_za_tiles();
            asm volatile("smstart");
            for (int64_t k = 0; k < K; k += 4) {
                // pack A for a [SVL*s * 2, :]
                if (j == 0) {
                    for (int64_t ii = 0; ii < 2 * SVL_s; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, 2 * SVL_s, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
                int64_t buffer_A_offset = k * 2 * SVL_s, buffer_B_offset = COL_ORDERED_INDEX(j, 0, N, K) + k * 2 * SVL_s;
                smopa_16x64(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
            }
            svbool_t pg1 = svwhilelt_b32(j, j + SVL_s);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, j + 2 * SVL_s);

            int64_t loop_max_idx1 = i + SVL_s <= M ? SVL_s : M % SVL_s;
            int64_t loop_max_idx2 = i + 2 * SVL_s <= M ? SVL_s : M % SVL_s;
            store_i32_32x32_padding(C_int32 + i * ldc + j, ldc, loop_max_idx1, loop_max_idx2, pg1, pg2);
            asm volatile("smstop");
        }
    }
    // asm volatile ("smstop");
    delete_arrays(buffer_A, buffer_B);
    restoresp(sp);

    return;
}

void af2_gemm_s8s8s32_2x2_pack(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32, const float *alpha) {
    float sp[32 * 16];
    save2sp(sp);

    constexpr int64_t SVL_s = 16;

    int64_t padding_M = GET_PADDINGED(M, 2 * SVL_s); // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, 2 * SVL_s);
    int64_t padding_K = GET_PADDINGED(K, 4);

    // assert(padding_K == K);

    int64_t lda = K, ldb = K, ldc = N;

    int8_t *buffer_A = new int8_t[2 * SVL_s * K]();
    int8_t *buffer_B = new int8_t[padding_N * K]();

    int32_t *A_int32 = reinterpret_cast<int32_t *>(A);
    int32_t *B_int32 = reinterpret_cast<int32_t *>(B);
    int32_t *buffer_A_i32 = reinterpret_cast<int32_t *>(buffer_A);
    int32_t *buffer_B_i32 = reinterpret_cast<int32_t *>(buffer_B);

    // cal C[0:L2_M_TILE, :]
    // asm volatile ("smstart");
    for (int64_t j = 0; j < N; j += 2 * SVL_s) {
        // reset_za_tiles();
        asm volatile("smstart");
        for (int64_t k = 0; k < K; k += 4) {
            // pack A for 2 ZA Tile to tmp_buffer
            if (j == 0) {
                for (int64_t i = 0; i < 2 * SVL_s; i += 2 * SVL_s) { // only once
                    for (int64_t ii = 0; ii < 2 * SVL_s; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, 2 * SVL_s, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
            }

            // pack B for 2 ZA Tile to buffer
            for (int64_t jj = 0; jj < 2 * SVL_s; jj += SVL_s) {
                for (int64_t jjj = 0; jjj < SVL_s && j + jj + jjj < N; ++jjj) {
                    int64_t buffer_offset = (ROW_ORDERED_INDEX(j, 0, 2 * SVL_s, K) + COL_ORDERED_INDEX(jj, k, 2 * SVL_s, 4) + jjj * 4) / 4;
                    buffer_B_i32[buffer_offset] = B_int32[((j + jj + jjj) * ldb + k) / 4];
                }
            }
            int64_t buffer_A_offset = k * 2 * SVL_s, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, 2 * SVL_s, K) + k * 2 * SVL_s;
            smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
        }
        // padding N
        // svbool_t pg1 = svwhilelt_b32(j, N);
        // svbool_t pg2 = svwhilelt_b32(j + SVL_s, N);
        // // padding M
        // int64_t loop_max_idx1 = SVL_s <= M ? SVL_s : M % SVL_s;
        // int64_t loop_max_idx2 = 2 * SVL_s <= M ? SVL_s : M % SVL_s;
        // store_i32_32x32_padding(C_int32 + j, ldc, loop_max_idx1,
        // loop_max_idx2, pg1, pg2);      // we didn't mind padding_M, just let
        // it go, but alloc a bigger padddinged buffer of res_C
        store_i32_32x32_padding_pack_i32(C_int32 + j * 2 * SVL_s); // we didn't mind padding_M, just let it go, but
                                                                   // alloc a bigger padddinged buffer of res_C
        asm volatile("smstop");
    }
    // asm volatile ("smstop");

    // cal C[L2_M_TILE:, :]
    // asm volatile ("smstart");
    for (int64_t i = 2 * SVL_s; i < M; i += 2 * SVL_s) {
        memset(buffer_A, 0, 2 * SVL_s * K * sizeof(int8_t));
        for (int64_t j = 0; j < N; j += 2 * SVL_s) {
            // reset_za_tiles();
            asm volatile("smstart");
            for (int64_t k = 0; k < K; k += 4) {
                // pack A for a [SVL*s * 2, :]
                if (j == 0) {
                    for (int64_t ii = 0; ii < 2 * SVL_s; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, 2 * SVL_s, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
                int64_t buffer_A_offset = k * 2 * SVL_s, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, 2 * SVL_s, K) + k * 2 * SVL_s;
                smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
            }
            // svbool_t pg1 = svwhilelt_b32(j, N);
            // svbool_t pg2 = svwhilelt_b32(j + SVL_s, N);

            // int64_t loop_max_idx1 = i + SVL_s <= M ? SVL_s : M % SVL_s;
            // int64_t loop_max_idx2 = i + 2 * SVL_s <= M ? SVL_s : M % SVL_s;
            store_i32_32x32_padding_pack_i32(C_int32 + i * padding_N + j * 2 * SVL_s);
            asm volatile("smstop");
        }
    }
    // asm volatile ("smstop");
    delete_arrays(buffer_A, buffer_B);

    restoresp(sp);
    return;
}

/*
    we pass ori M,K,N to func, but get a Paddinged res of (padding M, padding N)
    s8s8s32 + s32->i8(per_tensor)
*/
void af2_gemm_s8s8s8(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int8_t *q_data_ptr, const float *alpha, float &scale) {
    float sp[32 * 16];
    save2sp(sp);

    TIMER_SETUP()
    // TIMER_ST()
    int64_t padding_M = GET_PADDINGED(M, SVL_sx2); // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, SVL_sx2);
    int64_t padding_K = GET_PADDINGED(K, 4);

    // assert(padding_K == K);

    int64_t lda = K, ldb = K;

    int8_t buffer_A[GET_PADDINGED(SVL_sx2 * K, 4)] = {};
    int8_t buffer_B[padding_N * K] = {};

    int32_t *A_int32 = reinterpret_cast<int32_t *>(A);
    int32_t *B_int32 = reinterpret_cast<int32_t *>(B);
    int32_t *buffer_A_i32 = reinterpret_cast<int32_t *>(buffer_A);
    int32_t *buffer_B_i32 = reinterpret_cast<int32_t *>(buffer_B);

    float C_int32[padding_M * padding_N] = {};
    // TIMER_ED()
    // TIMER_LOG("af2_gemm_s8s8s8::before cal mem alloc")

    svfloat32_t res_max_vec = svdup_f32(0.0f);
    // cal C[0:L2_M_TILE, :]
    asm volatile("smstart");
    // TIMER_ST()
    for (int64_t j = 0; j < N; j += 2 * SVL_s) {
        reset_za_tiles();
        // asm volatile ("smstart");
        for (int64_t k = 0; k < K; k += 4) {
            // pack A for 2 ZA Tile to tmp_buffer
            if (j == 0) {
                for (int64_t i = 0; i < SVL_sx2; i += SVL_sx2) { // only once
                    for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, SVL_sx2, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
            }

            // pack B for 2 ZA Tile to buffer
            for (int64_t jj = 0; jj < SVL_sx2; jj += SVL_s) {
                for (int64_t jjj = 0; jjj < SVL_s && j + jj + jjj < N; ++jjj) {
                    int64_t buffer_offset = (ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + COL_ORDERED_INDEX(jj, k, SVL_sx2, 4) + jjj * 4) / 4;
                    buffer_B_i32[buffer_offset] = B_int32[((j + jj + jjj) * ldb + k) / 4];
                }
            }
            asm volatile("smstart");
            int64_t buffer_A_offset = k * SVL_sx2, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + k * SVL_sx2;
            smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
        }
        // we didn't mind padding_M, just let it go, but alloc a
        // bigger padddinged buffer of res_C
        // store_i32_32x32_padding_pack_fp32(C_int32 + j * SVL_sx2, alpha);
        // store_i32_32x32_padding_pack_fp32_getmax(C_int32 + j * SVL_sx2, alpha, res_max);
        svfloat32_t tmp_max_vec = store_i32_32x32_padding_pack_fp32_getmax(C_int32 + j * SVL_sx2, alpha);
        res_max_vec = svmax_f32_m(svptrue_b32(), res_max_vec, tmp_max_vec);
        // asm volatile ("smstop");
    }
    // TIMER_ED()
    // TIMER_LOG("af2_gemm_s8s8s8::first row cal")
    asm volatile("smstop");

    // cal C[L2_M_TILE:, :]
    asm volatile("smstart");
    // TIMER_ST()
    for (int64_t i = SVL_sx2; i < M; i += SVL_sx2) {
        // memset(buffer_A, 0, SVL_sx2 * K * sizeof(int8_t));
        memset(buffer_A, 0, GET_PADDINGED(SVL_sx2 * K, 4));
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            reset_za_tiles();
            // asm volatile ("smstart");
            for (int64_t k = 0; k < K; k += 4) {
                // pack A for a [SVL*s * 2, :]
                if (j == 0) {
                    for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, SVL_sx2, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
                int64_t buffer_A_offset = k * SVL_sx2, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + k * SVL_sx2;
                smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
            }
            // store_i32_32x32_padding_pack_fp32(C_int32 + i * padding_N + j * SVL_sx2, alpha);
            // store_i32_32x32_padding_pack_fp32_getmax(C_int32 + i * padding_N + j * SVL_sx2, alpha, res_max);
            svfloat32_t tmp_max_vec = store_i32_32x32_padding_pack_fp32_getmax(C_int32 + i * padding_N + j * SVL_sx2, alpha);
            res_max_vec = svmax_f32_m(svptrue_b32(), res_max_vec, tmp_max_vec);
            // asm volatile ("smstop");
        }
    }
    // TIMER_ED()
    // TIMER_LOG("af2_gemm_s8s8s8::remaining row cal")
    asm volatile("smstop");

    /* ========================== fp32 -> i8 ============================ */
    // std::cout << " ============= C_fp32 ===============" << std::endl;
    // print_matrix_2d<float, float>(C_int32, padding_M, padding_N, padding_N);
    // TIMER_ST()
    // svfloat32_t max_vec = svdup_f32(0.0f);
    // for (int64_t i = 0; i < padding_M * padding_N; i += SVL_s) {
    //     svbool_t pg1 = svwhilelt_b32(i, padding_M * padding_N);
    //     svfloat32_t vec = svld1(pg1, C_int32 + i);
    //     vec = svabs_f32_z(pg1, vec);
    //     // Take the inactive elements of the result from the corresponding elements of op1.
    //     max_vec = svmax_f32_m(pg1, max_vec, vec);
    // }
    // float max_val = svmaxv(svptrue_b32(), max_vec);
    // TIMER_ED()
    // TIMER_LOG("af2_gemm_s8s8s8::find max")

    // TIMER_ST()
    float max_val = svmaxv_f32(svptrue_b32(), res_max_vec);
    scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
    svfloat32_t sv_scale = svdup_n_f32(scale);
    for (int64_t i = 0; i < padding_M * padding_N; i += SVL_sx4) {
        auto C_fp32_base = C_int32 + i;
        svbool_t pg1 = svwhilelt_b32(i, padding_M * padding_N);
        svbool_t pg2 = svwhilelt_b32(i + SVL_s, padding_M * padding_N);
        svbool_t pg3 = svwhilelt_b32(i + SVL_sx2, padding_M * padding_N);
        svbool_t pg4 = svwhilelt_b32(i + SVL_sx3, padding_M * padding_N);

        svfloat32_t vec1 = svld1(pg1, C_fp32_base);
        svfloat32_t vec2 = svld1(pg2, C_fp32_base + SVL_s);
        svfloat32_t vec3 = svld1(pg3, C_fp32_base + SVL_sx2);
        svfloat32_t vec4 = svld1(pg4, C_fp32_base + SVL_sx3);

        vec1 = svdiv_f32_z(pg1, vec1, sv_scale);
        vec2 = svdiv_f32_z(pg2, vec2, sv_scale);
        vec3 = svdiv_f32_z(pg3, vec3, sv_scale);
        vec4 = svdiv_f32_z(pg4, vec4, sv_scale);
        // optional round
        // vec1 = svrinta_f32_z(ptrue_b32, vec1);
        // vec2 = svrinta_f32_z(ptrue_b32, vec2);
        // vec3 = svrinta_f32_z(ptrue_b32, vec3);
        // vec4 = svrinta_f32_z(ptrue_b32, vec4);

        svint32_t int_vec1 = svcvt_s32_f32_z(pg1, vec1);
        svint32_t int_vec2 = svcvt_s32_f32_z(pg2, vec2);
        svint32_t int_vec3 = svcvt_s32_f32_z(pg3, vec3);
        svint32_t int_vec4 = svcvt_s32_f32_z(pg4, vec4);

        svint8_t res = cvti32toi8_packed(int_vec1, int_vec2, int_vec3, int_vec4);
        svbool_t pg_b = svwhilelt_b8(i, padding_M * padding_N);
        svst1_s8(pg_b, q_data_ptr + i, res);
    }
    // TIMER_ED()
    // TIMER_LOG("af2_gemm_s8s8s8::quantize2i8")
    // std::cout << " ============= C_fp32 ===============" << std::endl;
    // float* tmp_print = new float[padding_M * padding_N];
    // for(int64_t i = 0; i < padding_M; ++i){
    //     for(int64_t j = 0; j < padding_N; ++j){
    //         std::cout << static_cast<float>(q_data_ptr[i * padding_N + j]) *
    //         scale << " ";
    //     }
    //     std::cout << std::endl;
    // }
    // delete_arrays(tmp_print);

    restoresp(sp);
    return;
}

void af2_s8s8s32_packed_qk(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, float *C_int32, const float *alpha) {
    float sp[32 * 16];
    save2sp(sp);

    int64_t padding_M = GET_PADDINGED(M, SVL_sx2), padding_N = GET_PADDINGED(N, SVL_sx2);
    asm volatile("smstart");
    for (int64_t i = 0; i < M; i += SVL_sx2) {
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            // asm volatile ("smstart");
            reset_za_tiles();

            int64_t max_idx1, max_idx2;
            if (i + SVL_s > M) {
                max_idx1 = M % SVL_s;
                max_idx2 = 0;
            } else if (i + SVL_s <= M && i + SVL_sx2 > M) {
                max_idx1 = SVL_s;
                max_idx2 = M % SVL_s;
            } else if (i + SVL_sx2 <= M) {
                max_idx1 = SVL_s;
                max_idx2 = SVL_s;
            }
            svbool_t pg1 = svwhilelt_b32(j, N);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, N);

            smopa_32x32_packed_store(A + i * K, B + j * K, C_int32 + i * N + j, K, N, alpha, max_idx1, max_idx2, pg1, pg2);
            // asm volatile ("smstop");
        }
    }
    asm volatile("smstop");

    restoresp(sp);
    return;
}

void af2_s8s8s32_packed_qk(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, __fp16 *C_int32, const float *alpha) {
    float sp[32 * 16];
    save2sp(sp);

    int64_t padding_M = GET_PADDINGED(M, SVL_sx2), padding_N = GET_PADDINGED(N, SVL_sx2);
    asm volatile("smstart");
    for (int64_t i = 0; i < M; i += SVL_sx2) {
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            reset_za_tiles();

            int64_t max_idx1, max_idx2;
            if (i + SVL_s > M) {
                max_idx1 = M % SVL_s;
                max_idx2 = 0;
            } else if (i + SVL_s <= M && i + SVL_sx2 > M) {
                max_idx1 = SVL_s;
                max_idx2 = M % SVL_s;
            } else if (i + SVL_sx2 <= M) {
                max_idx1 = SVL_s;
                max_idx2 = SVL_s;
            }
            svbool_t pg0 = svwhilelt_b16(j, N);
            smopa_32x32_packed_store_fp16(A + i * K, B + j * K, C_int32 + i * N + j, K, N, alpha, max_idx1, max_idx2, pg0);
        }
    }
    asm volatile("smstop");

    restoresp(sp);
    return;
}

void af2_s8s8s32_packed_qk_bias(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, __fp16 *C_int32, const float *alpha,
                                float *bias) {
    float sp[32 * 16];
    save2sp(sp);

    int64_t padding_M = GET_PADDINGED(M, SVL_sx2), padding_N = GET_PADDINGED(N, SVL_sx2);
    STACK_HEAP_ALLOC(tmp_C, float, SVL_sx2 *SVL_sx2);
    svfloat32_t alpha_data = svdup_n_f32(*alpha);
    svfloat16_t fp16_max_vec = svdup_f16(static_cast<__fp16>(fp16_max)), fp16_min_vec = svdup_f16(static_cast<__fp16>(fp16_min));
    asm volatile("smstart");
    for (int64_t i = 0; i < M; i += SVL_sx2) {
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            // asm volatile ("smstart");
            reset_za_tiles();

            int64_t max_idx1, max_idx2;
            if (i + SVL_s > M) {
                max_idx1 = M % SVL_s;
                max_idx2 = 0;
            } else if (i + SVL_s <= M && i + SVL_sx2 > M) {
                max_idx1 = SVL_s;
                max_idx2 = M % SVL_s;
            } else if (i + SVL_sx2 <= M) {
                max_idx1 = SVL_s;
                max_idx2 = SVL_s;
            }
            svbool_t pg1 = svwhilelt_b32(j, N);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, N);
            svbool_t pg3 = svwhilelt_b16(j, N);
            smopa_32x32_packed_store(A + i * K, B + j * K, tmp_C, K, SVL_sx2, alpha, max_idx1, max_idx2, pg1, pg2);

            for (int64_t ii = 0; ii < SVL_sx2 && i + ii < M; ++ii) {
                svfloat32_t bias1 = svld1(pg1, bias + (i + ii) * N + j);
                svfloat32_t bias2 = svld1(pg2, bias + (i + ii) * N + j + SVL_s);
                svfloat32_t C_tmp1 = svld1(pg1, tmp_C + ii * SVL_sx2);
                svfloat32_t C_tmp2 = svld1(pg2, tmp_C + ii * SVL_sx2 + SVL_s);
                C_tmp1 = svadd_z(pg1, C_tmp1, bias1);
                C_tmp2 = svadd_z(pg2, C_tmp2, bias2);
                svfloat32_t C1_weave = svuzp1(C_tmp1, C_tmp2);
                svfloat32_t C2_weave = svuzp2(C_tmp1, C_tmp2);
                svfloat16_t C_fp16 = svcvt_f16_z(svptrue_b16(), C1_weave);
                C_fp16 = svcvtnt_f16_m(C_fp16, svptrue_b16(), C2_weave);
                C_fp16 = svmin_f16_z(pg3, fp16_max_vec, C_fp16);
                C_fp16 = svmax_f16_z(pg3, fp16_min_vec, C_fp16);
                svst1_f16(pg3, C_int32 + (i + ii) * N + j, C_fp16);
            }
        }
    }
    asm volatile("smstop");

    STACK_HEAP_FREE(tmp_C);
    restoresp(sp);
    return;
}

void af2_s8s8s32_packed_qk_bias_fp32(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, float32_t *C_int32, const float *alpha,
                                     float *bias) {
    float sp[32 * 16];
    save2sp(sp);

    int64_t padding_M = GET_PADDINGED(M, SVL_sx2), padding_N = GET_PADDINGED(N, SVL_sx2);
    STACK_HEAP_ALLOC(tmp_C, float, SVL_sx2 *SVL_sx2);
    svfloat32_t alpha_data = svdup_n_f32(*alpha);
    svfloat16_t fp16_max_vec = svdup_f16(static_cast<__fp16>(fp16_max)), fp16_min_vec = svdup_f16(static_cast<__fp16>(fp16_min));
    asm volatile("smstart");
    for (int64_t i = 0; i < M; i += SVL_sx2) {
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            // asm volatile ("smstart");
            reset_za_tiles();

            int64_t max_idx1, max_idx2;
            if (i + SVL_s > M) {
                max_idx1 = M % SVL_s;
                max_idx2 = 0;
            } else if (i + SVL_s <= M && i + SVL_sx2 > M) {
                max_idx1 = SVL_s;
                max_idx2 = M % SVL_s;
            } else if (i + SVL_sx2 <= M) {
                max_idx1 = SVL_s;
                max_idx2 = SVL_s;
            }
            svbool_t pg1 = svwhilelt_b32(j, N);
            svbool_t pg2 = svwhilelt_b32(j + SVL_s, N);
            svbool_t pg3 = svwhilelt_b16(j, N);
            smopa_32x32_packed_store(A + i * K, B + j * K, tmp_C, K, SVL_sx2, alpha, max_idx1, max_idx2, pg1, pg2);

            for (int64_t ii = 0; ii < SVL_sx2 && i + ii < M; ++ii) {
                svfloat32_t bias1 = svld1(pg1, bias + (i + ii) * N + j);
                svfloat32_t bias2 = svld1(pg2, bias + (i + ii) * N + j + SVL_s);
                svfloat32_t C_tmp1 = svld1(pg1, tmp_C + ii * SVL_sx2);
                svfloat32_t C_tmp2 = svld1(pg2, tmp_C + ii * SVL_sx2 + SVL_s);
                C_tmp1 = svadd_z(pg1, C_tmp1, bias1);
                C_tmp2 = svadd_z(pg2, C_tmp2, bias2);
                svst1(pg1, C_int32 + (i + ii) * N + j, C_tmp1);
                svst1(pg2, C_int32 + (i + ii) * N + j + SVL_s, C_tmp2);
            }
        }
    }
    asm volatile("smstop");

    STACK_HEAP_FREE(tmp_C);
    restoresp(sp);
    return;
}

void af2_gemm_s8s8s8_fp16(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int8_t *q_data_ptr, const float *alpha,
                          float &scale) {
    float sp[32 * 16];
    save2sp(sp);

    TIMER_SETUP()
    TIMER_ST()
    int64_t padding_M = GET_PADDINGED(M, SVL_sx2); // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, SVL_sx2);
    int64_t padding_K = GET_PADDINGED(K, 4);

    // assert(padding_K == K);

    int64_t lda = K, ldb = K;

    int8_t buffer_A[GET_PADDINGED(SVL_sx2 * K, 4)] = {};
    int8_t buffer_B[padding_N * K] = {};

    int32_t *A_int32 = reinterpret_cast<int32_t *>(A);
    int32_t *B_int32 = reinterpret_cast<int32_t *>(B);
    int32_t *buffer_A_i32 = reinterpret_cast<int32_t *>(buffer_A);
    int32_t *buffer_B_i32 = reinterpret_cast<int32_t *>(buffer_B);

    __fp16 C_fp16[padding_M * padding_N] = {};
    TIMER_ED()
    TIMER_LOG("af2_gemm_s8s8s8::before cal mem alloc")

    svfloat32_t res_max_vec = svdup_f32(0.0f);
    asm volatile("smstart");
    TIMER_ST()
    for (int64_t j = 0; j < N; j += 2 * SVL_s) {
        reset_za_tiles();
        for (int64_t k = 0; k < K; k += 4) {
            // pack A for 2 ZA Tile to tmp_buffer
            if (j == 0) {
                for (int64_t i = 0; i < SVL_sx2; i += SVL_sx2) { // only once
                    for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, SVL_sx2, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
            }
            for (int64_t jj = 0; jj < SVL_sx2; jj += SVL_s) {
                for (int64_t jjj = 0; jjj < SVL_s && j + jj + jjj < N; ++jjj) {
                    int64_t buffer_offset = (ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + COL_ORDERED_INDEX(jj, k, SVL_sx2, 4) + jjj * 4) / 4;
                    // std::cout << "j,jj,jjj=" << j << ", " << jj << ", " << jjj << ", " << (j + jj + jjj) * ldb + k << std::endl;
                    // std::cout << B_int32[((j + jj + jjj) * ldb + k) / 4] << std::endl;
                    // std::cout << buffer_B_i32[buffer_offset] << std::endl;
                    buffer_B_i32[buffer_offset] = B_int32[((j + jj + jjj) * ldb + k) / 4];
                }
            }
            asm volatile("smstart");
            int64_t buffer_A_offset = k * SVL_sx2, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + k * SVL_sx2;
            smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
        }
        svfloat32_t tmp_max_vec = store_i32_32x32_padding_pack_fp16_getmax(C_fp16 + j * SVL_sx2, alpha);
        res_max_vec = svmax_f32_m(svptrue_b32(), res_max_vec, tmp_max_vec);
    }
    TIMER_ED()
    TIMER_LOG("af2_gemm_s8s8s8::first row cal")
    asm volatile("smstop");

    // cal C[L2_M_TILE:, :]
    asm volatile("smstart");
    TIMER_ST()
    for (int64_t i = SVL_sx2; i < M; i += SVL_sx2) {
        memset(buffer_A, 0, GET_PADDINGED(SVL_sx2 * K, 4));
        for (int64_t j = 0; j < N; j += SVL_sx2) {
            reset_za_tiles();
            for (int64_t k = 0; k < K; k += 4) {
                if (j == 0) {
                    for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
                        for (int64_t iii = 0; iii < SVL_s && i + ii + iii < M; ++iii) { // padding M here
                            int64_t buffer_offset = (COL_ORDERED_INDEX(ii, k, SVL_sx2, 4) + iii * 4) / 4;
                            buffer_A_i32[buffer_offset] = A_int32[((i + ii + iii) * lda + k) / 4];
                        }
                    }
                }
                int64_t buffer_A_offset = k * SVL_sx2, buffer_B_offset = ROW_ORDERED_INDEX(j, 0, SVL_sx2, K) + k * SVL_sx2;
                smopa_32x32(buffer_A + buffer_A_offset, buffer_B + buffer_B_offset);
            }
            svfloat32_t tmp_max_vec = store_i32_32x32_padding_pack_fp16_getmax(C_fp16 + i * padding_N + j * SVL_sx2, alpha);
            res_max_vec = svmax_f32_m(svptrue_b32(), res_max_vec, tmp_max_vec);
            // asm volatile ("smstop");
        }
    }
    TIMER_ED()
    TIMER_LOG("af2_gemm_s8s8s8::remaining row cal")
    asm volatile("smstop");

    TIMER_ST()
    float max_val = svmaxv_f32(svptrue_b32(), res_max_vec);
    scale = (1.0f * max_val / qmax) ? (1.0f * max_val / qmax) : 1.0f;
    svfloat16_t sv_scale = svdup_n_f16(static_cast<__fp16>(scale));
    sv_scale = svadd_z(svptrue_b16(), sv_scale, svdup_n_f16(fp16_eps));
    // svbool_t pg = svptrue_b16();
    // __fp16* tmp = new __fp16[padding_M * padding_N]();
    for (int64_t i = 0; i < padding_M * padding_N; i += SVL_sx4) {
        auto C_fp16_base = C_fp16 + i;
        svbool_t pg1 = svwhilelt_b16(i, padding_M * padding_N);
        svbool_t pg2 = svwhilelt_b16(i + SVL_sx2, padding_M * padding_N);

        svfloat16_t vec1 = svld1(pg1, C_fp16_base);
        svfloat16_t vec2 = svld1(pg2, C_fp16_base + SVL_sx2);

        // svfloat16_t vec11 = svzip1(vec1, vec2);
        // svfloat16_t vec22 = svzip2(vec1, vec2);
        // svst1(pg, tmp + i, vec11);
        // svst1(pg, tmp + i + SVL_sx2, vec22);
        vec1 = svdiv_f16_z(pg1, vec1, sv_scale);
        vec2 = svdiv_f16_z(pg2, vec2, sv_scale);

        /* optional round */
        svint16_t int_vec1 = svcvt_s16_f16_z(pg1, vec1);
        svint16_t int_vec2 = svcvt_s16_f16_z(pg2, vec2);

        svint8_t res = cvti16toi8_packed(int_vec1, int_vec2);
        svbool_t pg_b = svwhilelt_b8(i, padding_M * padding_N);
        svst1_s8(pg_b, q_data_ptr + i, res);
    }

    // delete_arrays(tmp);
    TIMER_ED()
    TIMER_LOG("af2_gemm_s8s8s8::quantize2i8")

    restoresp(sp);
    return;
}
