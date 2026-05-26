#ifndef __DGEMM_H__
#define __DGEMM_H__
#include <stdint.h>
#include <cstdint>
#include <cstdlib>
#include "utils.h"
#include <cstring>
#include <arm_sve.h>
#include <assert.h>
#include "const.h"


extern "C" {
    void load_c_i32_32x32(int32_t* C, int64_t ldc, int64_t SVL_s);

    void cal_s8s8s32_32x32(int8_t* A, int8_t* B, int64_t K, int64_t SVL_s);

    void store_i32_32x32(int32_t* C, int64_t ldc, int64_t SVL_s); 

    void save2sp(float* space);

    void restoresp(float* space);

    void pack_a_L2_kernel(int8_t* A_base, int8_t* buffer_base, int64_t lda, int64_t now_M, int64_t max_M);

    void load_c_i32_16x64(int32_t* C, int64_t ldc, int64_t SVL_s);

    void cal_s8s8s32_16x64(int8_t* A, int8_t* B, int64_t K, int64_t SVL_s);

    void store_i32_16x64(int32_t* C, int64_t ldc, int64_t SVL_s); 

    // void store_i32_16x64_padding(int32_t* C, int64_t ldc, int64_t loop_max_idx, svbool_t pg0, svbool_t pg1, svbool_t pg2, svbool_t pg3); 
    void store_i32_16x64_padding(float* C, int64_t ldc, int64_t loop_max_idx, float alpha, svbool_t pg0, svbool_t pg1, svbool_t pg2, svbool_t pg3); 

    void pack_cal_16x64(int8_t* A_base, int64_t lda, int8_t* B_base, int64_t ldb, int32_t* C, int64_t ldc, svbool_t pg_M, svbool_t pg_N);

    void pack_cal_16xkx64(int8_t* A_base, int8_t* B_base, int32_t* C, int64_t M, int64_t K, int64_t N, int8_t* buffer, svbool_t pg_M, svbool_t pg_N);

    void smopa_16x64(int8_t* A_base, int8_t* B_base);
    void smopa_32x32(int8_t* A_base, int8_t* B_base);

        // void test_passing_args(int64_t a, int64_t b, svbool_t p1, svbool_t p2);

    // svint8_t cvti32toi8(svint32_t a, svint32_t b, svint32_t c, svint32_t d);
    // svint8_t cvti16toi8(svint16_t a, svint16_t b);

    void reset_za_tiles();

    void store_i32_32x32_padding(int32_t* C, int64_t ldc, int64_t loop_max_idx1, int64_t loop_max_idx2, svbool_t pg0, svbool_t pg1);

    void store_i32_32x32_padding_pack_i32(int32_t* C);
    void store_i32_32x32_padding_pack_fp32(float* C, const float *alpha);
    svfloat32_t store_i32_32x32_padding_pack_fp32_getmax(float* C, const float *alpha);
    svfloat32_t store_i32_32x32_padding_pack_fp16_getmax(__fp16* C, const float *alpha);

    // void smopa_32x32_packed_store(int8_t* A_base, int8_t* B_base, float* C, int64_t K, int64_t ldc, const float *alpha);
    void smopa_32x32_packed_store(int8_t* A_base, int8_t* B_base, float* C, int64_t K, int64_t ldc, const float* alpha, int64_t max_idx1, int64_t max_idx2, svbool_t pg0, svbool_t pg1);
    void smopa_32x32_packed_store_fp16(int8_t* A_base, int8_t* B_base, __fp16* C, int64_t K, int64_t ldc, const float* alpha, int64_t max_idx1, int64_t max_idx2, svbool_t pg0);
    void smopa_32x32_packed_store_fp16_bias(int8_t* A_base, int8_t* B_base, __fp16* C, int64_t K, int64_t ldc, const float* alpha, int64_t max_idx1, int64_t max_idx2, float* bias, svbool_t pg0);
}

#define ROW_ORDERED_INDEX(idx_i, idx_j, M1, N) ((idx_i) * (N) + (idx_j) * (M1))
#define COL_ORDERED_INDEX(idx_i, idx_j, M, N1) ((idx_i) * (N1) + (idx_j) * (M))

#define GET_PADDINGED(m, BLOCK_SIZE) (((m) % (BLOCK_SIZE) == 0) ? (m) : ((((m) + (BLOCK_SIZE) - 1) / (BLOCK_SIZE)) * (BLOCK_SIZE)))

// template<int64_t KERNEL_M_TILE, int64_t KERNEL_K_TILE, int64_t KERNEL_ZA_M_TILE, int64_t KERNEL_ZA_K_TILE, int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L2_M_TILE, int64_t L2_K_TILE>
// void pack_a_L2(const int8_t* A, int8_t* buffer_A, int64_t lda, int64_t M, int64_t K, int64_t now_M, int64_t now_K){
//     for(int64_t i = 0; i < L2_M_TILE; i += L1_M_TILE){
//         for(int64_t j = 0; j < L2_K_TILE; j += L1_K_TILE){

//             for(int64_t ii = 0; ii < L1_M_TILE; ii += KERNEL_ZA_M_TILE){
//                 for(int64_t jj = 0; jj < L1_K_TILE; jj += KERNEL_ZA_K_TILE){

//                     for(int64_t iii = 0; iii < KERNEL_ZA_M_TILE; iii += KERNEL_M_TILE){
//                         for(int64_t jjj = 0; jjj < KERNEL_ZA_K_TILE; jjj += KERNEL_K_TILE){

//                             for(int64_t iiii=0; iiii < KERNEL_M_TILE; ++iiii){
//                                 for(int64_t jjjj=0; jjjj < KERNEL_K_TILE; ++jjjj){
                                
//                                     int64_t buffer_offset = i * L2_K_TILE + j * L1_M_TILE + ii * L1_K_TILE + jj * KERNEL_ZA_M_TILE + iii * KERNEL_ZA_K_TILE + jjj * KERNEL_M_TILE + iiii * KERNEL_K_TILE + jjjj;
//                                     if(now_M + i + ii + iii + iiii >= M || now_K + j + jj + jjj + jjjj >= K){
//                                         buffer_A[buffer_offset] = 0;
//                                     }else{
//                                         buffer_A[buffer_offset] = A[(i + ii + iii + iiii) * lda + j + jj + jjj + jjjj];
//                                     }
                                
//                                 }
//                             }
//                         }
//                     }
                
//                 }
//             }
//         }
//     }
// }

template<int64_t KERNEL_M_TILE, int64_t KERNEL_K_TILE, int64_t KERNEL_ZA_M_TILE, int64_t KERNEL_ZA_K_TILE, int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L2_M_TILE, int64_t L2_K_TILE>
void pack_a_L2(int8_t* A, int8_t* buffer_A, int64_t lda, int64_t M, int64_t K, int64_t now_M, int64_t now_K){
    int32_t* A_int32 = reinterpret_cast<int32_t*>(A);
    int32_t* buffer_A_int32 = reinterpret_cast<int32_t*>(buffer_A);
    for(int64_t i = 0; i < L2_M_TILE; i += L1_M_TILE){
        for(int64_t j = 0; j < L2_K_TILE; j += L1_K_TILE){

            for(int64_t ii = 0; ii < L1_M_TILE; ii += KERNEL_ZA_M_TILE){
                for(int64_t jj = 0; jj < L1_K_TILE; jj += KERNEL_ZA_K_TILE){

                    for(int64_t iii = 0; iii < KERNEL_ZA_M_TILE; iii += KERNEL_M_TILE){
                        for(int64_t jjj = 0; jjj < KERNEL_ZA_K_TILE; jjj += KERNEL_K_TILE){

                            for(int64_t iiii=0; iiii < KERNEL_M_TILE; ++iiii){
                                // offset by int8 size, divide by 4 to int32 offset
                                int64_t buffer_offset = i * L2_K_TILE + j * L1_M_TILE + ii * L1_K_TILE + jj * KERNEL_ZA_M_TILE + iii * KERNEL_ZA_K_TILE + jjj * KERNEL_M_TILE + iiii * KERNEL_K_TILE;
                                // we assert K must be padded(K mod 4 == 0)
                                if(now_M + i + ii + iii + iiii >= M){
                                    buffer_A_int32[buffer_offset / 4] = 0;
                                }else{
                                    buffer_A_int32[buffer_offset / 4] = A_int32[((i + ii + iii + iiii) * lda + j + jj + jjj) / 4];
                                }
                            }
                        }
                    }
                
                }
            }
        }
    }
}


template<int64_t KERNEL_K_TILE, int64_t KERNEL_N_TILE, int64_t KERNEL_ZA_K_TILE, int64_t KERNEL_ZA_N_TILE, int64_t L1_K_TILE, int64_t L1_N_TILE, int64_t L2_K_TILE, int64_t L2_N_TILE>
void pack_b_L2(const int8_t* B, int8_t* buffer_B, int64_t ldb, int64_t K, int64_t N, int64_t now_K, int64_t now_N){
    for(int64_t i = 0; i < L2_K_TILE; i += L1_K_TILE){
        for(int64_t ii = 0; ii < L1_K_TILE; ii += KERNEL_ZA_K_TILE){
            for(int64_t iii = 0; iii < KERNEL_ZA_K_TILE; iii += KERNEL_K_TILE){
                for(int64_t iiii = 0; iiii < KERNEL_K_TILE; ++iiii){

                    for(int64_t j = 0; j < L2_N_TILE; j += L1_N_TILE){
                        for(int64_t jj = 0; jj < L1_N_TILE; jj += KERNEL_ZA_N_TILE){
                            for(int64_t jjj = 0; jjj < KERNEL_ZA_N_TILE; jjj += KERNEL_N_TILE){
                                for(int64_t jjjj = 0; jjjj < KERNEL_N_TILE; ++jjjj){
                                    int64_t buffer_offset = i * L1_N_TILE + j * L2_K_TILE + ii * KERNEL_ZA_N_TILE + jj * L1_K_TILE + iii * KERNEL_N_TILE + jjj * KERNEL_ZA_K_TILE + iiii + jjjj * KERNEL_K_TILE;
                                    if(now_K + i + ii + iii + iiii >= K || now_N + j + jj + jjj + jjjj >= N){
                                        buffer_B[buffer_offset] = 0;
                                    }else{
                                        buffer_B[buffer_offset] = B[(i + ii + iii + iiii) * ldb + j + jj + jjj + jjjj];
                                    }  
                                } 
                            }
                        }
                    }

                }
            }
        }
    }
}


template<int64_t KERNEL_ZA_M_TILE, int64_t KERNEL_ZA_K_TILE, int64_t KERNEL_ZA_N_TILE>
void kernel_gemm(int8_t* A, int8_t* B, int32_t* C, int64_t M, int64_t K, int64_t N, int64_t ldc){
    int64_t SVL_s = 16;
    for(int64_t i = 0; i < M; i+=KERNEL_ZA_M_TILE){
        for(int64_t j = 0; j < N; j += KERNEL_ZA_N_TILE){
            auto C_base = C + i * ldc + j;
            load_c_i32_32x32(C_base, ldc, SVL_s);
            for(int64_t k = 0; k < K; k += KERNEL_ZA_K_TILE){
                int64_t ordered_off_A = ROW_ORDERED_INDEX(i, k, KERNEL_ZA_M_TILE, K);
                int64_t ordered_off_B = COL_ORDERED_INDEX(k, j, K, KERNEL_ZA_N_TILE);
                cal_s8s8s32_32x32(A + ordered_off_A, B + ordered_off_B, KERNEL_ZA_K_TILE, SVL_s);
            }
            store_i32_32x32(C_base, ldc, SVL_s);
        }
    }
}

// template<int64_t KERNEL_M_TILE, int64_t KERNEL_N_TILE>
// void kernel_gemm_disable_load(int8_t* A, int8_t* B, int32_t* C, int64_t M, int64_t K, int64_t N, int64_t ldc){
//     for(int64_t i = 0; i < M; i += KERNEL_M_TILE){
//         for(int64_t j = 0; j < N; j += KERNEL_N_TILE){
//             auto C_base = C + i * ldc + j;
//             sme_4n_cal_k(A + i * K, B + j * K, K);
//             // store data to C
//             store_c_int32_t(C_base, ldc, 16);
//         }
//     }
// }

// M, K, N = L2_M_TILE, L2_K_TILE, L2_N_TILE
template<int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L1_N_TILE, int64_t KERNEL_ZA_M_TILE, int64_t KERNEL_ZA_K_TILE, int64_t KERNEL_ZA_N_TILE>
void L1_gemm(int8_t* A, int8_t* B, int32_t* C, int64_t M, int64_t K, int64_t N, int64_t ldc){
    // the preprocess of A and B(L1 size) is over
    for(int64_t i = 0; i < M; i += L1_M_TILE){  
        for(int64_t k = 0; k < K; k += L1_K_TILE){
            for(int64_t j = 0; j < N; j += L1_N_TILE){
                // A[i][k] x B[k][j], for now, we are accessing preprocessed data.
                int64_t ordered_off_A = ROW_ORDERED_INDEX(i, k, L1_M_TILE, K);
                int64_t ordered_off_B = COL_ORDERED_INDEX(k, j, K, L1_N_TILE);
                kernel_gemm<KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE>(A + ordered_off_A, B + ordered_off_B, C + i * ldc + j, L1_M_TILE, L1_K_TILE, L1_N_TILE, ldc);
            }
        }
    }
}


template<int64_t L2_M_TILE, int64_t L2_K_TILE, int64_t L2_N_TILE, int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L1_N_TILE>
void af2_gemm_s8s8s32(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32){
    // float sp[32 * 16];
    // save2sp(sp);
    // ================== fixed ==================
    // L1 must be 32x8x32
    constexpr int64_t KERNEL_ZA_M_TILE = 32;
    constexpr int64_t KERNEL_ZA_K_TILE = 8;    
    constexpr int64_t KERNEL_ZA_N_TILE = 32;

    constexpr int64_t KERNEL_M_TILE = 16;
    constexpr int64_t KERNEL_K_TILE = 4;    
    constexpr int64_t KERNEL_N_TILE = 16;


    int64_t padding_M = GET_PADDINGED(M, L2_M_TILE);    // align M at L2_M_TILE
    int64_t padding_N = GET_PADDINGED(N, L2_N_TILE);    
    int64_t padding_K = GET_PADDINGED(K, L2_K_TILE);

    const int64_t lda = K;
    const int64_t ldb = N;
    const int64_t ldc = N;

    const int64_t padding_ldc = padding_N;

    int8_t *L2_a_buffer = new int8_t[L2_M_TILE * L2_K_TILE];
    int8_t *b_buffer = new int8_t[padding_N * padding_K]; // init to zero for padding

    int32_t *C_padding = new int32_t[padding_M * padding_N]();
    // constexpr int64_t threadN = 1024; // 4 * L2_N_TILE of all 32 tile
    // cal C[L2_M_TILE, :]

    asm volatile ("smstart");
    for(int64_t k = 0; k < padding_K; k += L2_K_TILE){
        // trade-off: prepare a zero buffer or fill zero when out of edge
        // memset(L2_a_buffer, 0, L2_M_TILE * L2_K_TILE * sizeof(int8_t));     // init to zero for padding
        pack_a_L2<KERNEL_M_TILE, KERNEL_K_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, L1_M_TILE, L1_K_TILE, L2_M_TILE, L2_K_TILE>(A + k, L2_a_buffer, lda, M, K, 0, k);
        for(int64_t j = 0; j < padding_N; j += L2_N_TILE){
            int64_t buffer_B_offset = COL_ORDERED_INDEX(k, j, padding_K, L2_N_TILE);
            pack_b_L2<KERNEL_K_TILE, KERNEL_N_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE, L1_K_TILE, L1_N_TILE, L2_K_TILE, L2_N_TILE>(B + k * ldb + j, b_buffer + buffer_B_offset, ldb, K, N, k, j);
            L1_gemm<L1_M_TILE, L1_K_TILE, L1_N_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE>(L2_a_buffer, b_buffer + buffer_B_offset, C_padding + j, L2_M_TILE, L2_K_TILE, L2_N_TILE, padding_ldc);
        }
    }


    // then cal C's [L2_M_TILE:, :]  
    for(int64_t i = L2_M_TILE; i < padding_M; i += L2_M_TILE){
        for(int64_t k = 0; k < padding_K; k += L2_K_TILE){
            // memset(L2_a_buffer, 0, L2_M_TILE * L2_K_TILE * sizeof(int8_t));     // init to zero for padding
            pack_a_L2<KERNEL_M_TILE, KERNEL_K_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, L1_M_TILE, L1_K_TILE, L2_M_TILE, L2_K_TILE>(A + i * lda + k, L2_a_buffer, lda, M, K, i, k);
            for(int64_t j = 0; j < padding_N; j += L2_N_TILE){
                int64_t buffer_B_offset = COL_ORDERED_INDEX(k, j, padding_K, L2_N_TILE); 
                L1_gemm<L1_M_TILE, L1_K_TILE, L1_N_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE>(L2_a_buffer, b_buffer + buffer_B_offset, C_padding + i * padding_ldc + j, L2_M_TILE, L2_K_TILE, L2_N_TILE, padding_ldc);
            }
        }
    }
    asm volatile ("smstop");

    for(int64_t i = 0; i < M; ++i){
        for(int64_t j = 0; j < N; ++j){
            C_int32[i * ldc + j] = C_padding[i * padding_N + j];
        }
    }
    delete_arrays(L2_a_buffer, b_buffer, C_padding);
    
}

void af2_gemm_s8s8s32_dispatch(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32, bool verbose);

// A: col_major 
template<int64_t L1_K_TILE, int64_t L1_M_TILE, int64_t L2_K_TILE, int64_t L2_M_TILE>
void pack_a_L2_trn(int8_t* A, int8_t* buffer_A, int64_t lda, int64_t K, int64_t M, int64_t now_K, int64_t now_M){
    for(int64_t i = 0; i < L2_K_TILE; i += L1_K_TILE){
        for(int64_t j = 0; j < L2_M_TILE; j += L1_M_TILE){
            for(int64_t ii = 0; ii < L1_K_TILE; ii += 4){
                for(int64_t jj = 0; jj < L1_M_TILE; jj += svcntb()){
                    int64_t buffer_offset = COL_ORDERED_INDEX(i, j, L2_K_TILE, L1_M_TILE) + COL_ORDERED_INDEX(ii, jj, L1_K_TILE, 4);
                    // svbool_t pg = svwhilelt_b32(now + j + jj, M);
                    pack_a_L2_kernel(A + (i + ii) * lda + j + jj, buffer_A + buffer_offset, M, now_M + j + jj, M);
                }
            }            
        }
    }
}

// void kernel_gemm_trn(int8_t* A, int8_t* B, int32_t* C, int64_t M, int64_t K, int64_t N, int64_t ldc){
    // int64_t SVL_s = 16;

    // for(int64_t i = 0; i < M; i += 64){
    //     for(int64_t j = 0; j < N; j += 64){
    //         auto C_base = C + i * ldc + j;
    //         for(int64_t ii = 0; ii < 64; ii += 16){
    //             auto C_base_row = C_base + ii * ldc;
    //             load_c_i32_16x64(C_base_row, ldc, SVL_s);
    //             // for(int64_t k = 0; k < K; k += 4){
    //             //     int64_t ordered_off_A = COL_ORDERED_INDEX(k, i, K, 64) + ii * 4;    // +0/+64/+128/+192
    //             //     int64_t ordered_off_B = COL_ORDERED_INDEX(k, j, K, 64);
    //             //     cal_s8s8s32_16x64(A + ordered_off_A, B + ordered_off_B, 4);
    //             // }
    //             cal_s8s8s32_16x64(A + i * K, B + j * K, K);
    //             store_i32_16x64(C_base_row, ldc, SVL_s);
    //         }
    //         /* another way cal 64x4x64 */
    //         // for(int64_t k = 0; k < K; k += 4){
    //         //     int64_t ordered_off_B = COL_ORDERED_INDEX(k, j, K, 64);
    //         //     for(int64_t ii = 0; ii < 64; ii += 16){
    //         //         auto C_base_row = C + i * ldc + j + ii * ldc;
    //         //         int64_t ordered_off_A = COL_ORDERED_INDEX(k, i, K, 64) + ii * 4;    // +0/+64/+128/+192
    //         //         load_c_i32_16x64(C_base_row);
    //         //         cal_s8s8s32_16x64(A + ordered_off_A, B + ordered_off_B, C_base_row);
    //         //         store_i32_16x64(C_base_row, ldc, SVL_s)
    //         //     }   
    //         // }
    //     }
    // }

// }
// template<int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L1_N_TILE>
// void L1_gemm_trn(int8_t* A, int8_t* B, int32_t* C, int64_t M, int64_t K, int64_t N, int64_t ldc){
//     // the preprocess of A and B(L1 size) is over
//     for(int64_t i = 0; i < M; i += L1_M_TILE){  
//         for(int64_t k = 0; k < K; k += L1_K_TILE){
//             for(int64_t j = 0; j < N; j += L1_N_TILE){
//                 // A[i][k] x B[k][j], for now, we are accessing preprocessed data.
//                 int64_t ordered_off_A = COL_ORDERED_INDEX(k, i, K, L1_M_TILE);
//                 int64_t ordered_off_B = COL_ORDERED_INDEX(k, j, K, L1_N_TILE);
//                 kernel_gemm_trn(A + ordered_off_A, B + ordered_off_B, C + i * ldc + j, L1_M_TILE, L1_K_TILE, L1_N_TILE, ldc);
//             }
//         }
//     }
// }

// template<int64_t L2_M_TILE, int64_t L2_K_TILE, int64_t L2_N_TILE, int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L1_N_TILE>
// void af2_gemm_s8s8s32_col_major(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32){
//     // float sp[32 * 16];
//     // save2sp(sp);
//     // ================== fixed ==================
//     // L1 must be 32x8x32
//     constexpr int64_t KERNEL_ZA_M_TILE = 32;
//     constexpr int64_t KERNEL_ZA_K_TILE = 8;    
//     constexpr int64_t KERNEL_ZA_N_TILE = 32;

//     constexpr int64_t KERNEL_M_TILE = 16;
//     constexpr int64_t KERNEL_K_TILE = 4;    
//     constexpr int64_t KERNEL_N_TILE = 16;


//     int64_t padding_M = GET_PADDINGED(M, L2_M_TILE);    // align M at L2_M_TILE
//     int64_t padding_N = GET_PADDINGED(N, L2_N_TILE);    
//     int64_t padding_K = GET_PADDINGED(K, L2_K_TILE);

//     assert(padding_K == K);

//     const int64_t lda = M;
//     const int64_t ldb = N;
//     const int64_t ldc = N;

//     const int64_t padding_ldc = padding_N;

//     int8_t *L2_a_buffer = new int8_t[L2_M_TILE * L2_K_TILE];
//     int8_t *b_buffer = new int8_t[padding_N * padding_K]; // init to zero for padding

//     int32_t *C_padding = new int32_t[padding_M * padding_N]();
//     // constexpr int64_t threadN = 1024; // 4 * L2_N_TILE of all 32 tile
//     // cal C[L2_M_TILE, :]

//     asm volatile ("smstart");
    
//     for(int64_t k = 0; k < padding_K; k += L2_K_TILE){
//         pack_a_L2_trn<L1_K_TILE, L1_M_TILE, L2_K_TILE, L2_M_TILE>(A + lda * k, L2_a_buffer, lda, K, M, k, 0);
//         for(int64_t j = 0; j < padding_N; j += L2_N_TILE){
//             int64_t buffer_B_offset = COL_ORDERED_INDEX(k, j, padding_K, L2_N_TILE);
//             pack_a_L2_trn<L1_K_TILE, L1_N_TILE, L2_K_TILE, L2_N_TILE>(B + k * ldb + j, b_buffer + buffer_B_offset, ldb, K, N, k, j);
//             L1_gemm<L1_M_TILE, L1_K_TILE, L1_N_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE>(L2_a_buffer, b_buffer + buffer_B_offset, C_padding + j, L2_M_TILE, L2_K_TILE, L2_N_TILE, padding_ldc);
//         }
//     }


//     // then cal C's [L2_M_TILE:, :]  
//     for(int64_t i = L2_M_TILE; i < padding_M; i += L2_M_TILE){
//         for(int64_t k = 0; k < padding_K; k += L2_K_TILE){
//             // memset(L2_a_buffer, 0, L2_M_TILE * L2_K_TILE * sizeof(int8_t));     // init to zero for padding
//             pack_a_L2<KERNEL_M_TILE, KERNEL_K_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, L1_M_TILE, L1_K_TILE, L2_M_TILE, L2_K_TILE>(A + i * lda + k, L2_a_buffer, lda, M, K, i, k);
//             for(int64_t j = 0; j < padding_N; j += L2_N_TILE){
//                 int64_t buffer_B_offset = COL_ORDERED_INDEX(k, j, padding_K, L2_N_TILE); 
//                 L1_gemm<L1_M_TILE, L1_K_TILE, L1_N_TILE, KERNEL_ZA_M_TILE, KERNEL_ZA_K_TILE, KERNEL_ZA_N_TILE>(L2_a_buffer, b_buffer + buffer_B_offset, C_padding + i * padding_ldc + j, L2_M_TILE, L2_K_TILE, L2_N_TILE, padding_ldc);
//             }
//         }
//     }
//     asm volatile ("smstop");

//     for(int64_t i = 0; i < M; ++i){
//         for(int64_t j = 0; j < N; ++j){
//             C_int32[i * ldc + j] = C_padding[i * padding_N + j];
//         }
//     }
//     delete_arrays(L2_a_buffer, b_buffer, C_padding);
    
// }


// template<int64_t KERNEL_M_TILE, int64_t KERNEL_ZA_M_TILE, int64_t KERNEL_ZA_K_TILE, int64_t L1_M_TILE, int64_t L1_K_TILE, int64_t L2_M_TILE>
// void pack_a_L2_full_k(int8_t* A, int8_t* buffer_A, int8_t* B, int8_t* buffer_B, int64_t M, int64_t K, int64_t N){
//     int32_t* A_int32 = reinterpret_cast<int32_t*>(A);
//     int32_t* buffer_A_int32 = reinterpret_cast<int32_t*>(buffer_A);
    
//     int8_t* buffer_A_16x4 = new int8_t[64];
//     int32_t* buffer_A_16x4_i32 = reinterpret_cast<int32_t*>(buffer_A_16x4);

//     int64_t lda = K, ldb = N, ldc = N;
//     constexpr int64_t svl_s = 16;
//     // cal C[L2_M_TILE, :]
    
//     for(int64_t j = 0; j < N; j += 4 * SVL_s){
//         asm volatile ("smstart");
//         for(int64_t k = 0; k < K; k += 4){
//             // pack A for 1 ZA Tile to tmp_buffer
//             for(int64_t i = 0; i < SVL_s; i += SVL_s){      // only once
//                 for(int64_t ii = 0; ii < SVL_s; ++ii){
//                     // int64_t buffer_offset = ROW_ORDERED_INDEX(i+ii, k, SVL_s, K);
//                     // buffer_A_int32[buffer_offset / 4] = A_int32[((i + ii) * lda + k) / 4];
//                     int64_t buffer_offset = ii;
//                     if(i + ii < M && i + ii < padding_M){
//                         buffer_A_16x4_i32[buffer_offset] = A_int32[((i + ii) * lda + k) / 4];
//                     }else{
//                         buffer_A_16x4_i32[buffer_offset] = 0;
//                     }
//                 }
//             }
//             // pack B for 4 ZA Tile to buffer
//             for(int64_t jj = 0; jj < 4 * SVL_s; jj += SVL_s){
//                 for(int64_t jjj = 0; jjj < SVL_s; ++jjj){

//                     if(jj + jjj < N && jj + jjj < padding_N){
//                         for(int64_t kk = 0; kk < 4; ++kk){
//                             int64_t buffer_offset = COL_ORDERED_INDEX(k, j, K, 4 * SVL_s) + ROW_ORDERED_INDEX(0, jj, 4, SVL_s) + kk * COL_ORDERED_INDEX(kk, jjj, 4, 1); // k * 4 * SVL_s + j * K + jj * 4
//                             buffer_B[buffer_offset] = B[(k + kk) * ldb + j + jj + jjj];
//                         }
//                     }else{
//                         for(int64_t kk = 0; kk < 4; ++kk){
//                             int64_t buffer_offset = COL_ORDERED_INDEX(k, j, K, 4 * SVL_s) + ROW_ORDERED_INDEX(0, jj, 4, SVL_s) + kk * COL_ORDERED_INDEX(kk, jjj, 4, 1); // k * 4 * SVL_s + j * K + jj * 4
//                             buffer_B[buffer_offset] = 0;
//                         }
//                     }
                    
//                 }
//             }
//             smopa_16x64(buffer_A_16x4, buffer_B + COL_ORDERED_INDEX(k, j, K, 4 * SVL_s));
//         }
//         store_i32_16x64(C + j, ldc, 16);
//         asm volatile ("smstop");
//     }
// }


void af2_gemm_s8s8s32_alpha(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, float *C_int32, const float* alpha);

void af2_gemm_s8s8s32_transB(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32);
void af2_gemm_s8s8s32_2x2_pack(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32, const float* alpha);
void af2_gemm_s8s8s8(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int8_t* q_data_ptr, const float* alpha, float& scale);
void af2_gemm_s8s8s8_fp16(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int8_t *q_data_ptr, const float *alpha, float& scale);
// void af2_s8s8s32_packed_qk(const int64_t M, const int64_t N, const int64_t K, int8_t *A, int8_t *B, int32_t *C_int32);
void af2_s8s8s32_packed_qk(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, float *C_int32, const float* alpha);
void af2_s8s8s32_packed_qk(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, __fp16 *C_int32, const float *alpha);
void af2_s8s8s32_packed_qk_bias(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, __fp16 *C_int32, const float *alpha, float* bias);
void af2_s8s8s32_packed_qk_bias_fp32(const int64_t M, const int64_t K, const int64_t N, int8_t *A, int8_t *B, float32_t *C_int32, const float *alpha, float* bias);
#endif
