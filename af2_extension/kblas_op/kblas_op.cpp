
#include <ATen/core/TensorBody.h>
#include <arm_sve.h>
#include <c10/core/GeneratorImpl.h>
#include <ksvml.h>
#include <torch/extension.h>
#include <stdio.h>
#include <chrono>
#include <omp.h>
#include <type_traits>
#include <math.h>
#include <mpi.h>
#include "gemm.h"
#include "torch_wrapper.h"
#include "kblas_op_impl.h"

const char *safe_getenv(const char *argc, const char *default_val);

void omp_all_gather(char *recv_buf, const char *send_buf, size_t len);

template <bool is_large_batch>
void shm_all_gather_cat(
    char *recv_buf, const char *send_buf, size_t batch_dim, size_t res_leading_dim, size_t local_dim, size_t block_dim);
void shm_all_gather(char *recv_buf, const char *send_buf, size_t len);
void shm_alltoall(char *recv_buf,
                  const char *send_buf,
                  int64_t len0,
                  int64_t len1,
                  int64_t len2,
                  int64_t recv_len,
                  int64_t global_len0);
int64_t shm_reduce(int64_t val);
#define ENABLE_CHECK 0
#undef AT_ASSERTM
#define AT_ASSERTM(...)

int64_t elem_size(at::Tensor &t)
{
    if (t.dtype() == torch::kBFloat16 || t.dtype() == torch::kHalf)
    {
        return 2;
    }
    else if (t.dtype() == torch::kFloat32 || t.dtype() == torch::kFloat)
    {
        return 4;
    }
    else if (t.dtype() == torch::kFloat64 || t.dtype() == torch::kDouble)
    {
        return 8;
    }
    else
    {
        std::cerr << "unsupported dtype" << std::endl;
        exit(0);
    }
}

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
            if (max_val > 65532)
            {
                fprintf(stderr, "[WARNING] overflow val [%f] found at %s:%d\n", max_val, file, line);
            }
        }
    }
}

#define CHECK_FP(ptr, len) __check_fp((ptr), (size_t)(len), __FILE__, __LINE__)
// #define CHECK_FP(ptr, len) \
// if (ENABLE_CHECK) \
// do\
// {\
//     int64_t nan_count = 0; \
//     for (int64_t ___i = 0; ___i < (len); ++___i)\
//     {\
//         if (std::isnan((float)((ptr)[(size_t)___i])))\
//         {\
//             nan_count++;\
//         }\
//     }\
//     if (nan_count != 0)\
//     {\
//         fprintf(stderr, "[WARNING] nan [%ld/%ld] found at %s:%d\n", nan_count, (len),  __FILE__, __LINE__);\
//     }\
//     int64_t inf_count = 0; \
//     for (int64_t ___i = 0; ___i < (len); ++___i)\
//     {\
//         if (std::isinf((float)((ptr)[(size_t)___i])))\
//         {\
//             inf_count++;\
//         }\
//     }\
//     if (inf_count != 0)\
//     {\
//         fprintf(stderr, "[WARNING] inf [%ld/%ld] found at %s:%d\n", inf_count, (len),  __FILE__, __LINE__);\
//     }\
//     if constexpr (std::is_same_v<std::remove_cvref_t<decltype(*(ptr))>, float>) \
//     {\
//         float max_val = 0;\
//         for (int64_t ___i = 0; ___i < (len); ++___i)\
//         {\
//             max_val = std::max(fabs((ptr)[___i]), max_val);\
//         }\
//         if (max_val > 65532)\
//         {\
//             fprintf(stderr, "[WARNING] overflow val [%f] found at %s:%d\n", max_val,  __FILE__, __LINE__);\
//         }\
//     }\
// } while(0)

// #define CHECK_FP(...) 1

#define BGEMM
#include <kblas.h>

#define TIMER_SETUP()                                                                                                  \
    auto start = std::chrono::high_resolution_clock::now();                                                            \
    auto end = std::chrono::high_resolution_clock::now();                                                              \
    std::chrono::duration<double, std::milli> elapsed = end - start;

#define TIMER_ST() start = std::chrono::high_resolution_clock::now();
#define TIMER_ED()                                                                                                     \
    end = std::chrono::high_resolution_clock::now();                                                                   \
    elapsed = end - start;

#define TIMER_LOG(fmt) fprintf(stderr, "[INFO] " fmt ": %lf\n", elapsed.count());

float sve_max(int len, const float *ptr);

void sve_softmax(int64_t other_dims, int last_dim, float *ptr);

void sve_softmax_16(int64_t other_dims, int last_dim, float *ptr, __fp16 *out);
// void softmax(int64_t other_dims, int64_t last_dim, __bf16* ptr);
// void softmax(int64_t other_dims, int64_t last_dim, float* ptr);
template <typename T>
void softmax(int64_t other_dims, int64_t last_dim, T *ptr);

template <typename T>
void softmax_mix(int64_t other_dims, int64_t last_dim, const float *in, T *ptr);

template <typename T>
T *get_ptr(at::Tensor &tensor)
{
    if constexpr (std::is_same_v<T, __bf16>)
    {
        return (__bf16 *)tensor.data_ptr<at::BFloat16>();
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return (float *)tensor.data_ptr<float>();
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        return (T *)tensor.data_ptr<at::Half>();
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T>
auto get_dtype()
{
    if constexpr (std::is_same_v<T, float>)
    {
        return torch::dtype(torch::kFloat32);
    }
    else if constexpr (std::is_same_v<T, __bf16>)
    {
        return torch::dtype(torch::kBFloat16);
    }
    else if constexpr (std::is_same_v<T, __fp16>)
    {
        return torch::dtype(torch::kFloat16);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

// MxK, KxN -> MxN
template <typename T>
void gemm(const enum CBLAS_ORDER order,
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
          const BLASINT ldc)
{
    if (M <= 0 || N <= 0 || K <= 0)
    {
        return;
    }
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

template <typename T>
void gemm32(const enum CBLAS_ORDER order,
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

// template<typename T>
// at::Tensor _fused_gating_attention_fwd(
//     at::Tensor q_data,
//     at::Tensor m_data,
//     at::Tensor bias,
//     at::Tensor nonbatched_bias,
//     at::Tensor query_w,
//     at::Tensor key_w,
//     at::Tensor value_w,
//     at::Tensor gating_w,
//     at::Tensor gating_b,
//     at::Tensor output_w,
//     at::Tensor output_b,
//     int key_dim,
//     int value_dim,
//     bool do_gating
// ) {
//     int64_t B_t = q_data.size(0); // 779
//     int64_t Q_t = q_data.size(1); // 779
//     int64_t A_t = q_data.size(2); // 64
//     int64_t M_t = m_data.size(2);
//     int64_t H_t = query_w.size(1); // 4
//     int64_t C_t = query_w.size(2); // 16
//     int64_t V_t = gating_w.size(2); // 16
//     int64_t O_t = output_w.size(2); // 64
//     int64_t K_t = m_data.size(1); // 779

//     AT_ASSERTM(q_data.size(0) == B_t && q_data.size(1) == Q_t && q_data.size(2) == A_t, "shape of q_data in gating attention not match bqa");
//     AT_ASSERTM(query_w.size(0) == A_t && query_w.size(1) == H_t && query_w.size(2) == C_t, "shape of query_w in gating attention not match bqa");
//     AT_ASSERTM(m_data.size(0) == B_t && m_data.size(1) == K_t && m_data.size(2) == M_t, "shape of m_data in gating attention not match bqa");
//     AT_ASSERTM(key_w.size(0) == M_t && key_w.size(1) == H_t && key_w.size(2) == C_t, "shape of key_w in gating attention not match bqa");
//     AT_ASSERTM(value_w.size(0) == M_t && value_w.size(1) == H_t && value_w.size(2) == C_t, "shape of value_w in gating attention not match bqa");
//     AT_ASSERTM(
//         (bias.size(0) == B_t && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t)
//         || (bias.size(0) == 1 && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t),
//         "shape of bias in gating attention not match bqa");
//     AT_ASSERTM(
//         (nonbatched_bias.size(0) == 0)
//         || (nonbatched_bias.size(0) == H_t && nonbatched_bias.size(1) == Q_t && nonbatched_bias.size(2) == K_t),
//         "shape of nonbatched_bias in gating attention not match bqa");
//     AT_ASSERTM(gating_w.size(0) == 0 || (gating_w.size(0) == A_t && gating_w.size(1) == H_t && gating_w.size(2) == V_t), "shape of gating_w in gating attention not match bqa");
//     AT_ASSERTM(gating_b.size(0) == 0 || ( gating_b.size(0) == H_t && gating_b.size(1) == V_t), "shape of gating_b in gating attention not match bqa");
//     AT_ASSERTM(output_w.size(0) == H_t && output_w.size(1) == C_t && output_w.size(2) == O_t, "shape of output_w in gating attention not match bqa");
//     AT_ASSERTM(output_b.size(0) == O_t, "shape of output_b in gating attention not match bqa");

//     fprintf(stderr, "gating attention argv: %ld %ld %ld %ld %ld %ld %ld %ld\n", B_t, Q_t, A_t, H_t, C_t, V_t, O_t, K_t);

//     q_data = (q_data).contiguous();
//     m_data = (m_data).contiguous();
//     bias = (bias).contiguous();
//     if (nonbatched_bias.size(0) > 0)
//     {
//         nonbatched_bias = (nonbatched_bias).contiguous();
//     }
//     query_w = (query_w).contiguous();
//     key_w = (key_w).contiguous();
//     value_w = (value_w).contiguous();
//     gating_w = (gating_w).contiguous();
//     gating_b = (gating_b).contiguous();
//     output_w = (output_w).contiguous();
//     output_b = (output_b).contiguous();

//     auto q_data_ptr = get_ptr<T>(q_data);
//     auto m_data_ptr = get_ptr<T>(m_data);
//     auto bias_ptr = get_ptr<float>(bias);
//     auto nonbatched_bias_ptr = nonbatched_bias.size(0) > 0 ?
//         get_ptr<float>(nonbatched_bias)
//         : nullptr;
//     auto query_w_ptr = get_ptr<T>(query_w);
//     auto key_w_ptr = get_ptr<T>(key_w);
//     auto value_w_ptr = get_ptr<T>(value_w);
//     auto gating_w_ptr = get_ptr<T>(gating_w);
//     auto gating_b_ptr = get_ptr<T>(gating_b);
//     auto output_w_ptr = get_ptr<T>(output_w);
//     auto output_b_ptr = get_ptr<T>(output_b);

//     // if (!do_gating)
//     // {
//     //     #define STR1(s) #s
//     //     #define STR2(s) STR1(s)
//     //     FILE* f;
//     //     #define DUMP(name, len) \
//     //     f = fopen( STR2(name)  ".bin", "wb"); \
//     //     fwrite(name ## _ptr, len, sizeof(* name ## _ptr), f); \
//     //     fclose(f);
//     //     DUMP(q_data, B_t*Q_t*A_t)
//     //     DUMP(m_data, B_t*Q_t*M_t)
//     //     DUMP(bias, K_t)
//     //     if(nonbatched_bias_ptr)
//     //         DUMP(nonbatched_bias, B_t*K_t)
//     //     DUMP(query_w, A_t*H_t*C_t)
//     //     DUMP(key_w, M_t*H_t*C_t)
//     //     DUMP(value_w, M_t*H_t*C_t)
//     //     DUMP(output_w, C_t*H_t*O_t)
//     //     DUMP(output_b, O_t)
//     // }

//     auto q = torch::empty({B_t,Q_t,H_t,C_t}, get_dtype<T>());
//     // auto q_ptr = new T[B_t*Q_t*H_t*C_t];
//     auto q_ptr = get_ptr<T>(q);
//     auto v = torch::empty({B_t,K_t,H_t,C_t}, get_dtype<T>());
//     // auto v_ptr = new T[B_t*K_t*H_t*C_t];
//     auto v_ptr = get_ptr<T>(v);
//     auto k = torch::empty({B_t,K_t,H_t,C_t}, get_dtype<T>());
//     // auto k_ptr = new T[B_t*K_t*H_t*C_t];
//     auto k_ptr = get_ptr<T>(k);
//     int omp_threads = omp_get_max_threads();

//     BlasSetNumThreads(1);
//     auto start = std::chrono::high_resolution_clock::now();
//     int64_t BLOCK_BQ = 64;
//     if (Q_t==K_t && q_data_ptr == m_data_ptr)
//     {
//         int64_t BLOCK_BQ = 64;
//         #pragma omp parallel for
//         for (int64_t bq = 0; bq < B_t*Q_t; bq += BLOCK_BQ)
//         {
//             int64_t in_block_bq = std::min(BLOCK_BQ, B_t*Q_t-bq);
//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, H_t*C_t, A_t, (T)(1./sqrt(key_dim)),
//                 q_data_ptr + bq * A_t, A_t, query_w_ptr,
//                 H_t*C_t, (T)0, q_ptr + bq*H_t*C_t, H_t*C_t);

//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, H_t*C_t, M_t, (T)1.,
//                 m_data_ptr+bq*M_t, M_t, key_w_ptr,
//                 H_t*C_t, (T)0, k_ptr + bq*H_t*C_t, H_t*C_t);

//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, H_t*C_t, M_t, (T)1.,
//                 m_data_ptr + bq*M_t, M_t, value_w_ptr,
//                 H_t*C_t, (T)0, v_ptr + bq*H_t*C_t, H_t*C_t);

//         }
//     }
//     else
//     {
//         int64_t BLOCK_BK = 64;
//         #pragma omp parallel for
//         for (int64_t bq = 0; bq < B_t*Q_t; bq += BLOCK_BQ)
//         {
//             int64_t in_block_bq = std::min(BLOCK_BQ, B_t*Q_t-bq);
//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, H_t*C_t, A_t, (T)(1./sqrt(key_dim)),
//                 q_data_ptr + bq * A_t, A_t, query_w_ptr,
//                 H_t*C_t, (T)0, q_ptr + bq*H_t*C_t, H_t*C_t);
//         }
//         #pragma omp parallel for
//         for (int64_t bk = 0; bk < B_t*K_t; bk += BLOCK_BK)
//         {
//             int64_t in_block_bk = std::min(BLOCK_BK, B_t*K_t-bk);
//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bk, H_t*C_t, M_t, (T)1.,
//                 m_data_ptr+bk*M_t, M_t, key_w_ptr,
//                 H_t*C_t, (T)0, k_ptr + bk*H_t*C_t, H_t*C_t);

//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bk, H_t*C_t, M_t, (T)1.,
//                 m_data_ptr + bk*M_t, M_t, value_w_ptr,
//                 H_t*C_t, (T)0, v_ptr + bk*H_t*C_t, H_t*C_t);
//         }

//     }
//     CHECK_FP(value_w_ptr, M_t*H_t*C_t);
//     CHECK_FP(q_ptr, B_t*Q_t*H_t*C_t);
//     CHECK_FP(k_ptr, B_t*K_t*H_t*C_t);
//     CHECK_FP(v_ptr, B_t*K_t*H_t*C_t);

//     // #pragma omp parallel sections
//     // {
//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*Q_t, H_t*C_t, A_t, (T)(1./sqrt(key_dim)),
//     //             q_data_ptr, A_t, query_w_ptr,
//     //             H_t*C_t, (T)0, q_ptr, H_t*C_t);
//     //     }

//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t, A_t, (T)1.,
//     //             m_data_ptr, A_t, key_w_ptr,
//     //             H_t*C_t, (T)0, k_ptr, H_t*C_t);
//     //     }

//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t, A_t, (T)1.,
//     //             m_data_ptr, A_t, value_w_ptr,
//     //             H_t*C_t, (T)0, v_ptr, H_t*C_t);
//     //     }
//     // }
//     auto end = std::chrono::high_resolution_clock::now();

//     std::chrono::duration<double, std::milli> elapsed = end - start;
//     fprintf(stderr, "[INFO] pass q,k,v: %lf\n", elapsed.count());

//     auto logits = torch::empty({B_t, H_t, Q_t, K_t}, get_dtype<T>());
//     // auto logits_fp32 = at::Tensor({B_t, H_t, Q_t, K_t}, get_dtype<float>());
//     // auto logits_ptr = new T[B_t* H_t* Q_t*K_t];
//     auto logits_ptr =get_ptr<T>(logits);
//     // auto logits_fp32_ptr =get_ptr<float>(logits_fp32);

//     start = std::chrono::high_resolution_clock::now();

//     BlasSetNumThreads(1);
//     // bqhc,bkhc->bhqk
//     #pragma omp parallel for collapse(2)
//     for (int64_t i = 0; i < B_t; ++i) {
//         for (int64_t j = 0; j < H_t; ++j)
//         {
//             constexpr int64_t BLOCK_Q = 64;
//             constexpr int64_t BLOCK_K = 64;
//             for(int q = 0; q < Q_t; q += BLOCK_Q)
//             {
//                 int in_block_q = std::min(BLOCK_Q, Q_t-q);

//                 float tmp_logits_fp32[BLOCK_Q*K_t];
//                 float* tmp_logits_fp32_ptr = (float*)tmp_logits_fp32;

//                 if (bias.size(0) == B_t)
//                 {

//                     for (int u = 0; u < in_block_q; ++u)
//                     {
//                         memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr + i*K_t, sizeof(*bias_ptr)*K_t);
//                     }
//                     CHECK_FP(bias_ptr + i * K_t, K_t);
//                 }
//                 else
//                 {
//                     for (int u = 0; u < in_block_q; ++u)
//                     {
//                         memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr, sizeof(*bias_ptr)*K_t);
//                     }
//                     CHECK_FP(bias_ptr, K_t);
//                 }

//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 gemm32(CblasRowMajor, CblasNoTrans, CblasTrans,
//                             in_block_q, K_t, C_t, (T)1.,
//                             &q_ptr[i * Q_t*H_t*C_t + j * C_t + q * C_t*H_t], C_t * H_t,
//                             &k_ptr[i * K_t * H_t * C_t + j * C_t], C_t * H_t,
//                             (T)1.,
//                             &tmp_logits_fp32_ptr[0], K_t);
//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 if(nonbatched_bias_ptr)
//                 {
//                     for (int64_t u = 0; u < in_block_q*K_t; ++u)
//                     {
//                         tmp_logits_fp32_ptr[u] += nonbatched_bias_ptr[j*Q_t*K_t+q*K_t+u];
//                     }
//                 }
//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 if constexpr (std::is_same_v<T,__fp16>)
//                 {
//                     sve_softmax_16(in_block_q, K_t, tmp_logits_fp32_ptr, logits_ptr + i*H_t*Q_t*K_t + j * Q_t*K_t + q*K_t);
//                     CHECK_FP(logits_ptr + i*H_t*Q_t*K_t + j * Q_t*K_t + q*K_t, in_block_q * K_t);
//                 }
//                 else if constexpr (std::is_same_v<T, float>)
//                 {
//                     sve_softmax(in_block_q, K_t, tmp_logits_fp32_ptr);
//                     CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                     memcpy(logits_ptr + i*H_t*Q_t*K_t+j*Q_t*K_t+q*K_t, tmp_logits_fp32_ptr, sizeof(float)*in_block_q*K_t);
//                 }
//                 else
//                 {
//                     fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
//                     throw nullptr;
//                 }
//             }
//         }
//     }
//     end = std::chrono::high_resolution_clock::now();
//     elapsed = (end - start);

//     fprintf(stderr, "[INFO] pass logits: %lf\n", elapsed.count());

//     start = std::chrono::high_resolution_clock::now();
//     auto weights_ptr = logits_ptr;
//     // fprintf(stderr, "[INFO] pass sigmoid: %lf\n", elapsed.count());
//     // auto weighted_avg_ptr = new T[B_t*Q_t*H_t*C_t];
//     auto weighted_avg = torch::empty({B_t,Q_t,H_t,C_t}, get_dtype<T>());
//     auto weighted_avg_ptr = get_ptr<T>(weighted_avg);

//     #pragma omp parallel for
//     for (int64_t i = 0; i < B_t; ++i) {
//         for (int64_t j = 0; j < H_t; ++j)
//         {
//             omp_set_num_threads(1);
//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
//                         Q_t, C_t, K_t, (T)1.,
//                         &weights_ptr[i * H_t*Q_t*K_t + j * Q_t*K_t], K_t,
//                         &v_ptr[i * K_t * H_t * C_t + j * C_t], C_t * H_t,
//                         (T)0.,
//                         &weighted_avg_ptr[i * Q_t*H_t*C_t + j * C_t], H_t*C_t);
//         }
//     }
//     end = std::chrono::high_resolution_clock::now();
//     elapsed = (end - start);
//     fprintf(stderr, "[INFO] weighted gemm: %lf\n", elapsed.count());
//     CHECK_FP(weighted_avg_ptr, B_t*Q_t*H_t*C_t);

//     BlasSetNumThreads(1);
//     if (do_gating)
//     {
//         auto gate_values_ptr = new T[B_t*Q_t*H_t*V_t];

//         start = std::chrono::high_resolution_clock::now();
//         #pragma omp parallel for
//         for (int64_t i = 0; i < B_t*Q_t; ++i)
//         {
//             memcpy(gate_values_ptr + i * H_t*V_t, gating_b_ptr, sizeof(T)*H_t*V_t);
//         }

//         #pragma omp parallel for
//         for (int64_t bq = 0; bq < B_t*Q_t; bq += BLOCK_BQ)
//         {
//             int64_t in_block_bq = std::min(BLOCK_BQ, B_t*Q_t-bq);
//             gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, H_t*V_t, A_t, (T)1.,
//                 q_data_ptr + bq * A_t, A_t, gating_w_ptr,
//                 H_t*V_t, (T)1., gate_values_ptr + bq *H_t*V_t, H_t*V_t);
//         }

//         end = std::chrono::high_resolution_clock::now();
//         elapsed = (end - start);
//         fprintf(stderr, "[INFO] pass gating gemm: %lf\n", elapsed.count());
//         start = std::chrono::high_resolution_clock::now();

//         // sigmoid
//         #pragma omp parallel for
//         for (int64_t i = 0; i < B_t*Q_t*H_t*V_t; ++i)
//         {
//             gate_values_ptr[i] = (T)(1/(1+exp((float)-gate_values_ptr[i])));
//         }
//         end = std::chrono::high_resolution_clock::now();
//         elapsed = (end - start);

//         fprintf(stderr, "[INFO] pass sigmoid: %lf\n", elapsed.count());
//         start = std::chrono::high_resolution_clock::now();
//         omp_set_num_threads(omp_threads);

//         #pragma omp parallel for
//         for (int64_t i = 0; i < B_t*Q_t*H_t*V_t; ++i)
//         {
//             weighted_avg_ptr[i] *= gate_values_ptr[i];
//         }

//         end = std::chrono::high_resolution_clock::now();
//         elapsed = (end - start);

//         fprintf(stderr, "[INFO] pass weighted avg: %lf\n", elapsed.count());
//         delete [] gate_values_ptr;

//     }

//     start = std::chrono::high_resolution_clock::now();

//     auto output = torch::empty({B_t,Q_t,O_t},get_dtype<T>());
//     auto output_ptr = get_ptr<T>(output);

//     #pragma omp parallel for
//     for (int64_t i = 0; i < B_t*Q_t; ++i)
//     {
//         memcpy(output_ptr + i*O_t, output_b_ptr, sizeof(T)*O_t);
//     }

//     #pragma omp parallel for
//     for (int64_t bq = 0; bq < B_t*Q_t; bq += BLOCK_BQ)
//     {
//         int64_t in_block_bq = std::min(B_t*Q_t-bq, BLOCK_BQ);
//         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_bq, O_t, H_t*C_t, (T)1.,
//             weighted_avg_ptr+bq*H_t*C_t, H_t*C_t, output_w_ptr,
//             O_t, (T)1., output_ptr+bq*O_t, O_t);
//     }

//     end = std::chrono::high_resolution_clock::now();
//     elapsed = (end - start);
//     fprintf(stderr, "[INFO] pass output: %lf\n", elapsed.count());

//     CHECK_FP(output_ptr, B_t*Q_t*O_t);
//     BlasSetNumThreads(omp_threads);
//     // delete [] q_ptr;
//     // delete [] k_ptr;
//     // delete [] v_ptr;
//     // delete [] logits_ptr;
//     // delete [] weighted_avg_ptr;
//     return output;
// }
template <typename T, bool use_int8 = false>
at::Tensor _fused_gating_attention_fwd(at::Tensor &q_data,
                                       at::Tensor &m_data,
                                       at::Tensor &bias,
                                       at::Tensor &nonbatched_bias,
                                       at::Tensor &query_w,
                                       at::Tensor &key_w,
                                       at::Tensor &value_w,
                                       at::Tensor &gating_w,
                                       at::Tensor &gating_b,
                                       at::Tensor &output_w,
                                       at::Tensor &output_b,
                                       int key_dim,
                                       int value_dim,
                                       bool do_gating)
{
    TensorWrapper output_wrapper = _fused_gating_attention_fwd<T, use_int8>(&q_data,
                                                                            &m_data,
                                                                            &bias,
                                                                            &nonbatched_bias,
                                                                            &query_w,
                                                                            &key_w,
                                                                            &value_w,
                                                                            &gating_w,
                                                                            &gating_b,
                                                                            &output_w,
                                                                            &output_b,
                                                                            key_dim,
                                                                            value_dim,
                                                                            do_gating);
    return *output_wrapper.get();
}

// template<typename T>
// at::Tensor _fused_gating_attention_fwd(
//     at::Tensor& q_data,
//     at::Tensor& m_data,
//     at::Tensor& bias,
//     at::Tensor& nonbatched_bias,
//     at::Tensor& query_w,
//     at::Tensor& key_w,
//     at::Tensor& value_w,
//     at::Tensor& gating_w,
//     at::Tensor& gating_b,
//     at::Tensor& output_w,
//     at::Tensor& output_b,
//     int key_dim,
//     int value_dim,
//     bool do_gating
// ) {
//     int64_t B_t = q_data.size(0); // 779
//     int64_t Q_t = q_data.size(1); // 779
//     int64_t A_t = q_data.size(2); // 64
//     int64_t M_t = m_data.size(2);
//     int64_t H_t = query_w.size(2); // 4
//     int64_t C_t = query_w.size(1); // 16
//     int64_t V_t = gating_w.size(2); // 16
//     int64_t O_t = output_w.size(2); // 64
//     int64_t K_t = m_data.size(1); // 779

//     AT_ASSERTM(q_data.size(0) == B_t && q_data.size(1) == Q_t && q_data.size(2) == A_t, "shape of q_data in gating attention not match bqa");
//     AT_ASSERTM(query_w.size(0) == A_t && query_w.size(1) == H_t && query_w.size(2) == C_t, "shape of query_w in gating attention not match bqa");
//     AT_ASSERTM(m_data.size(0) == B_t && m_data.size(1) == K_t && m_data.size(2) == M_t, "shape of m_data in gating attention not match bqa");
//     AT_ASSERTM(key_w.size(0) == M_t && key_w.size(1) == H_t && key_w.size(2) == C_t, "shape of key_w in gating attention not match bqa");
//     AT_ASSERTM(value_w.size(0) == M_t && value_w.size(1) == H_t && value_w.size(2) == C_t, "shape of value_w in gating attention not match bqa");
//     AT_ASSERTM(
//         (bias.size(0) == B_t && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t)
//         || (bias.size(0) == 1 && bias.size(1) == 1 && bias.size(2) == 1 && bias.size(3) == K_t),
//         "shape of bias in gating attention not match bqa");
//     AT_ASSERTM(
//         (nonbatched_bias.size(0) == 0)
//         || (nonbatched_bias.size(0) == H_t && nonbatched_bias.size(1) == Q_t && nonbatched_bias.size(2) == K_t),
//         "shape of nonbatched_bias in gating attention not match bqa");
//     AT_ASSERTM(gating_w.size(0) == 0 || (gating_w.size(0) == A_t && gating_w.size(1) == H_t && gating_w.size(2) == V_t), "shape of gating_w in gating attention not match bqa");
//     AT_ASSERTM(gating_b.size(0) == 0 || ( gating_b.size(0) == H_t && gating_b.size(1) == V_t), "shape of gating_b in gating attention not match bqa");
//     AT_ASSERTM(output_w.size(0) == H_t && output_w.size(1) == C_t && output_w.size(2) == O_t, "shape of output_w in gating attention not match bqa");
//     AT_ASSERTM(output_b.size(0) == O_t, "shape of output_b in gating attention not match bqa");

//     fprintf(stderr, "gating attention argv: %ld %ld %ld %ld %ld %ld %ld %ld\n", B_t, Q_t, A_t, H_t, C_t, V_t, O_t, K_t);

//     q_data = (q_data).contiguous();
//     m_data = (m_data).contiguous();
//     bias = (bias).contiguous();
//     if (nonbatched_bias.size(0) > 0)
//     {
//         nonbatched_bias = (nonbatched_bias).contiguous();
//     }
//     query_w = (query_w).contiguous();
//     key_w = (key_w).contiguous();
//     value_w = (value_w).contiguous();
//     gating_w = (gating_w).contiguous();
//     gating_b = (gating_b).contiguous();
//     output_w = (output_w).contiguous();
//     output_b = (output_b).contiguous();

//     auto q_data_ptr = get_ptr<T>(q_data);
//     auto m_data_ptr = get_ptr<T>(m_data);
//     auto bias_ptr = get_ptr<float>(bias);
//     auto nonbatched_bias_ptr = nonbatched_bias.size(0) > 0 ?
//         get_ptr<float>(nonbatched_bias)
//         : nullptr;
//     auto query_w_ptr = get_ptr<T>(query_w);
//     auto key_w_ptr = get_ptr<T>(key_w);
//     auto value_w_ptr = get_ptr<T>(value_w);
//     auto gating_w_ptr = get_ptr<T>(gating_w);
//     auto gating_b_ptr = get_ptr<T>(gating_b);
//     auto output_w_ptr = get_ptr<T>(output_w);
//     auto output_b_ptr = get_ptr<T>(output_b);

//     // if (!do_gating)
//     // {
//     //     #define STR1(s) #s
//     //     #define STR2(s) STR1(s)
//     //     FILE* f;
//     //     #define DUMP(name, len) \
//     //     f = fopen( STR2(name)  ".bin", "wb"); \
//     //     fwrite(name ## _ptr, len, sizeof(* name ## _ptr), f); \
//     //     fclose(f);
//     //     DUMP(q_data, B_t*Q_t*A_t)
//     //     DUMP(m_data, B_t*Q_t*M_t)
//     //     DUMP(bias, K_t)
//     //     if(nonbatched_bias_ptr)
//     //         DUMP(nonbatched_bias, B_t*K_t)
//     //     DUMP(query_w, A_t*H_t*C_t)
//     //     DUMP(key_w, M_t*H_t*C_t)
//     //     DUMP(value_w, M_t*H_t*C_t)
//     //     DUMP(output_w, C_t*H_t*O_t)
//     //     DUMP(output_b, O_t)
//     // }

//     auto q = torch::empty({B_t,Q_t,H_t,C_t}, get_dtype<T>());
//     // auto q_ptr = new T[B_t*Q_t*H_t*C_t];
//     auto q_ptr = get_ptr<T>(q);
//     auto v = torch::empty({B_t,K_t,H_t,C_t}, get_dtype<T>());
//     // auto v_ptr = new T[B_t*K_t*H_t*C_t];
//     auto v_ptr = get_ptr<T>(v);
//     auto k = torch::empty({B_t,K_t,H_t,C_t}, get_dtype<T>());
//     // auto k_ptr = new T[B_t*K_t*H_t*C_t];
//     auto k_ptr = get_ptr<T>(k);
//     int omp_threads = omp_get_max_threads();

//     // auto weighted_avg = torch::empty({B_t,Q_t,H_t,C_t}, get_dtype<T>());
//     // auto weighted_avg_ptr = get_ptr<T>(weighted_avg);

//     BlasSetNumThreads(1);
//     auto start = std::chrono::high_resolution_clock::now();
//     int64_t BLOCK_BQ = 64;
//     torch::Tensor output = torch::empty({B_t,Q_t,O_t},get_dtype<T>());
//     auto output_ptr = get_ptr<T>(output);

//     #pragma omp parallel for
//     for (int64_t i = 0; i < B_t*Q_t; ++i)
//     {
//         memcpy(output_ptr + i*O_t, output_b_ptr, sizeof(T)*O_t);
//     }
//     #pragma omp parallel for collapse(2)
//     for (int64_t b = 0; b < B_t; ++b)
//     {
//         for (int64_t h = 0; h < H_t; ++h)
//         {
//             T q_stack[Q_t*C_t];
//             T k_stack[K_t*C_t];
//             T v_stack[K_t*C_t];
//             T* q_ptr = q_stack;
//             T* k_ptr = k_stack;
//             T* v_ptr = v_stack;
//             int64_t BLOCK_Q = 64;
//             int64_t BLOCK_K = 64;
//             if (Q_t == K_t)
//             {
//                 for (int64_t q = 0; q < Q_t; q += BLOCK_Q)
//                 {
//                     int64_t in_block_q = std::min(BLOCK_Q, Q_t-q);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, C_t, A_t, (T)(1./sqrt(key_dim)),
//                         q_data_ptr + b * Q_t * A_t + q * A_t, A_t, query_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, q_ptr + q * C_t, C_t);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, C_t, A_t, (T)(1.),
//                         m_data_ptr + b * Q_t * A_t + q * A_t, A_t, key_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, k_ptr + q * C_t, C_t);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, C_t, A_t, (T)(1.),
//                         m_data_ptr + b * Q_t * A_t + q * A_t, A_t, value_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, v_ptr + q * C_t, C_t);
//                 }
//             }
//             else
//             {
//                 for (int64_t q = 0; q < Q_t; q += BLOCK_Q)
//                 {
//                     int64_t in_block_q = std::min(BLOCK_Q, Q_t-q);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, C_t, A_t, (T)(1./sqrt(key_dim)),
//                         q_data_ptr + b * Q_t * A_t + q * A_t, A_t, query_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, q_ptr + q * C_t, C_t);
//                 }

//                 for (int64_t k = 0; k < K_t; k += BLOCK_k)
//                 {
//                     int64_t in_block_k = std::min(BLOCK_K, K_t-k);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_k, C_t, A_t, (T)(1.),
//                         m_data_ptr + b * K_t * A_t + k * A_t, A_t, key_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, k_ptr + k * C_t, C_t);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_k, C_t, A_t, (T)(1.),
//                         m_data_ptr + b * K_t * A_t + k * A_t, A_t, value_w_ptr + h * A_t * C_t,
//                         C_t, (T)0, v_ptr + k * C_t, C_t);
//                 }

//             }

//             constexpr int64_t BLOCK_Q = 64;
//             constexpr int64_t BLOCK_K = 64;
//             for(int q = 0; q < Q_t; q += BLOCK_Q)
//             {
//                 int in_block_q = std::min(BLOCK_Q, Q_t-q);

//                 float tmp_logits_fp32[BLOCK_Q*K_t];
//                 float* tmp_logits_fp32_ptr = (float*)tmp_logits_fp32;
//                 float logits_fp32[BLOCK_Q*K_t];
//                 float* logits_ptr = logits_fp32;

//                 if (bias.size(0) == B_t)
//                 {

//                     for (int u = 0; u < in_block_q; ++u)
//                     {
//                         memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr + b*K_t, sizeof(*bias_ptr)*K_t);
//                     }
//                     CHECK_FP(bias_ptr + b * K_t, K_t);
//                 }
//                 else
//                 {
//                     for (int u = 0; u < in_block_q; ++u)
//                     {
//                         memcpy(tmp_logits_fp32_ptr + (u)*K_t, bias_ptr, sizeof(*bias_ptr)*K_t);
//                     }
//                     CHECK_FP(bias_ptr, K_t);
//                 }

//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 gemm32(CblasRowMajor, CblasNoTrans, CblasTrans,
//                             in_block_q, K_t, C_t, (T)1.,
//                             &q_ptr[ q * C_t], C_t,
//                             k_ptr, C_t ,
//                             (T)1.,
//                             &tmp_logits_fp32_ptr[0], K_t);
//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 if(nonbatched_bias_ptr)
//                 {
//                     for (int64_t u = 0; u < in_block_q*K_t; ++u)
//                     {
//                         tmp_logits_fp32_ptr[u] += nonbatched_bias_ptr[h*Q_t*K_t+q*K_t+u];
//                     }
//                 }
//                 CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                 if constexpr (std::is_same_v<T,__fp16>)
//                 {
//                     sve_softmax_16(in_block_q, K_t, tmp_logits_fp32_ptr, logits_ptr + q*K_t);
//                     CHECK_FP(logits_ptr + q*K_t, in_block_q * K_t);
//                 }
//                 else if constexpr (std::is_same_v<T, float>)
//                 {
//                     sve_softmax(in_block_q, K_t, tmp_logits_fp32_ptr);
//                     CHECK_FP(tmp_logits_fp32_ptr, in_block_q * K_t);
//                     memcpy(logits_ptr + q*K_t, tmp_logits_fp32_ptr, sizeof(float)*in_block_q*K_t);
//                 }
//                 else
//                 {
//                     fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
//                     throw nullptr;
//                 }
//                 T weighted_avg[BLOCK_Q*C_t];
//                 // auto weighted_avg_ptr = get_ptr<T>(weighted_avg);
//                 T* weighted_avg_ptr = weighted_avg;
//                 gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
//                             in_block_q, C_t, K_t, (T)1.,
//                             logits_ptr, K_t,
//                             v_ptr, C_t ,
//                             (T)0.,
//                             &weighted_avg_ptr, C_t);
//                 if (do_gating)
//                 {
//                     T gate_values[BLOCK_Q*V_t];
//                     T* gate_values_ptr = gate_values;
//                     memcpy(gate_values, gating_b_ptr+h*V_t, sizeof(T)*V_t);
//                     gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, V_t, A_t, (T)1.,
//                         q_data_ptr + b * Q_t * A_t + q * A_t, A_t, gating_w_ptr + h * A_t*V_t,
//                         V_t, (T)1., gate_values_ptr + b *V_t, V_t);
//                     for (int64_t qv = 0; qv < in_block_q*V_t; ++qv)
//                     {
//                         gate_values_ptr[qv] = (T)(1/(1+exp((float)-gate_values_ptr[qv])));
//                         weighted_avg_ptr[qv] *= gate_values_ptr[qv];
//                     }

//                 }

//                 gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, in_block_q, O_t, C_t, (T)1.,
//                     weighted_avg_ptr, C_t, output_w_ptr + h * C_t*O_t ,
//                     O_t, (T)1., output_ptr+b * Q_t*O_t + q * O_t, O_t);
//             }
//         }
//     }
//     CHECK_FP(value_w_ptr, M_t*H_t*C_t);
//     CHECK_FP(q_ptr, B_t*Q_t*H_t*C_t);
//     CHECK_FP(k_ptr, B_t*K_t*H_t*C_t);
//     CHECK_FP(v_ptr, B_t*K_t*H_t*C_t);

//     // #pragma omp parallel sections
//     // {
//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*Q_t, H_t*C_t, A_t, (T)(1./sqrt(key_dim)),
//     //             q_data_ptr, A_t, query_w_ptr,
//     //             H_t*C_t, (T)0, q_ptr, H_t*C_t);
//     //     }

//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t, A_t, (T)1.,
//     //             m_data_ptr, A_t, key_w_ptr,
//     //             H_t*C_t, (T)0, k_ptr, H_t*C_t);
//     //     }

//     //     #pragma omp section
//     //     {
//     //         gemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, B_t*K_t, H_t*C_t, A_t, (T)1.,
//     //             m_data_ptr, A_t, value_w_ptr,
//     //             H_t*C_t, (T)0, v_ptr, H_t*C_t);
//     //     }
//     // }
//     // fprintf(stderr, "[INFO] pass sigmoid: %lf\n", elapsed.count());
//     // auto weighted_avg_ptr = new T[B_t*Q_t*H_t*C_t];

//     // delete [] q_ptr;
//     // delete [] k_ptr;
//     // delete [] v_ptr;
//     // delete [] logits_ptr;
//     // delete [] weighted_avg_ptr;
//     return output;
// }
at::Tensor fused_gating_attention_fwd(at::Tensor &q_data,
                                      at::Tensor &m_data,
                                      at::Tensor &bias,
                                      at::Tensor &nonbatched_bias,
                                      at::Tensor &query_w,
                                      at::Tensor &key_w,
                                      at::Tensor &value_w,
                                      at::Tensor &gating_w,
                                      at::Tensor &gating_b,
                                      at::Tensor &output_w,
                                      at::Tensor &output_b,
                                      int key_dim,
                                      int value_dim,
                                      bool do_gating,
                                      bool use_int8 = false)
{
    if (q_data.dtype() == torch::kBFloat16)
    {
        return _fused_gating_attention_fwd<__bf16>(q_data,
                                                   m_data,
                                                   bias,
                                                   nonbatched_bias,
                                                   query_w,
                                                   key_w,
                                                   value_w,
                                                   gating_w,
                                                   gating_b,
                                                   output_w,
                                                   output_b,
                                                   key_dim,
                                                   value_dim,
                                                   do_gating);
    }
    else if (q_data.dtype() == torch::kFloat32)
    {
        return _fused_gating_attention_fwd<float>(q_data,
                                                  m_data,
                                                  bias,
                                                  nonbatched_bias,
                                                  query_w,
                                                  key_w,
                                                  value_w,
                                                  gating_w,
                                                  gating_b,
                                                  output_w,
                                                  output_b,
                                                  key_dim,
                                                  value_dim,
                                                  do_gating);
    }
    else if (q_data.dtype() == torch::kFloat16 && !use_int8)
    {
        return _fused_gating_attention_fwd<__fp16>(q_data,
                                                   m_data,
                                                   bias,
                                                   nonbatched_bias,
                                                   query_w,
                                                   key_w,
                                                   value_w,
                                                   gating_w,
                                                   gating_b,
                                                   output_w,
                                                   output_b,
                                                   key_dim,
                                                   value_dim,
                                                   do_gating);
    }
    else if (q_data.dtype() == torch::kFloat16 && use_int8)
    {
        return _fused_gating_attention_fwd<__fp16, true>(q_data,
                                                         m_data,
                                                         bias,
                                                         nonbatched_bias,
                                                         query_w,
                                                         key_w,
                                                         value_w,
                                                         gating_w,
                                                         gating_b,
                                                         output_w,
                                                         output_b,
                                                         key_dim,
                                                         value_dim,
                                                         do_gating);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

// mode 0: outgoing, 'ikc,jkc->ijc'
// mode 1: incoming, 'kjc,kic->ijc'
template <typename T>
at::Tensor _triangle_multiplication_bmm(at::Tensor &a, at::Tensor &b, int mode)
{
    a = a.contiguous();
    b = b.contiguous();
    int64_t C_t = a.size(2);
    auto c = mode == 0 ? torch::empty({a.size(0), b.size(0), C_t}, get_dtype<T>())
                       : torch::empty({b.size(1), a.size(1), C_t}, get_dtype<T>());
    auto a_ptr = get_ptr<T>(a);
    auto b_ptr = get_ptr<T>(b);
    auto c_ptr = get_ptr<T>(c);
    if (mode == 0)
    {
        int64_t I_t = a.size(0);
        int64_t K_t = a.size(1);
        int64_t J_t = b.size(0);

#pragma omp parallel for
        for (int i = 0; i < C_t; ++i)
        {
            auto tmp_a = new T[I_t * K_t];
            auto tmp_b = new T[K_t * J_t];
            auto tmp_c = new T[I_t * J_t];
            for (int u = 0; u < I_t; ++u)
            {
                for (int v = 0; v < K_t; ++v)
                {
                    tmp_a[u * K_t + v] = a_ptr[u * K_t * C_t + v * C_t + i];
                }
            }

            for (int u = 0; u < J_t; ++u)
            {
                for (int v = 0; v < K_t; ++v)
                {
                    tmp_b[u * K_t + v] = b_ptr[u * K_t * C_t + v * C_t + i];
                }
            }

            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasTrans,
                 I_t,
                 J_t,
                 K_t,
                 (T)1.,
                 tmp_a,
                 K_t,
                 tmp_b,
                 K_t,
                 (T)0.,
                 tmp_c,
                 J_t);

            for (int u = 0; u < I_t; ++u)
            {
                for (int v = 0; v < J_t; ++v)
                {
                    c_ptr[u * J_t * C_t + v * C_t + i] = tmp_c[u * J_t + v];
                }
            }
            delete[] tmp_a;
            delete[] tmp_b;
            delete[] tmp_c;
        }
    }
    else
    {
        int64_t I_t = b.size(1);
        int64_t K_t = a.size(0);
        int64_t J_t = a.size(1);

#pragma omp parallel for
        for (int i = 0; i < C_t; ++i)
        {
            auto tmp_a = new T[K_t * J_t];
            auto tmp_b = new T[K_t * I_t];
            auto tmp_c = new T[I_t * J_t];
            for (int u = 0; u < K_t; ++u)
            {
                for (int v = 0; v < J_t; ++v)
                {
                    tmp_a[u * J_t + v] = a_ptr[u * J_t * C_t + v * C_t + i];
                }
            }

            for (int u = 0; u < K_t; ++u)
            {
                for (int v = 0; v < I_t; ++v)
                {
                    tmp_b[u * I_t + v] = b_ptr[u * I_t * C_t + v * C_t + i];
                }
            }

            gemm(CblasRowMajor,
                 CblasTrans,
                 CblasNoTrans,
                 I_t,
                 J_t,
                 K_t,
                 (T)1.,
                 tmp_b,
                 I_t,
                 tmp_a,
                 J_t,
                 (T)0.,
                 tmp_c,
                 J_t);

            for (int u = 0; u < I_t; ++u)
            {
                for (int v = 0; v < J_t; ++v)
                {
                    c_ptr[u * J_t * C_t + v * C_t + i] = tmp_c[u * J_t + v];
                }
            }

            delete[] tmp_a;
            delete[] tmp_b;
            delete[] tmp_c;
        }
    }
    return c;
}
at::Tensor triangle_multiplication_bmm(at::Tensor &a, at::Tensor &b, int mode)
{
    if (a.dtype() == torch::kBFloat16)
    {
        return _triangle_multiplication_bmm<__bf16>(a, b, mode);
    }
    else if (a.dtype() == torch::kFloat32)
    {
        return _triangle_multiplication_bmm<float>(a, b, mode);
    }
    else if (a.dtype() == torch::kFloat16)
    {
        return _triangle_multiplication_bmm<__fp16>(a, b, mode);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

at::Tensor outer_product_mean_act(at::Tensor &left_act,  // [a,b,c]
                                  at::Tensor &right_act, // [a,d,e]
                                  at::Tensor &mask,      // [a, b, 1]
                                  at::Tensor &mask1,     // [c, d, 1]
                                  at::Tensor &output_w,  // [c,e,f]
                                  at::Tensor &output_b,  // [f]
                                  bool is_distributed)
{
    if (left_act.dtype() == torch::kBFloat16)
    {
        auto res =
            _outer_product_mean_act<__bf16>(&left_act, &right_act, &mask, &mask1, &output_w, &output_b, is_distributed);
        return *res.get();
    }
    else if (left_act.dtype() == torch::kFloat32)
    {
        auto res =
            _outer_product_mean_act<float>(&left_act, &right_act, &mask, &mask1, &output_w, &output_b, is_distributed);
        return *res.get();
    }
    else if (left_act.dtype() == torch::kFloat16)
    {
        if (mask.dtype() == torch::kFloat16)
        {
            auto res = _outer_product_mean_act<__fp16>(
                &left_act, &right_act, &mask, &mask1, &output_w, &output_b, is_distributed);
            return *res.get();
        }
        else if (mask.dtype() == torch::kFloat32)
        {
            auto res = _outer_product_mean_act<__fp16, float>(
                &left_act, &right_act, &mask, &mask1, &output_w, &output_b, is_distributed);
            return *res.get();
        }
        else
        {
            fprintf(stderr, "%s:%d unsupported output_w type\n", __FILE__, __LINE__);
            throw nullptr;
        }
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

at::Tensor bmm(at::Tensor &a, at::Tensor &b, bool transpose, bool use_int8)
{
    if (a.dtype() == torch::kBFloat16)
    {
        auto res = _bmm<__bf16>(TensorWrapper(&a), TensorWrapper(&b), transpose);
        return *res.get();
    }
    else if (a.dtype() == torch::kFloat32)
    {
        auto res = _bmm<float>(TensorWrapper(&a), TensorWrapper(&b), transpose);
        return *res.get();
    }
    else if (a.dtype() == torch::kFloat16)
    {
        if (use_int8)
        {
            auto res = _bmm<__fp16, true>(TensorWrapper(&a), TensorWrapper(&b), transpose);
            return *res.get();
        }
        else
        {
            auto res = _bmm<__fp16>(TensorWrapper(&a), TensorWrapper(&b), transpose);
            return *res.get();
        }
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T>
at::Tensor _global_attention(at::Tensor &q_data,
                             at::Tensor &q_avg,
                             at::Tensor &query_w,
                             at::Tensor &key_w,
                             at::Tensor &value_w,
                             at::Tensor &m_data,
                             at::Tensor &q_mask,
                             at::Tensor &gating_w,
                             at::Tensor &gating_b,
                             at::Tensor &output_w,
                             at::Tensor &output_b,
                             float key_dim,
                             bool c_gating)
{
    q_avg = q_avg.contiguous();
    query_w = query_w.contiguous();
    key_w = key_w.contiguous();
    value_w = value_w.contiguous();
    m_data = m_data.contiguous();
    q_mask = q_mask.contiguous();
    gating_w = gating_w.contiguous();
    gating_b = gating_b.contiguous();
    output_w = output_w.contiguous();
    output_b = output_b.contiguous();

    auto q_data_ptr = get_ptr<T>(q_data);
    auto q_avg_ptr = get_ptr<T>(q_avg);
    auto query_w_ptr = get_ptr<T>(query_w);
    auto key_w_ptr = get_ptr<T>(key_w);
    auto value_w_ptr = get_ptr<T>(value_w);
    auto m_data_ptr = get_ptr<T>(m_data);
    auto q_mask_ptr = get_ptr<T>(q_mask);
    auto gating_w_ptr = get_ptr<T>(gating_w);
    auto gating_b_ptr = get_ptr<T>(gating_b);
    auto output_w_ptr = get_ptr<T>(output_w);
    auto output_b_ptr = get_ptr<T>(output_b);

    int64_t B_t = q_avg.size(0);    // 779
    int64_t A_t = q_avg.size(1);    // 64
    int64_t H_t = query_w.size(1);  // 8
    int64_t C_t = query_w.size(2);  // 8
    int64_t K_t = m_data.size(1);   //5120
    int64_t V_t = gating_w.size(2); // 8
    int64_t O_t = output_w.size(2); // 64
    int64_t Q_t = q_data.size(1);   // 5120

    auto q = torch::empty({B_t, H_t, C_t}, get_dtype<T>());
    auto k = torch::empty({B_t, K_t, C_t}, get_dtype<T>());
    auto v = torch::empty({B_t, K_t, C_t}, get_dtype<T>());

    auto q_ptr = get_ptr<T>(q);
    auto k_ptr = get_ptr<T>(k);
    auto v_ptr = get_ptr<T>(v);

    TIMER_SETUP()
    TIMER_ST()
#pragma omp parallel sections
    {
#pragma omp section
        {
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 B_t,
                 H_t * C_t,
                 A_t,
                 (T)(1. / sqrt(key_dim)),
                 q_avg_ptr,
                 A_t,
                 query_w_ptr,
                 H_t * C_t,
                 (T)0,
                 q_ptr,
                 H_t * C_t);
        }

#pragma omp section
        {
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 B_t * K_t,
                 C_t,
                 A_t,
                 (T)1.,
                 m_data_ptr,
                 A_t,
                 key_w_ptr,
                 C_t,
                 (T)0,
                 k_ptr,
                 C_t);
        }

#pragma omp section
        {
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 B_t * K_t,
                 C_t,
                 A_t,
                 (T)1.,
                 m_data_ptr,
                 A_t,
                 value_w_ptr,
                 C_t,
                 (T)0,
                 v_ptr,
                 C_t);
        }
    }
    TIMER_ED()
    TIMER_LOG("qkv")

    CHECK_FP(q_ptr, H_t * C_t * B_t);
    CHECK_FP(k_ptr, B_t * K_t * C_t);
    CHECK_FP(v_ptr, B_t * K_t * C_t);

    TIMER_ST()
    // auto logits = torch::empty({B_t, H_t, K_t}, get_dtype<float>());
    // auto logits_ptr = get_ptr<float>(logits);
    auto weighted_avg = torch::empty({B_t, H_t, C_t}, get_dtype<T>());
    auto weighted_avg_ptr = get_ptr<T>(weighted_avg);

#pragma omp parallel for
    for (int i = 0; i < B_t; ++i)
    {
        float logits[H_t * K_t];
        auto logits_ptr = logits;
        for (int j = 0; j < H_t; ++j)
        {
            for (int k = 0; k < K_t; ++k)
            {
                logits_ptr[j * K_t + k] = (q_mask_ptr[i * K_t + k] - 1) * 1e9;
            }
        }
        sgemm(CblasRowMajor,
              CblasNoTrans,
              CblasTrans,
              H_t,
              K_t,
              C_t,
              1.,
              q_ptr + i * H_t * C_t,
              C_t,
              k_ptr + i * K_t * C_t,
              C_t,
              1.,
              logits_ptr,
              K_t);
        if constexpr (std::is_same_v<T, float>)
        {
            sve_softmax(H_t, K_t, logits_ptr);
        }
        else if constexpr (std::is_same_v<__fp16, T>)
        {
            sve_softmax_16(H_t, K_t, logits_ptr, (__fp16 *)logits_ptr);
        }
        else
        {
            fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
            throw nullptr;
        }
        T *weights_ptr = (T *)logits_ptr;
        gemm(CblasRowMajor,
             CblasNoTrans,
             CblasNoTrans,
             H_t,
             C_t,
             K_t,
             (T)1.,
             weights_ptr,
             K_t,
             v_ptr + i * K_t * C_t,
             C_t,
             (T)0,
             weighted_avg_ptr + i * H_t * C_t,
             C_t

        );
    }
    TIMER_ED()
    TIMER_LOG("logits")
    // CHECK_FP(logits_ptr, B_t * K_t * H_t);

    //     TIMER_ST()
    // #pragma omp parallel for
    //     for (int i = 0; i < B_t; ++i)
    //     {
    //     }
    //     TIMER_ED()
    //     TIMER_LOG("logits")
    //     CHECK_FP(logits_ptr, B_t * K_t * H_t);

    //     TIMER_ST()
    //     if constexpr (std::is_same_v<T, float>)
    //     {
    // #pragma omp parallel for
    //         for (int i = 0; i < B_t; ++i)
    //         {
    //             sve_softmax(H_t, K_t, logits_ptr + i * H_t * K_t);
    //         }
    //     }
    //     else if (std::is_same_v<T, __fp16>)
    //     {
    //         // softmax(B_t*H_t, K_t, logits_ptr);
    //         sve_softmax_16(B_t * H_t, K_t, logits_ptr, (__fp16 *)logits_ptr);
    //     }
    //     else
    //     {
    //         fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
    //         throw nullptr;
    //     }
    //     TIMER_ED()
    //     TIMER_LOG("softmax")
    // T *weights_ptr = (T *)logits_ptr;
    // CHECK_FP(weights_ptr, B_t * K_t * H_t);

    //     TIMER_ST()
    // #pragma omp parallel for
    //     for (int i = 0; i < B_t; ++i)
    //     {
    //     }
    //     TIMER_ED()
    //     TIMER_LOG("weighted_avg")

    auto output =
        c_gating ? torch::empty({B_t, Q_t, O_t}, get_dtype<T>()) : torch::empty({B_t, Q_t, O_t, 1}, get_dtype<T>());
    auto output_ptr = get_ptr<T>(output);

    auto gate_values = torch::empty({0}, get_dtype<T>());
    auto gate_values_ptr = get_ptr<T>(gate_values);
    T *real_weight_ptr = weighted_avg_ptr;

    if (c_gating)
    {
        TIMER_ST()
        gate_values = torch::empty({B_t, Q_t, H_t, V_t}, get_dtype<T>());
        gate_values_ptr = get_ptr<T>(gate_values);

#pragma omp parallel for
        for (int64_t i = 0; i < B_t * Q_t; ++i)
        {
            memcpy(gate_values_ptr + i * H_t * V_t, gating_b_ptr, sizeof(T) * H_t * V_t);
        }
        TIMER_ED()
        TIMER_LOG("gating bias")
        TIMER_ST()
        int64_t _K = gating_w.size(0);
        int64_t BLOCK_BQ = 64;
#pragma omp parallel for
        for (int64_t i = 0; i < B_t * Q_t; i += BLOCK_BQ)
        {
            int64_t in_block_bq = std::min(BLOCK_BQ, B_t * Q_t - i);
            gemm(CblasRowMajor,
                 CblasNoTrans,
                 CblasNoTrans,
                 in_block_bq,
                 H_t * V_t,
                 _K,
                 (T)1.,
                 q_data_ptr + i * _K,
                 _K,
                 gating_w_ptr,
                 H_t * V_t,
                 (T)1.,
                 gate_values_ptr + i * H_t * V_t,
                 H_t * V_t);
        }
        // gemm(CblasRowMajor,
        //      CblasNoTrans,
        //      CblasNoTrans,
        //      B_t * Q_t,
        //      H_t * V_t,
        //      _K,
        //      (T)1.,
        //      q_data_ptr,
        //      _K,
        //      gating_w_ptr,
        //      H_t * V_t,
        //      (T)1.,
        //      gate_values_ptr,
        //      H_t * V_t);

        TIMER_ED()
        TIMER_LOG("gating gemm")
        TIMER_ST()

        // sigmoid
        sigmoid(gate_values_ptr, B_t * Q_t * H_t * V_t);
        // #pragma omp parallel for
        //         for (int64_t i = 0; i < B_t * Q_t * H_t * V_t; ++i)
        //         {
        //             gate_values_ptr[i] = (T)(1 / (1 + expf((float)-gate_values_ptr[i])));
        //         }
        TIMER_ED()
        TIMER_LOG("gating sigmoid")
        TIMER_ST()

#pragma omp parallel for
        for (int64_t i = 0; i < B_t; ++i)
        {
            for (int j = 0; j < Q_t; ++j)
            {
                for (int64_t u = 0; u < H_t * V_t; ++u)
                {
                    gate_values_ptr[i * Q_t * H_t * V_t + j * H_t * V_t + u] *= weighted_avg_ptr[i * H_t * V_t + u];
                }
            }
        }
        real_weight_ptr = gate_values_ptr;
        TIMER_ED()
        TIMER_LOG("gating weight")
    }

    TIMER_ST()
#pragma omp parallel for
    for (int64_t i = 0; i < B_t * Q_t; ++i)
    {
        memcpy(output_ptr + i * O_t, output_b_ptr, sizeof(T) * O_t);
    }

#pragma omp parallel for
    for (int i = 0; i < B_t; ++i)
    {
        gemm(CblasRowMajor,
             CblasNoTrans,
             CblasNoTrans,
             Q_t,
             O_t,
             H_t * C_t,
             (T)1.,
             real_weight_ptr + i * Q_t * H_t * C_t,
             H_t * C_t,
             output_w_ptr,
             O_t,
             (T)1.,
             output_ptr + i * Q_t * O_t,
             O_t);
    }

    TIMER_ED()
    TIMER_LOG("output")

    return output;
}
at::Tensor global_attention(at::Tensor &q_data,
                            at::Tensor &q_avg,
                            at::Tensor &query_w,
                            at::Tensor &key_w,
                            at::Tensor &value_w,
                            at::Tensor &m_data,
                            at::Tensor &q_mask,
                            at::Tensor &gating_w,
                            at::Tensor &gating_b,
                            at::Tensor &output_w,
                            at::Tensor &output_b,
                            float key_dim,
                            bool c_gating)
{
    if (q_data.dtype() == torch::kBFloat16)
    {
        return _global_attention<__bf16>(q_data,
                                         q_avg,
                                         query_w,
                                         key_w,
                                         value_w,
                                         m_data,
                                         q_mask,
                                         gating_w,
                                         gating_b,
                                         output_w,
                                         output_b,
                                         key_dim,
                                         c_gating);
    }
    else if (q_data.dtype() == torch::kFloat32)
    {
        return _global_attention<float>(q_data,
                                        q_avg,
                                        query_w,
                                        key_w,
                                        value_w,
                                        m_data,
                                        q_mask,
                                        gating_w,
                                        gating_b,
                                        output_w,
                                        output_b,
                                        key_dim,
                                        c_gating);
    }
    else if (q_data.dtype() == torch::kFloat16)
    {
        return _global_attention<__fp16>(q_data,
                                         q_avg,
                                         query_w,
                                         key_w,
                                         value_w,
                                         m_data,
                                         q_mask,
                                         gating_w,
                                         gating_b,
                                         output_w,
                                         output_b,
                                         key_dim,
                                         c_gating);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T, bool use_int8 = false>
at::Tensor _linear(at::Tensor &input, at::Tensor &weight, at::Tensor &bias)
{
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    std::vector<long int> output_shape;
    int64_t M = 1;
    for (int i = 0; i < input.dim() - 1; ++i)
    {
        M *= input.size(i);
        output_shape.push_back(input.size(i));
    }
    output_shape.push_back(weight.size(0));
    int N = weight.size(0);
    int K = weight.size(1);

    torch::IntArrayRef sizesRef(output_shape);
    auto output = torch::empty(sizesRef, get_dtype<T>());

    auto input_ptr = get_ptr<T>(input);
    auto weight_ptr = get_ptr<T>(weight);
    auto bias_ptr = get_ptr<T>(bias);
    auto output_ptr = get_ptr<T>(output);

    TIMER_SETUP()
    TIMER_ST()
#pragma omp parallel for
    for (int i = 0; i < M; ++i)
    {
        memcpy(output_ptr + i * N, bias_ptr, N * sizeof(T));
        // for (int j = 0; j < N; ++j)
        // {
        //     output_ptr[i*N+j] = bias_ptr[j];
        // }
    }
    TIMER_ED()
    TIMER_LOG("linear bias")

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
                 real_M,
                 N,
                 K,
                 (T)1.,
                 input_ptr + i * M_block * K,
                 K,
                 weight_ptr,
                 K,
                 (T)1.,
                 output_ptr + i * M_block * N,
                 N);
        }
    }

    TIMER_ED()
    TIMER_LOG("linear gemm")

    return output;
}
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

template <>
at::Tensor _linear<__fp16, true>(at::Tensor &input, at::Tensor &weight, at::Tensor &bias)
{
    fprintf(stderr, "using _linear<__fp16, true>\n");
    using T = __fp16;
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();

    std::vector<long int> output_shape;
    int64_t M = 1;
    for (int i = 0; i < input.dim() - 1; ++i)
    {
        M *= input.size(i);
        output_shape.push_back(input.size(i));
    }
    output_shape.push_back(weight.size(0));
    int N = weight.size(0);
    int K = weight.size(1);

    torch::IntArrayRef sizesRef(output_shape);
    auto output = torch::empty(sizesRef, get_dtype<T>());

    auto input_ptr = get_ptr<T>(input);
    auto weight_ptr = get_ptr<T>(weight);
    auto bias_ptr = get_ptr<T>(bias);
    auto output_ptr = get_ptr<T>(output);

    TIMER_SETUP()
    TIMER_ST()
#pragma omp parallel for
    for (int i = 0; i < M; ++i)
    {
        memcpy(output_ptr + i * N, bias_ptr, N * sizeof(T));
        // for (int j = 0; j < N; ++j)
        // {
        //     output_ptr[i*N+j] = bias_ptr[j];
        // }
    }
    TIMER_ED()
    TIMER_LOG("linear bias")

    TIMER_ST()
    int threads = omp_get_max_threads();
    int64_t M_block = (M + threads - 1) / threads;

    // auto *b_i8_ptr = new int8_t[N * K];
    auto *b_i8_pack_ptr = new int8_t[round_up(N, SVL_sx2) * round_up(K, 4)];
    // float32_t scaleB = quantize_per_tensor_fp16_to_int8(weight_ptr, N, K, K, K, b_i8_ptr);
    // pack_to_sme(b_i8_ptr, b_i8_pack_ptr, N, K, 2, 2, SVL_s, 4, K, false);
    float32_t scaleB = pack_to_sme<__fp16, int8_t, true>(weight_ptr, b_i8_pack_ptr, N, K, 2, 2, SVL_s, 4, K, false);

#pragma omp parallel for
    for (int i = 0; i < threads; ++i)
    {
        int64_t real_M = std::min(M - i * M_block, M_block);
        omp_set_num_threads(1);
        if (real_M > 0)
        {
            // TODO: pack weight once
            // auto *a_i8_ptr = new int8_t[real_M * K];
            // int8_t a_i8_pack_ptr[round_up(real_M, SVL_sx2) * round_up(K, 4)];
            auto *a_i8_pack_ptr = new int8_t[round_up(real_M, SVL_sx2) * round_up(K, 4)];
            // float32_t scaleA = quantize_per_tensor_fp16_to_int8(input_ptr + i * M_block * K, real_M, K, K, K, a_i8_ptr);

            float32_t scaleA = pack_to_sme<__fp16, int8_t, true>(
                input_ptr + i * M_block * K, a_i8_pack_ptr, real_M, K, 2, 2, SVL_s, 4, K, false);
            // pack_to_sme(a_i8_ptr, a_i8_pack_ptr, real_M, K, 2, 2, SVL_s, 4, K, false);
            float32_t scale = scaleA * scaleB;
            gemm_sme<2, 2, ROW_MAJOR, int8_t, T, ElementWiseMul<true>>(real_M,
                                                                       N,
                                                                       K,
                                                                       (T)(1.),
                                                                       a_i8_pack_ptr,
                                                                       -1,
                                                                       b_i8_pack_ptr,
                                                                       -1,
                                                                       (T)1.,
                                                                       output_ptr + i * M_block * N,
                                                                       N,
                                                                       &scale);
            // delete[] a_i8_ptr;
            delete[] a_i8_pack_ptr;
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
    // delete[] b_i8_ptr;
    delete[] b_i8_pack_ptr;
    TIMER_ED()
    TIMER_LOG("linear gemm")

    return output;
}

at::Tensor linear(at::Tensor &input, at::Tensor &weight, at::Tensor &bias, bool use_int8 = false)
{
    if (input.dtype() == torch::kBFloat16)
    {
        return _linear<__bf16>(input, weight, bias);
    }
    else if (input.dtype() == torch::kFloat32)
    {
        return _linear<float>(input, weight, bias);
    }
    else if (input.dtype() == torch::kFloat16)
    {
        if (use_int8)
        {
            return _linear<__fp16, true>(input, weight, bias);
        }
        else
        {
            return _linear<__fp16, false>(input, weight, bias);
        }
        // return _linear<__fp16, false>(input, weight, bias);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

// ki,jk->ij
template <typename T>
at::Tensor _matmul_tt(at::Tensor &A, at::Tensor &B)
{
    A = A.contiguous();
    B = B.contiguous();
    int64_t M = A.size(1);
    int64_t K = A.size(0);
    int64_t N = B.size(0);
    auto A_ptr = get_ptr<T>(A);
    auto B_ptr = get_ptr<T>(B);

    auto C = torch::empty({M, N}, get_dtype<T>());
    auto C_ptr = get_ptr<T>(C);

    gemm(CblasRowMajor, CblasTrans, CblasTrans, M, N, K, (T)1., A_ptr, M, B_ptr, K, (T)0, C_ptr, N);
    return C;
}

at::Tensor matmul_tt(at::Tensor &A, at::Tensor &B)
{
    if (A.dtype() == torch::kBFloat16)
    {
        return _matmul_tt<__bf16>(A, B);
    }
    else if (A.dtype() == torch::kFloat32)
    {
        return _matmul_tt<float>(A, B);
    }
    else if (A.dtype() == torch::kFloat16)
    {
        return _matmul_tt<__fp16>(A, B);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T>
at::Tensor _all_gather(at::Tensor &A)
{
    fprintf(stderr, "A size: %ld\n", A.numel());
    int num_procs = atoi(safe_getenv("WORLD_SIZE", "1"));
    // MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    A = A.contiguous();

    std::vector<long int> output_shape;
    output_shape.push_back(num_procs);
    fprintf(stderr, "num_procs: %d\n", num_procs);
    size_t send_len = sizeof(T);
    for (int i = 0; i < A.dim(); ++i)
    {
        output_shape.push_back(A.size(i));
        send_len *= A.size(i);
    }
    torch::IntArrayRef sizesRef(output_shape);
    auto res = torch::empty(output_shape, A.dtype());
    fprintf(stderr, "res size: %ld, send_len: %ld\n", res.numel(), send_len);
    char *send_buf = (char *)get_ptr<T>(A);
    char *recv_buf = (char *)get_ptr<T>(res);
    shm_all_gather(recv_buf, send_buf, send_len);
    return res;
}
template <typename T>
at::Tensor _alltoall(at::Tensor &A)
{
    fprintf(stderr, "A size: %ld\n", A.numel());
    fprintf(stderr, "alltoall input shape: ");
    for (int i = 0; i < A.dim(); ++i)
    {
        fprintf(stderr, "%d ", A.size(i));
    }
    fprintf(stderr, "\n");
    int num_procs = atoi(safe_getenv("WORLD_SIZE", "1"));
    int rank = atoi(safe_getenv("RANK", "0"));
    // MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
    A = A.contiguous();
    int64_t len0 = A.size(0);
    int64_t len1 = A.size(1);
    int64_t len2 = sizeof(T);

    int64_t len0_sum = shm_reduce(len0);

    int64_t len1_block = (len1 + num_procs - 1) / num_procs;
    int64_t local_len1 = std::min(len1_block, len1 - rank * len1_block);

    std::vector<long int> output_shape;
    // output_shape.push_back(num_procs);
    output_shape.push_back(len0_sum);
    output_shape.push_back(local_len1);
    fprintf(stderr, "num_procs: %d\n", num_procs);
    for (int i = 2; i < A.dim(); ++i)
    {
        len2 *= A.size(i);
        output_shape.push_back(A.size(i));
    }
    torch::IntArrayRef sizesRef(output_shape);
    auto res = torch::empty(sizesRef, A.dtype());
    // fprintf(stderr, "res size: %ld, send_len: %ld\n", res.numel(), send_len);
    char *send_buf = (char *)get_ptr<T>(A);
    char *recv_buf = (char *)get_ptr<T>(res);
    shm_alltoall(recv_buf, send_buf, len0, len1, len2, len0_sum * local_len1 * len2, len0_sum);
    fprintf(stderr, "alltoall res shape: ");
    for (int i = 0; i < res.dim(); ++i)
    {
        fprintf(stderr, "%d ", res.size(i));
    }
    fprintf(stderr, "\n");
    return res;
}
at::Tensor all_gather(at::Tensor &A)
{
    if (A.dtype() == torch::kBFloat16)
    {
        return _all_gather<__bf16>(A);
    }
    else if (A.dtype() == torch::kFloat32)
    {
        return _all_gather<float>(A);
    }
    else if (A.dtype() == torch::kFloat16)
    {
        return _all_gather<__fp16>(A);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}
at::Tensor alltoall(at::Tensor &A)
{
    if (A.dtype() == torch::kBFloat16)
    {
        return _alltoall<__bf16>(A);
    }
    else if (A.dtype() == torch::kFloat32)
    {
        return _alltoall<float>(A);
    }
    else if (A.dtype() == torch::kFloat16)
    {
        return _alltoall<__fp16>(A);
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

void init_mpi()
{
    fprintf(stderr, "kblas init mpi\n");
    int mpi_was_initialized = 0;
    MPI_Initialized(&mpi_was_initialized);
    if (mpi_was_initialized == 0)
    {
        int mpiThreadSupport_;
        MPI_Init_thread(nullptr, nullptr, MPI_THREAD_MULTIPLE, &mpiThreadSupport_);
        if (mpiThreadSupport_ < MPI_THREAD_MULTIPLE)
        {
            fprintf(stderr, "MPI_THREAD_MULTIPLE is not supported\n");
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    else
    {
        fprintf(stderr, "[WARNING] kblas init mpi more than once\n");
    }
}

void init_shm();
void init_comm() { init_shm(); }

at::Tensor inplace_sigmoid(at::Tensor &t)
{
    t = t.contiguous();
    int64_t len = 1;
    for (int i = 0; i < t.dim(); ++i)
    {
        len *= t.size(i);
    }
    if (t.dtype() == torch::kBFloat16)
    {
        sigmoid(get_ptr<__bf16>(t), len);
    }
    else if (t.dtype() == torch::kFloat32)
    {
        sigmoid(get_ptr<float>(t), len);
    }
    else if (t.dtype() == torch::kFloat16)
    {
        sigmoid(get_ptr<__fp16>(t), len);
    }
    return t;
}

at::Tensor linear_t(at::Tensor &input, at::Tensor &weight, at::Tensor &bias, bool use_int8)
{
    input = input.contiguous();
    weight = weight.contiguous();
    bias = bias.contiguous();
    if (input.dtype() == torch::kBFloat16)
    {
        auto res = _linear_t<__bf16>(&input, &weight, &bias);
        return *res.get();
    }
    else if (input.dtype() == torch::kFloat32)
    {
        auto res = _linear_t<float>(&input, &weight, &bias);
        return *res.get();
    }
    else if (input.dtype() == torch::kFloat16)
    {
        if (use_int8)
        {
            auto res = _linear_t<__fp16, true>(&input, &weight, &bias);
            return *res.get();
        }
        else
        {
            auto res = _linear_t<__fp16>(&input, &weight, &bias);
            return *res.get();
        }
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

template <typename T>
TensorWrapper _transition(TensorWrapper act,
                          TensorWrapper layer_norm_w,
                          TensorWrapper layer_norm_b,
                          TensorWrapper transition1_w,
                          TensorWrapper transition1_b,
                          TensorWrapper transition2_w,
                          TensorWrapper transition2_b);
at::Tensor transition(at::Tensor &act,
                      at::Tensor &layer_norm_w,
                      at::Tensor &layer_norm_b,
                      at::Tensor &transition1_w,
                      at::Tensor &transition1_b,
                      at::Tensor &transition2_w,
                      at::Tensor &transition2_b)
{
    act = act.contiguous();
    layer_norm_w = layer_norm_w.contiguous();
    layer_norm_b = layer_norm_b.contiguous();
    transition1_w = transition1_w.contiguous();
    transition1_b = transition1_b.contiguous();
    transition2_w = transition2_w.contiguous();
    transition2_b = transition2_b.contiguous();

    // if (act.dtype() == torch::kBFloat16)
    // {
    //     auto res = _transition<__bf16>(TensorWrapper(&act),
    //                                    TensorWrapper(&layer_norm_w),
    //                                    TensorWrapper(&layer_norm_b),
    //                                    TensorWrapper(&transition1_w),
    //                                    TensorWrapper(&transition1_b),
    //                                    TensorWrapper(&transition2_w),
    //                                    TensorWrapper(&transition2_b));
    //     return *res.get();
    // }
    // else if (act.dtype() == torch::kFloat32)
    // {
    //     auto res = _transition<float>(TensorWrapper(&act),
    //                                   TensorWrapper(&layer_norm_w),
    //                                   TensorWrapper(&layer_norm_b),
    //                                   TensorWrapper(&transition1_w),
    //                                   TensorWrapper(&transition1_b),
    //                                   TensorWrapper(&transition2_w),
    //                                   TensorWrapper(&transition2_b));
    //     return *res.get();
    // }
    if (act.dtype() == torch::kFloat16)
    {
        auto res = _transition<__fp16>(TensorWrapper(&act),
                                       TensorWrapper(&layer_norm_w),
                                       TensorWrapper(&layer_norm_b),
                                       TensorWrapper(&transition1_w),
                                       TensorWrapper(&transition1_b),
                                       TensorWrapper(&transition2_w),
                                       TensorWrapper(&transition2_b));
        return *res.get();
    }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}

at::Tensor all_gather_cat(at::Tensor &input, size_t dim)
{
    int num_procs = atoi(safe_getenv("WORLD_SIZE", "1"));
    input = input.contiguous();
    size_t local_dim = input.size(dim);
    size_t global_dim = shm_reduce(local_dim);
    size_t block_dim = (global_dim + num_procs - 1) / num_procs;
    size_t leading_dim = 1;
    for (size_t i = dim + 1; i < input.dim(); ++i)
    {
        leading_dim *= input.size(i);
    }
    size_t batch_dim = 1;
    for (int i = 0; i < dim; ++i)
    {
        batch_dim *= input.size(i);
    }
    std::vector<int64_t> output_shape;
    for (size_t i = 0; i < input.dim(); ++i)
    {
        if (i == dim)
        {
            output_shape.push_back(global_dim);
        }
        else
        {
            output_shape.push_back(input.size(i));
        }
    }
    auto output = torch::empty(output_shape, input.dtype());
    auto input_ptr = (char *)input.data_ptr();
    auto output_ptr = (char *)output.data_ptr();
    auto size_of_elem = elem_size(input);
    if (batch_dim > omp_get_max_threads())
    {
        shm_all_gather_cat<true>(output_ptr,
                                 input_ptr,
                                 batch_dim,
                                 leading_dim * global_dim * size_of_elem,
                                 leading_dim * local_dim * size_of_elem,
                                 leading_dim * block_dim * size_of_elem);
    }
    else
    {
        shm_all_gather_cat<false>(output_ptr,
                                  input_ptr,
                                  batch_dim,
                                  leading_dim * global_dim * size_of_elem,
                                  leading_dim * local_dim * size_of_elem,
                                  leading_dim * block_dim * size_of_elem);
    }
    return output;
}

std::tuple<at::Tensor, at::Tensor> triangle_update_stage1(at::Tensor &act,
                                                          at::Tensor &layer_norm_w,
                                                          at::Tensor &layer_norm_b,
                                                          at::Tensor &left_proj_w,
                                                          at::Tensor &left_proj_b,
                                                          at::Tensor &right_proj_w,
                                                          at::Tensor &right_proj_b,
                                                          at::Tensor &left_gate_w,
                                                          at::Tensor &left_gate_b,
                                                          at::Tensor &right_gate_w,
                                                          at::Tensor &right_gate_b,
                                                          at::Tensor &mask)
{
    if (act.dtype() == torch::kFloat16)
    {
        auto res = _triangle_update_stage1<__fp16>(TensorWrapper(&act),
                                                   TensorWrapper(&layer_norm_w),
                                                   TensorWrapper(&layer_norm_b),
                                                   TensorWrapper(&left_proj_w),
                                                   TensorWrapper(&left_proj_b),
                                                   TensorWrapper(&right_proj_w),
                                                   TensorWrapper(&right_proj_b),
                                                   TensorWrapper(&left_gate_w),
                                                   TensorWrapper(&left_gate_b),
                                                   TensorWrapper(&right_gate_w),
                                                   TensorWrapper(&right_gate_b),
                                                   TensorWrapper(&mask));
        return {*std::get<0>(res).get(), *std::get<1>(res).get()};
    }
    // else if (act.dtype() == torch::kFloat32)
    // {
    //     auto res = _triangle_update_stage1<float>(TensorWrapper(&act),
    //                                               TensorWrapper(&layer_norm_w),
    //                                               TensorWrapper(&layer_norm_b),
    //                                               TensorWrapper(&left_proj_w),
    //                                               TensorWrapper(&left_proj_b),
    //                                               TensorWrapper(&right_proj_w),
    //                                               TensorWrapper(&right_proj_b),
    //                                               TensorWrapper(&left_gate_w),
    //                                               TensorWrapper(&left_gate_b),
    //                                               TensorWrapper(&right_gate_w),
    //                                               TensorWrapper(&right_gate_b),
    //                                               TensorWrapper(&mask));

    //     return {*std::get<0>(res).get(), *std::get<1>(res).get()};
    // }
    // else if (act.dtype() == torch::kBFloat16)
    // {
    //     auto res = _triangle_update_stage1<__bf16>(TensorWrapper(&act),
    //                                                TensorWrapper(&layer_norm_w),
    //                                                TensorWrapper(&layer_norm_b),
    //                                                TensorWrapper(&left_proj_w),
    //                                                TensorWrapper(&left_proj_b),
    //                                                TensorWrapper(&right_proj_w),
    //                                                TensorWrapper(&right_proj_b),
    //                                                TensorWrapper(&left_gate_w),
    //                                                TensorWrapper(&left_gate_b),
    //                                                TensorWrapper(&right_gate_w),
    //                                                TensorWrapper(&right_gate_b),
    //                                                TensorWrapper(&mask));
    //     return {*std::get<0>(res).get(), *std::get<1>(res).get()};
    // }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}
at::Tensor layer_norm(at::Tensor &input, at::Tensor &w, at::Tensor &b)
{
    if (input.dtype() == torch::kFloat16)
    {
        auto res = _layer_norm<__fp16>(TensorWrapper(&input), TensorWrapper(&w), TensorWrapper(&b));
        return *res.get();
    }
    else if (input.dtype() == torch::kFloat32)
    {
        auto res = _layer_norm<float>(TensorWrapper(&input), TensorWrapper(&w), TensorWrapper(&b));
        return *res.get();
    }
    // else if (input.dtype() == torch::kBFloat16)
    // {
    //     auto res = _layer_norm<__bf16>(TensorWrapper(&input), TensorWrapper(&w), TensorWrapper(&b));
    //     return *res.get();
    // }
    else
    {
        fprintf(stderr, "%s:%d unsupported type\n", __FILE__, __LINE__);
        throw nullptr;
    }
}
template <typename scalar_t>
void cat_impl(const std::vector<torch::Tensor> &inputs, torch::Tensor &out, int64_t dim)
{
    int64_t ndim = inputs[0].dim();
    int64_t offset = 0;

    for (const auto &t : inputs)
    {
        int64_t cat_size = t.size(dim);
        auto t_contig = t.contiguous();
        auto out_slice = out.narrow(dim, offset, cat_size);

        auto out_contig = out_slice;

        int64_t outer = 1;
        for (int64_t i = 0; i < dim; ++i)
        {
            outer *= t.size(i);
        }
        int64_t inner = 1;
        for (int64_t i = dim + 1; i < ndim; ++i)
        {
            inner *= t.size(i);
        }

        const scalar_t *in_ptr = t_contig.data_ptr<scalar_t>();
        scalar_t *out_ptr = out_contig.data_ptr<scalar_t>();
        int64_t cat_dim = cat_size;

#pragma omp parallel for
        for (int64_t i = 0; i < outer * cat_dim; ++i)
        {
            std::memcpy(out_ptr + i * inner, in_ptr + i * inner, inner * sizeof(scalar_t));
        }

        offset += cat_size;
    }
}
torch::Tensor cat_parallel(const std::vector<torch::Tensor> &inputs, int64_t dim)
{
    TORCH_CHECK(!inputs.empty(), "Input tensor list is empty");
    auto dtype = inputs[0].dtype();
    auto device = inputs[0].device();

    for (const auto &t : inputs)
    {
        TORCH_CHECK(t.device() == device, "All tensors must be on the same device");
        TORCH_CHECK(t.dtype() == dtype, "All tensors must have the same dtype");
    }

    int64_t ndim = inputs[0].dim();
    if (dim < 0)
    {
        dim += ndim;
    }
    TORCH_CHECK(dim >= 0 && dim < ndim, "Invalid dim");

    // output shape
    std::vector<int64_t> out_shape = inputs[0].sizes().vec();
    out_shape[dim] = 0;
    for (const auto &t : inputs)
    {
        TORCH_CHECK(t.dim() == ndim, "All tensors must have same number of dims");
        for (int64_t d = 0; d < ndim; ++d)
        {
            if (d == dim)
            {
                continue;
            }
            TORCH_CHECK(t.size(d) == out_shape[d], "Non-cat dims must match");
        }
        out_shape[dim] += t.size(dim);
    }

    auto out = torch::empty(out_shape, inputs[0].options());

    // 将实际实现放入模板函数
    AT_DISPATCH_FLOATING_TYPES_AND_HALF(
        inputs[0].scalar_type(), "cat_parallel", [&] { cat_impl<scalar_t>(inputs, out, dim); });

    return out;
}

at::Tensor TriangleMultiplication_step2(at::Tensor &input_act,
                                        at::Tensor &left_proj_act,
                                        at::Tensor &right_proj_act,
                                        bool transpose,
                                        at::Tensor &center_layer_norm_w,
                                        at::Tensor &center_layer_norm_b,
                                        at::Tensor &layer_norm_w,
                                        at::Tensor &layer_norm_b,
                                        at::Tensor &gating_linear_w,
                                        at::Tensor &gating_linear_b,
                                        at::Tensor &outer_project_w,
                                        at::Tensor &outer_project_b)
{
    TensorWrapper output_wrapper = _TriangleMultiplication_step2<__fp16>(&input_act,
                                                                         &left_proj_act,
                                                                         &right_proj_act,
                                                                         transpose,
                                                                         &center_layer_norm_w,
                                                                         &center_layer_norm_b,
                                                                         &layer_norm_w,
                                                                         &layer_norm_b,
                                                                         &gating_linear_w,
                                                                         &gating_linear_b,
                                                                         &outer_project_w,
                                                                         &outer_project_b);
    return *output_wrapper.get();
}
PYBIND11_MODULE(kblas_op, m)
{
    m.def("gating_attention", &fused_gating_attention_fwd, "fused gating attention");
    m.def("triangle_multiplication_bmm", &triangle_multiplication_bmm, "bmm");
    m.def("outer_product_mean_act", &outer_product_mean_act, "op");
    m.def("global_attention", &global_attention, "ga");
    m.def("linear", &linear, "linear");
    m.def("linear_t", &linear_t, "linear_t");
    m.def("matmul_tt", &matmul_tt, "matmul_tt");
    m.def("all_gather", &all_gather, "all_gather");
    m.def("alltoall", &alltoall, "alltoall");
    m.def("init_mpi", &init_mpi, "init_mpi");
    m.def("init_comm", &init_comm, "init_comm");
    m.def("inplace_sigmoid", &inplace_sigmoid, "inplace_sigmoid");
    m.def("bmm", &bmm, "bmm");
    m.def("transition", &transition, "transition");
    m.def("all_gather_cat", &all_gather_cat, "all_gather_cat");
    m.def("triangle_update_stage1", &triangle_update_stage1, "triangle_update_stage1");
    m.def("layer_norm", &layer_norm, "layer_norm");
    m.def("cat_parallel", &cat_parallel, "cat_parallel");
    m.def("TriangleMultiplication_step2", &TriangleMultiplication_step2, "TriangleMultiplication_step2");
}