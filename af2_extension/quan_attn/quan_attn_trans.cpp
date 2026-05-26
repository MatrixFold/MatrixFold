#include "quan_attn_trans.h"
#include "../common/sve_blas.h"
#include "kernel_s8s8s32/const.h"
#include "kernel_s8s8s32/gemm.h"
#include "kernel_s8s8s32/quan_kernel.h"
#include "kernel_s8s8s32/utils.h"
#include "quan_utils.h"
#include "sme_header.h"
#include "sme_kernel.h"
#include <algorithm>
#include <arm_sve.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <kblas.h>
#include <omp.h>
#include <torch/torch.h>
using namespace at::indexing;

#define GET_PADDINGED(m, BLOCK_SIZE) (((m) % (BLOCK_SIZE) == 0) ? (m) : ((((m) + (BLOCK_SIZE) - 1) / (BLOCK_SIZE)) * (BLOCK_SIZE)))

using Clock = std::chrono::high_resolution_clock;
using Duration = std::chrono::duration<double, std::milli>;

// (b, 1, 1, c) -> (b, h, q, c)
void broadcast_bias(int64_t b, int64_t h, int64_t q, int64_t c, __fp16 *bias, float *broad_bias) {
#pragma omp parallel for
    for (int64_t _b = 0; _b < b; ++_b) {
        for (int64_t _c = 0; _c < c; _c += SVL_sx2) {
            svbool_t pg_h = svwhilelt_b16(_c, c);
            svfloat16_t vec = svld1(pg_h, bias + _b * c + _c);
            for (int64_t _h = 0; _h < h; ++_h) {
                for (int64_t _q = 0; _q < q; ++_q) {
                    svbool_t pg_s1 = svwhilelt_b32(_c, c);
                    svbool_t pg_s2 = svwhilelt_b32(_c + SVL_s, c);
                    svfloat32_t vec1, vec2;
                    vec1 = svcvt_f32_m(vec1, svptrue_b16(), vec);
                    vec2 = svcvtlt_f32_m(vec2, svptrue_b16(), vec);
                    svfloat32_t vec3 = svzip1(vec1, vec2);
                    svfloat32_t vec4 = svzip2(vec1, vec2);
                    svst1(pg_s1, broad_bias + _b * h * q * c + _h * q * c + _q * c + _c, vec3);
                    svst1(pg_s2, broad_bias + _b * h * q * c + _h * q * c + _q * c + _c + SVL_s, vec4);
                }
            }
        }
    }
}

void broadcast_bias(int64_t b, int64_t h, int64_t q, int64_t c, float *bias, float *broad_bias) {
#pragma omp parallel for
    for (int64_t _b = 0; _b < b; ++_b) {
        for (int64_t _h = 0; _h < h; ++_h) {
            for (int64_t _q = 0; _q < q; ++_q) {
                memcpy(broad_bias + _b * h * q * c + _h * q * c + _q * c, bias + _b * c, sizeof(float) * c);
            }
        }
    }
}
#define CHECK_TENSOR_NO_NAN(tensor)                                                                                                                  \
    do {                                                                                                                                             \
        TORCH_CHECK(!(tensor).is_floating_point() || !((tensor).isnan().any().item<bool>()),                                                         \
                    "NaN detected in tensor '" #tensor "' at " __FILE__ ":" + std::to_string(__LINE__));                                             \
    } while (0)

// static float32_t quan_per_tensor(const int64_t size, float16_t *src, int8_t *dst) {
//     float16_t global_a_max = find_absmax_sve(src, size);
//     float16_t scale = (1.0f * global_a_max / qmax) ? (1.0f * global_a_max / qmax) : 1.0f;

//     svfloat16_t sv_scale = svdup_f16(scale);
//     for (int64_t i = 0; i < size; i += SVL_sx4) {
//         svbool_t pg1 = svwhilelt_b16(i, size);
//         svbool_t pg2 = svwhilelt_b16(i + SVL_sx2, size);
//         svfloat16_t vec1 = svld1(pg1, data_ptr + i);
//         svfloat16_t vec2 = svld1(pg2, data_ptr + i + SVL_sx2);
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

/* fuse2 mem 37395248 450s*/
// at::Tensor quan_gating(at::Tensor q_data, // qc
//                            at::Tensor m_data,
//                            at::Tensor linear_q, // ck
//                            at::Tensor linear_k, // ahc
//                            at::Tensor linear_v, at::Tensor gating_w, at::Tensor gating_b, at::Tensor output_w, at::Tensor output_b, at::Tensor
//                            bias, at::Tensor nonbatched_bias, int64_t key_dim) {
//     TIMER_SETUP()
//     auto start_all = std::chrono::high_resolution_clock::now();

//     TIMER_ST()
//     q_data = q_data.contiguous();
//     m_data = m_data.contiguous();
//     linear_q = linear_q.contiguous();
//     linear_k = linear_k.contiguous();
//     linear_v = linear_v.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous1")
//     TIMER_ST()
//     bias = bias.contiguous();
//     nonbatched_bias = nonbatched_bias.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous2")
//     TIMER_ST()
//     gating_w = gating_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous3")
//     TIMER_ST()
//     gating_b = gating_b.contiguous(); // self.num_head,self.value_dim(h, v) -> use in (b, h, q, v)
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous4")
//     TIMER_ST()
//     output_w = output_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous5")
//     TIMER_ST()
//     output_b = output_b.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous6")

//     // 然后再：
//     int64_t b = q_data.size(0), q = q_data.size(1), a = q_data.size(2);
//     int64_t h = linear_q.size(0), c = linear_q.size(1); // ahc -> hca
//     int64_t value_dim = linear_v.size(1), m_dim = linear_v.size(2);
//     int64_t output_dim = output_w.size(1);

//     assert((linear_v.size(2) == linear_k.size(2)) && "a_dim != m_dim");
//     assert((c == value_dim) && "value_dim != key_dim");
//     assert((bias.size(0) == b) && (bias.size(1) == 1) && (bias.size(2) == 1) && (bias.size(3) == q) && "bias_shape isn't (b, 1, 1, q)");

//     int64_t off1 = h * q * q, off2 = q * q;
//     std::cout << "batch_size:" << b << ", token_size(q):" << q << ", hidden_dim:(a)" << a << ", head_dim:" << h << ", channel_size(c):" << c
//               << std::endl;

//     TIMER_ST()
//     auto broad_bias = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat32));
//     auto logits_bias_ptr = broad_bias.data_ptr<float>();
//     auto bias_ptr = bias.data_ptr<float>();

//     if (nonbatched_bias.size(0) > 0) {
//         assert((nonbatched_bias.size(0) == h) && (nonbatched_bias.size(1) == q) && (nonbatched_bias.size(2) == q) &&
//                "nonbatched_bias_shape isn't (h, q, q)");
//         auto nonbatched_bias_ptr = nonbatched_bias.data_ptr<float>();
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                         svbool_t pg = svwhilelt_b32(_c, q);
//                         svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                         svfloat32_t vec_nonbatched_bias = svld1(pg, nonbatched_bias_ptr + _h * q * q + _q * q + _c);
//                         svfloat32_t add_vec = svadd_f32_z(pg, vec_bias, vec_nonbatched_bias);
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, add_vec);
//                     }
//                 }
//             }
//         }
//     } else {
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                 svbool_t pg = svwhilelt_b32(_c, q);
//                 svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                 for (int64_t _h = 0; _h < h; ++_h) {
//                     for (int64_t _q = 0; _q < q; ++_q) {
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, vec_bias);
//                     }
//                 }
//             }
//         }
//     }
//     TIMER_ED()
//     TIMER_LOG("quan_gating:expand_bias")
//     if (q_data.dtype() == torch::kFloat16) {
//         std::cout << "using fp16 logits cal" << std::endl;
//         TIMER_ST()
//         auto *q_data_ptr = (__fp16 *)q_data.data_ptr<at::Half>();
//         auto *m_data_ptr = (__fp16 *)m_data.data_ptr<at::Half>();
//         auto *linear_q_ptr = (__fp16 *)linear_q.data_ptr<at::Half>();
//         auto *linear_k_ptr = (__fp16 *)linear_k.data_ptr<at::Half>();
//         auto *linear_v_ptr = (__fp16 *)linear_v.data_ptr<at::Half>();
//         auto *gating_w_ptr = (__fp16 *)gating_w.data_ptr<at::Half>();
//         auto *output_w_ptr = (__fp16 *)output_w.data_ptr<at::Half>();
//         auto *gating_b_ptr = (__fp16 *)gating_b.data_ptr<at::Half>();
//         auto *output_b_ptr = (__fp16 *)output_b.data_ptr<at::Half>(); // output_dim -> q, output_dim
//         TIMER_ED()
//         TIMER_LOG("quan_gating:get_ptrs")
//         auto logits = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat16));
//         auto *logits_ptr = (__fp16 *)logits.data_ptr<at::Half>();
//         TIMER_ST()
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 int64_t b_off = _b * q * a, h_off = _h * c * a;
//                 int64_t offset = _b * off1 + _h * off2;
//                 auto logits_bh_ptr = logits_ptr + offset;
//                 auto bias_bh_ptr = logits_bias_ptr + offset;
//                 qk_softmax_kernel<__fp16>(q_data_ptr + b_off, linear_q_ptr + h_off, linear_k_ptr + h_off, logits_bh_ptr, bias_bh_ptr, q, a, c,
//                                           key_dim);
//             }
//         }
//         TIMER_ED()
//         TIMER_LOG("quan_gating:qk_softmax_kernel")
//         // v: bka(bqa), hca() -> bhkc
//         // weight_avg : bhqq(logits), bhqv(v) -> bhqv
//         // clang-format off
//         auto weighted_avg = torch::empty({b, h, q, value_dim}, torch::dtype(torch::kFloat16));
//         auto *weighted_avg_ptr = (__fp16 *)weighted_avg.data_ptr<at::Half>();
//         TIMER_ST()
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 __fp16 *v_ptr = new __fp16[q * value_dim];

//                 // sme_gemm_kernel<false, false, false>(m_data_ptr + _b * q * a, linear_v_ptr + _h * value_dim * a, v_ptr, q, value_dim, a);

//                 cblas_hgemm(
//                     CblasRowMajor, CblasNoTrans, CblasTrans, q, c, a,
//                     1.0f,
//                     m_data_ptr + _b * q * a, a,
//                     linear_v_ptr + _h * value_dim * a, a,
//                     0.0f,
//                     v_ptr, value_dim
//                 );
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f,
//                     logits_ptr + _b * h * q * q + _h * q * q, q,
//                     v_ptr, value_dim,
//                     0.0f, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim
//                 );
//                 delete[] v_ptr;
//             }
//             // clang-format on
//         }
//         TIMER_ED()
//         TIMER_LOG("quan_gating:v_projection&&weighted_avg")

//         // gate_values = torch.einsum('bqa,hva->bhqv', q_data, self.gating_w) + self.gating_b
//         // gate_values = self.sigmoid(gate_values)
//         // weighted_avg *= gate_values
//         TIMER_ST()
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 auto gate_values_ptr = new __fp16[q * value_dim];
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, value_dim, a, 1.0f, q_data_ptr + _b * q * a, a,
//                             gating_w_ptr + _h * value_dim * a, a, 0.0f, gate_values_ptr, value_dim);
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _v = 0; _v < value_dim; _v += SVL_sx2) {
//                         svbool_t pg = svwhilelt_b16(_v, value_dim);
//                         svfloat16_t vec = svld1(pg, gate_values_ptr + _q * value_dim + _v);
//                         svfloat16_t vec_bias = svld1(pg, gating_b_ptr + _h * value_dim + _v);
//                         svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
//                         res = sv_sigmoid<svfloat16_t>(res);
//                         svfloat16_t weighted_avg_vec =
//                             svld1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v);
//                         res = svmul_f16_z(pg, res, weighted_avg_vec);
//                         svst1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v, res);
//                     }
//                 }
//                 delete[] gate_values_ptr;
//             }
//         }
//         TIMER_ED()
//         TIMER_LOG("quan_gating:gate_values&sigmoid")
//         // output = torch.einsum('bhqv,hov->bqo', weighted_avg, self.output_w) + self.output_b
//         TIMER_ST()
//         auto output = torch::zeros({b, q, output_dim}, torch::dtype(torch::kFloat16));
//         auto *output_ptr = (__fp16 *)output.data_ptr<at::Half>();
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, output_dim, value_dim, 1.0f,
//                             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim, output_w_ptr + _h * output_dim * value_dim,
//                             value_dim, 1.0f, output_ptr + _b * q * output_dim, output_dim);
//             }
//             for (int64_t _q = 0; _q < q; ++_q) {
//                 for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
//                     svbool_t pg = svwhilelt_b16(_o, output_dim);
//                     svfloat16_t vec = svld1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o);
//                     svfloat16_t vec_bias = svld1(pg, output_b_ptr + _o);
//                     svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
//                     svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, res);
//                 }
//             }
//         }
//         TIMER_ED()
//         TIMER_LOG("quan_gating:output")
//         auto end_all = std::chrono::high_resolution_clock::now();
//         std::chrono::duration<double, std::milli> elapsed_all = end_all - start_all;
//         std::fprintf(stderr,
//                      "[INFO] "
//                      "kernel all time"
//                      ": %8.3f ms\n",
//                      elapsed_all.count());
//         return output;
//     } else if (q_data.dtype() == torch::kFloat32) {
//         std::cerr << "unimplemented q_data.dtype() == torch::kFloat32" << std::endl;
//     }
// }

/* dis1  mem 32344748 459s */
// at::Tensor quan_gating(at::Tensor q_data, // qc
//                                   at::Tensor m_data,
//                                   at::Tensor linear_q, // ck
//                                   at::Tensor linear_k, // ahc
//                                   at::Tensor linear_v, at::Tensor gating_w, at::Tensor gating_b, at::Tensor output_w, at::Tensor output_b,
//                                   at::Tensor bias, at::Tensor nonbatched_bias, int64_t key_dim) {
//     TIMER_SETUP()
//     auto start_all = std::chrono::high_resolution_clock::now();

//     TIMER_ST()
//     q_data = q_data.contiguous();
//     m_data = m_data.contiguous();
//     linear_q = linear_q.contiguous();
//     linear_k = linear_k.contiguous();
//     linear_v = linear_v.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous1")
//     TIMER_ST()
//     bias = bias.contiguous();
//     nonbatched_bias = nonbatched_bias.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous2")
//     TIMER_ST()
//     gating_w = gating_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous3")
//     TIMER_ST()
//     gating_b = gating_b.contiguous(); // self.num_head,self.value_dim(h, v) -> use in (b, h, q, v)
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous4")
//     TIMER_ST()
//     output_w = output_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous5")
//     TIMER_ST()
//     output_b = output_b.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous6")

//     // 然后再：
//     int64_t b = q_data.size(0), q = q_data.size(1), a = q_data.size(2);
//     int64_t h = linear_q.size(0), c = linear_q.size(1); // ahc -> hca
//     int64_t value_dim = linear_v.size(1), m_dim = linear_v.size(2);
//     int64_t output_dim = output_w.size(1);

//     assert((linear_v.size(2) == linear_k.size(2)) && "a_dim != m_dim");
//     assert((c == value_dim) && "value_dim != key_dim");
//     assert((bias.size(0) == b) && (bias.size(1) == 1) && (bias.size(2) == 1) && (bias.size(3) == q) && "bias_shape isn't (b, 1, 1, q)");

//     int64_t off1 = h * q * q, off2 = q * q;
//     std::cout << "batch_size:" << b << ", token_size(q):" << q << ", hidden_dim:(a)" << a << ", head_dim:" << h << ", channel_size(c):" << c
//               << std::endl;

//     TIMER_ST()
//     auto broad_bias = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat32));
//     auto logits_bias_ptr = broad_bias.data_ptr<float>();
//     auto bias_ptr = bias.data_ptr<float>();

//     if (nonbatched_bias.size(0) > 0) {
//         assert((nonbatched_bias.size(0) == h) && (nonbatched_bias.size(1) == q) && (nonbatched_bias.size(2) == q) &&
//                "nonbatched_bias_shape isn't (h, q, q)");
//         auto nonbatched_bias_ptr = nonbatched_bias.data_ptr<float>();
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                         svbool_t pg = svwhilelt_b32(_c, q);
//                         svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                         svfloat32_t vec_nonbatched_bias = svld1(pg, nonbatched_bias_ptr + _h * q * q + _q * q + _c);
//                         svfloat32_t add_vec = svadd_f32_z(pg, vec_bias, vec_nonbatched_bias);
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, add_vec);
//                     }
//                 }
//             }
//         }
//     } else {
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                 svbool_t pg = svwhilelt_b32(_c, q);
//                 svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                 for (int64_t _h = 0; _h < h; ++_h) {
//                     for (int64_t _q = 0; _q < q; ++_q) {
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, vec_bias);
//                     }
//                 }
//             }
//         }
//     }
//     TIMER_ED()
//     TIMER_LOG("quan_gating:expand_bias")
//     if (q_data.dtype() == torch::kFloat16) {
//         std::cout << "using fp16 logits cal" << std::endl;
//         auto *q_data_ptr = (__fp16 *)q_data.data_ptr<at::Half>();
//         auto *m_data_ptr = (__fp16 *)m_data.data_ptr<at::Half>();
//         auto *linear_q_ptr = (__fp16 *)linear_q.data_ptr<at::Half>();
//         auto *linear_k_ptr = (__fp16 *)linear_k.data_ptr<at::Half>();
//         auto *linear_v_ptr = (__fp16 *)linear_v.data_ptr<at::Half>();
//         auto *gating_w_ptr = (__fp16 *)gating_w.data_ptr<at::Half>();
//         auto *output_w_ptr = (__fp16 *)output_w.data_ptr<at::Half>();
//         auto *gating_b_ptr = (__fp16 *)gating_b.data_ptr<at::Half>();
//         auto *output_b_ptr = (__fp16 *)output_b.data_ptr<at::Half>(); // output_dim -> q, output_dim

//         // auto logits = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat16));
//         // auto *logits_ptr = (__fp16 *)logits.data_ptr<at::Half>();
//         auto *logits_ptr =  new __fp16[b * h * q * q];
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 int64_t b_off = _b * q * a, h_off = _h * c * a;
//                 int64_t offset = _b * off1 + _h * off2;
//                 auto logits_bh_ptr = logits_ptr + offset;
//                 auto bias_bh_ptr = logits_bias_ptr + offset;
//                 qk_softmax_kernel<__fp16>(q_data_ptr + b_off, linear_q_ptr + h_off, linear_k_ptr + h_off, logits_bh_ptr, bias_bh_ptr, q, a, c,
//                                           key_dim);
//             }
//         }
//         // v: bka(bqa), hca() -> bhkc
//         // weight_avg : bhqq(logits), bhqv(v) -> bhqv

//         // auto v_res = torch::empty({b, h, q, value_dim}, torch::dtype(torch::kFloat16));
//         // auto *v_res_ptr = (__fp16 *)v_res.data_ptr<at::Half>();
//         auto *v_res_ptr = new __fp16[b * h * q * value_dim];
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, c, a, 1.0f, m_data_ptr + _b * q * a, a, linear_v_ptr + _h * value_dim * a,
//                 a,
//                             0.0f, v_res_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);
//             }
//         }

//         // auto weighted_avg = torch::empty({b, h, q, value_dim}, torch::dtype(torch::kFloat16));
//         // auto *weighted_avg_ptr = (__fp16 *)weighted_avg.data_ptr<at::Half>();
//         auto *weighted_avg_ptr = new __fp16[b * h * q * value_dim];
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f, logits_ptr + _b * h * q * q + _h * q * q, q,
//                             v_res_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim, 0.0f,
//                             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);
//             }
//         }

//         // gate_values = torch.einsum('bqa,hva->bhqv', q_data, self.gating_w) + self.gating_b
//         // gate_values = self.sigmoid(gate_values)
//         // weighted_avg *= gate_values
//         // auto gate_values = torch::empty({b, h, q, value_dim}, torch::dtype(torch::kFloat16));
//         // auto *gate_values_ptr = (__fp16 *)gate_values.data_ptr<at::Half>();
//         auto *gate_values_ptr = new __fp16[b * h * q * value_dim];
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, value_dim, a, 1.0f, q_data_ptr + _b * q * a, a,
//                             gating_w_ptr + _h * value_dim * a, a, 0.0f, gate_values_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);
//             }
//         }
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _v = 0; _v < value_dim; _v += SVL_sx2) {
//                         svbool_t pg = svwhilelt_b16(_v, value_dim);
//                         svfloat16_t vec = svld1(pg, gate_values_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v);
//                         svfloat16_t vec_bias = svld1(pg, gating_b_ptr + _h * value_dim + _v);
//                         svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
//                         res = sv_sigmoid<svfloat16_t>(res);
//                         svfloat16_t weighted_avg_vec =
//                             svld1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v);
//                         res = svmul_f16_z(pg, res, weighted_avg_vec);
//                         svst1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v, res);
//                     }
//                 }
//             }
//         }
//         // output = torch.einsum('bhqv,hov->bqo', weighted_avg, self.output_w) + self.output_b
//         auto output = torch::zeros({b, q, output_dim}, torch::dtype(torch::kFloat16));
//         auto *output_ptr = (__fp16 *)output.data_ptr<at::Half>();
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, output_dim, value_dim, 1.0f,
//                             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim, output_w_ptr + _h * output_dim * value_dim,
//                             value_dim, 1.0f, output_ptr + _b * q * output_dim, output_dim);
//             }
//             for (int64_t _q = 0; _q < q; ++_q) {
//                 for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
//                     svbool_t pg = svwhilelt_b16(_o, output_dim);
//                     svfloat16_t vec = svld1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o);
//                     svfloat16_t vec_bias = svld1(pg, output_b_ptr + _o);
//                     svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
//                     svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, res);
//                 }
//             }
//         }
//         delete [] logits_ptr;
//         delete [] v_res_ptr;
//         delete [] weighted_avg_ptr;
//         delete [] gate_values_ptr;
//         return output;
//     } else if (q_data.dtype() == torch::kFloat32) {
//         std::cerr << "unimplemented q_data.dtype() == torch::kFloat32" << std::endl;
//     }
// }

/* */
// at::Tensor quan_gating(at::Tensor q_data, // qc
//                        at::Tensor m_data,
//                        at::Tensor linear_q, // ck
//                        at::Tensor linear_k, // ahc
//                        at::Tensor linear_v, at::Tensor gating_w, at::Tensor gating_b, at::Tensor output_w, at::Tensor output_b, at::Tensor bias,
//                        at::Tensor nonbatched_bias, int64_t key_dim) {
//     TIMER_SETUP()
//     auto start_all = std::chrono::high_resolution_clock::now();

//     TIMER_ST()
//     q_data = q_data.contiguous();
//     m_data = m_data.contiguous();
//     linear_q = linear_q.contiguous();
//     linear_k = linear_k.contiguous();
//     linear_v = linear_v.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous1")
//     TIMER_ST()
//     bias = bias.contiguous();
//     nonbatched_bias = nonbatched_bias.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous2")
//     TIMER_ST()
//     gating_w = gating_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous3")
//     TIMER_ST()
//     gating_b = gating_b.contiguous(); // self.num_head,self.value_dim(h, v) -> use in (b, h, q, v)
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous4")
//     TIMER_ST()
//     output_w = output_w.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous5")
//     TIMER_ST()
//     output_b = output_b.contiguous();
//     TIMER_ED()
//     TIMER_LOG("quan_gating:contiguous6")

//     // 然后再：
//     int64_t b = q_data.size(0), q = q_data.size(1), a = q_data.size(2);
//     int64_t h = linear_q.size(0), c = linear_q.size(1); // ahc -> hca
//     int64_t value_dim = linear_v.size(1), m_dim = linear_v.size(2);
//     int64_t output_dim = output_w.size(1);

//     assert((linear_v.size(2) == linear_k.size(2)) && "a_dim != m_dim");
//     assert((c == value_dim) && "value_dim != key_dim");
//     assert((bias.size(0) == b) && (bias.size(1) == 1) && (bias.size(2) == 1) && (bias.size(3) == q) && "bias_shape isn't (b, 1, 1, q)");

//     int64_t off1 = h * q * q, off2 = q * q;
//     std::cout << "batch_size:" << b << ", token_size(q):" << q << ", hidden_dim:(a)" << a << ", head_dim:" << h << ", channel_size(c):" << c
//               << std::endl;

//     TIMER_ST()
//     auto broad_bias = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat32));
//     auto logits_bias_ptr = broad_bias.data_ptr<float>();
//     auto bias_ptr = bias.data_ptr<float>();
//     // CHECK_TENSOR_NO_NAN(broad_bias);
//     if (nonbatched_bias.numel() != 0 && nonbatched_bias.size(0) > 0) {
//         std::cout << "logits_bias = nonbatched_bias + bias " << std::endl;
//         assert((nonbatched_bias.size(0) == h) && (nonbatched_bias.size(1) == q) && (nonbatched_bias.size(2) == q) &&
//                "nonbatched_bias_shape isn't (h, q, q)");
//         auto nonbatched_bias_ptr = nonbatched_bias.data_ptr<float>();
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                         svbool_t pg = svwhilelt_b32(_c, q);
//                         svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                         svfloat32_t vec_nonbatched_bias = svld1(pg, nonbatched_bias_ptr + _h * q * q + _q * q + _c);
//                         svfloat32_t add_vec = svadd_f32_z(pg, vec_bias, vec_nonbatched_bias);
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, add_vec);
//                     }
//                 }
//             }
//         }
//     } else {
//         std::cout << "logits_bias =  bias " << std::endl;
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _c = 0; _c < q; _c += SVL_s) {
//                 svbool_t pg = svwhilelt_b32(_c, q);
//                 svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
//                 for (int64_t _h = 0; _h < h; ++_h) {
//                     for (int64_t _q = 0; _q < q; ++_q) {
//                         svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, vec_bias);
//                     }
//                 }
//             }
//         }
//     }
//     // CHECK_TENSOR_NO_NAN(broad_bias);
//     TIMER_ED()
//     TIMER_LOG("quan_gating:expand_bias")
//     if (q_data.dtype() == torch::kFloat16) {
//         std::cout << "using fp16 logits cal" << std::endl;
//         TIMER_ST()
//         auto *q_data_ptr = (__fp16 *)q_data.data_ptr<at::Half>();
//         auto *m_data_ptr = (__fp16 *)m_data.data_ptr<at::Half>();
//         auto *linear_q_ptr = (__fp16 *)linear_q.data_ptr<at::Half>();
//         auto *linear_k_ptr = (__fp16 *)linear_k.data_ptr<at::Half>();
//         auto *linear_v_ptr = (__fp16 *)linear_v.data_ptr<at::Half>();
//         auto *gating_w_ptr = (__fp16 *)gating_w.data_ptr<at::Half>();
//         auto *output_w_ptr = (__fp16 *)output_w.data_ptr<at::Half>();
//         auto *gating_b_ptr = (__fp16 *)gating_b.data_ptr<at::Half>();
//         auto *output_b_ptr = (__fp16 *)output_b.data_ptr<at::Half>(); // output_dim -> q, output_dim
//         TIMER_ED()
//         TIMER_LOG("quan_gating:get_ptrs")

//         TIMER_ST()
//         auto output = torch::empty({b, q, output_dim}, torch::dtype(torch::kFloat16));
//         auto *output_ptr = (__fp16 *)output.data_ptr<at::Half>();
// #pragma omp parallel for collapse(2)
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _q = 0; _q < q; ++_q) {
//                 for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
//                     svbool_t pg = svwhilelt_b16(_o, output_dim);
//                     svfloat16_t vec_bias = svld1(pg, output_b_ptr + _o);
//                     svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, vec_bias);
//                 }
//             }
//         }

//         // int OMP_NUM_THREADS = omp_get_max_threads();
//         // int OMP_STEP = (b / OMP_NUM_THREADS)? (b / OMP_NUM_THREADS) * h : h;
//         // std::cout << "OMP_NUM_THREADS = " << omp_get_max_threads() << ",OMP_STEP = " << OMP_STEP << std::endl;

//         // #pragma omp parallel for collapse(2) schedule(static, h * OMP_STEP)
//         // BlasSetNumThreads(h);
//         // int nthreads = omp_get_max_threads();
//         // std::vector<TimerStats> thread_stats(nthreads);
//         // auto output_head = torch::empty({b, h, q, output_dim}, torch::dtype(torch::kFloat16));
//         // auto *output_head_ptr = (__fp16 *)output_head.data_ptr<at::Half>();
//         // auto weigth_avg = torch::empty({b, h, q, output_dim}, torch::dtype(torch::kFloat16));
//         // auto *weigth_avg_base_ptr = (__fp16 *)weigth_avg.data_ptr<at::Half>();
// // #pragma omp parallel for collapse(2) schedule(runtime)
// // #pragma omp parallel for collapse(2) schedule(static, OMP_STEP)
// // #pragma omp parallel for collapse(2)
// #pragma omp parallel for
//         for (int64_t _b = 0; _b < b; ++_b) {
//             for (int64_t _h = 0; _h < h; ++_h) {
//                 // int tid = omp_get_thread_num();
//                 // TimerStats &stats = thread_stats[tid];
//                 // auto t1 = Clock::now();
//                 int64_t b_off = _b * q * a, h_off = _h * c * a;
//                 int64_t offset = _b * h * q * q + _h * q * q;
//                 auto bias_bh_ptr = logits_bias_ptr + offset;
//                 __fp16 *logits_bh_ptr = new __fp16[q * q];
//                 // logits: bqa, hca-> bhqc;  bhqc, bhqc->bhqq
//                 qk_softmax_kernel<__fp16>(q_data_ptr + b_off, linear_q_ptr + h_off, linear_k_ptr + h_off, logits_bh_ptr, bias_bh_ptr, q, a, c,
//                                           key_dim);
//                 // stats.kernel_time += Duration(Clock::now() - t1).count();
//                 // auto t2 = Clock::now();
//                 // v: bka(m_data), hva(linear_v) -> bhqv
//                 __fp16 *v_ptr = new __fp16[q * value_dim];
//                 // sme_gemm_kernel<false, false, false>(m_data_ptr + _b * q * a, linear_v_ptr + _h * value_dim * a, v_ptr, q, value_dim, a);
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, c, a, 1.0f, m_data_ptr + _b * q * a, a, linear_v_ptr + _h * value_dim * a,
//                 a,
//                             0.0f, v_ptr, value_dim);
//                 // weight_avg : bhqq(logits), bhqv(v) -> bhqv
//                 __fp16 *weighted_avg_ptr = new __fp16[q * value_dim];
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f, logits_bh_ptr, q, v_ptr, value_dim, 0.0f,
//                             weighted_avg_ptr, value_dim);
//                 delete[] v_ptr;
//                 delete[] logits_bh_ptr;
//                 auto gate_values_ptr = new __fp16[q * value_dim];
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, value_dim, a, 1.0f, q_data_ptr + _b * q * a, a,
//                             gating_w_ptr + _h * value_dim * a, a, 0.0f, gate_values_ptr, value_dim);
//                 for (int64_t _q = 0; _q < q; ++_q) {
//                     for (int64_t _v = 0; _v < value_dim; _v += SVL_sx2) {
//                         svbool_t pg = svwhilelt_b16(_v, value_dim);
//                         svfloat16_t vec = svld1(pg, gate_values_ptr + _q * value_dim + _v);
//                         svfloat16_t vec_bias = svld1(pg, gating_b_ptr + _h * value_dim + _v);
//                         svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
//                         res = sv_sigmoid<svfloat16_t>(res);
//                         svfloat16_t weighted_avg_vec = svld1(pg, weighted_avg_ptr + _q * value_dim + _v);
//                         res = svmul_f16_z(pg, res, weighted_avg_vec);
//                         svst1(pg, weighted_avg_ptr + _q * value_dim + _v, res);
//                     }
//                 }
//                 delete[] gate_values_ptr;
//                 // output = torch.einsum('bhqv,hov->bqo', weighted_avg, self.output_w) + self.output_b
//                 // 同b，不同h导致数据写竞争
//                 cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, output_dim, value_dim, 1.0f, weighted_avg_ptr, value_dim,
//                             output_w_ptr + _h * output_dim * value_dim, value_dim, 1.0f, output_ptr + _b * q * output_dim, output_dim);
//                 // cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, output_dim, value_dim, 1.0f, weighted_avg_ptr, value_dim,
//                 //             output_w_ptr + _h * output_dim * value_dim, value_dim, 0.0f, output_head_ptr + _b * h * q * output_dim + _h * q *
//                 //             output_dim, output_dim);
//                 delete[] weighted_avg_ptr;
//                 // stats.left_time += Duration(Clock::now() - t2).count();
//             }
//         }
//         TIMER_ED()
//         TIMER_LOG("quan_gating:qk_softmax_kernel")

//         // #pragma omp parallel for collapse(2)
//         //         for (int64_t _b = 0; _b < b; ++_b) {
//         //             for (int64_t _q = 0; _q < q; ++_q) {
//         //                 for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
//         //                     svbool_t pg = svwhilelt_b16(_o, output_dim);
//         //                     svfloat16_t vec_out = svld1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o);
//         //                     for(int64_t _h = 0; _h < h; ++_h){
//         //                         svfloat16_t vec_head = svld1(pg, output_head_ptr + _b * h * q * output_dim + _h * q * output_dim + _q *
//         output_dim
//         //                         +_o); vec_out = svadd_f16_z(pg, vec_out, vec_head);
//         //                     }
//         //                     svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, vec_out);
//         //                 }
//         //             }
//         //         }

//         auto end_all = std::chrono::high_resolution_clock::now();
//         std::chrono::duration<double, std::milli> elapsed_all = end_all - start_all;
//         // double time_kernel = 0.0f, time_left = 0.0f;
//         // for (int tid = 0; tid < nthreads; ++tid) {
//         //     const auto &s = thread_stats[tid];
//         //     time_kernel += s.kernel_time;
//         //     time_left += s.left_time;
//         // }
//         // std::cerr << "qk_softmax_kernel:" << time_kernel << " ms\n";
//         // std::cerr << "left_time:" << time_left << " ms\n";
//         // std::cerr << "percent:" << time_kernel / (time_kernel + time_left) << " %\n";
//         // std::cerr << "qk_softmax_kernel:" << time_kernel << " ms\n";
//         std::fprintf(stderr,
//                      "[INFO] "
//                      "kernel all time"
//                      ": %8.3f ms\n",
//                      elapsed_all.count());
//         return output;
//     } else if (q_data.dtype() == torch::kFloat32) {
//         std::cerr << "unimplemented q_data.dtype() == torch::kFloat32" << std::endl;
//     }
// }

// void pack_from_row_major_no_sme(__fp16 *dst, __fp16 *src, int64_t ld, int64_t in_block_m, int64_t in_block_n) {
// #define ROW_ORDERED_INDEX(idx_i, idx_j, M1, N) ((idx_i) * (N) + (idx_j) * (M1))
// #define COL_ORDERED_INDEX(idx_i, idx_j, M, N1) ((idx_i) * (N1) + (idx_j) * (M))
//     int64_t n4 = in_block_n & ~3;  // 向下取整到 4 的倍数
//     int64_t tail = in_block_n & 3; // 剩余 0~3 个
//     float32_t *dst_i32 = reinterpret_cast<float32_t *>(dst);

//     int64_t padding_N = round_up(in_block_n, 4);
//     for (int64_t i = 0; i < in_block_m; i += SVL_sx2) {
//         for (int64_t ii = 0; ii < SVL_sx2; ii += SVL_s) {
//             for (int64_t iii = 0; iii < SVL_s && i + ii + iii < in_block_m; ++iii) {
//                 for (int64_t j = 0; j < n4; j += 4) {
//                     float32_t *src_i32 = reinterpret_cast<float32_t *>(src + (i + ii + iii) * ld + j);
//                     int64_t buffer_offset = (ROW_ORDERED_INDEX(i, 0, SVL_sx2, padding_N) + COL_ORDERED_INDEX(ii, j, SVL_sx2, 4) + iii * 4) >> 1;
//                     dst_i32[buffer_offset] = *src_i32;
//                 }

//                 if (n4 < in_block_n) {
//                     int64_t j = n4;
//                     int64_t buffer_offset = (ROW_ORDERED_INDEX(i, 0, SVL_sx2, padding_N) + COL_ORDERED_INDEX(ii, j, SVL_sx2, 4) + iii * 4) >> 1;
//                     // 手工把 4 个 byte 打包成一个 int32_t：超出边界的用 0
//                     int32_t packed = 0;
//                     for (int64_t k = 0; k < 4; ++k) {
//                         int64_t idx = j + k;
//                         int8_t v = 0;
//                         if (idx < in_block_n) {
//                             v = src[(i + ii + iii) * ld + idx];
//                         }
//                         // 将 v 放到第 k 个 byte 位 (注意：低位存 j, 高位存 j+3)
//                         packed |= (int32_t(uint8_t(v)) << (k * 8));
//                     }
//                     dst_i32[buffer_offset] = packed;
//                 }
//             }
//         }
//     }
// }

// // void pack_q_data(__fp16 *q_data, __fp16 *q_data_buffer, int b, int h, int q, int v) {

// // }

/* quan_gating fused1 3000 mem 381s*/
at::Tensor quan_gating(at::Tensor q_data, // qc
                       at::Tensor m_data,
                       at::Tensor linear_q, // ck
                       at::Tensor linear_k, // ahc
                       at::Tensor linear_v, at::Tensor gating_w, at::Tensor gating_b, at::Tensor output_w, at::Tensor output_b, at::Tensor bias,
                       at::Tensor nonbatched_bias, int64_t key_dim) {
    TIMER_SETUP()
    auto start_all = std::chrono::high_resolution_clock::now();

    TIMER_ST()
    q_data = q_data.contiguous();
    m_data = m_data.contiguous();
    linear_q = linear_q.contiguous();
    linear_k = linear_k.contiguous();
    linear_v = linear_v.contiguous();
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous1")
    TIMER_ST()
    bias = bias.contiguous();
    nonbatched_bias = nonbatched_bias.contiguous();
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous2")
    TIMER_ST()
    gating_w = gating_w.contiguous();
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous3")
    TIMER_ST()
    gating_b = gating_b.contiguous(); // self.num_head,self.value_dim(h, v) -> use in (b, h, q, v)
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous4")
    TIMER_ST()
    output_w = output_w.contiguous();
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous5")
    TIMER_ST()
    output_b = output_b.contiguous();
    TIMER_ED()
    TIMER_LOG("quan_gating:contiguous6")

    // 然后再：
    int64_t b = q_data.size(0), q = q_data.size(1), a = q_data.size(2);
    int64_t h = linear_q.size(0), c = linear_q.size(1); // ahc -> hca
    int64_t value_dim = linear_v.size(1), m_dim = linear_v.size(2);
    int64_t output_dim = output_w.size(1);

    assert((linear_v.size(2) == linear_k.size(2)) && "a_dim != m_dim");
    assert((c == value_dim) && "value_dim != key_dim");
    assert((bias.size(0) == b) && (bias.size(1) == 1) && (bias.size(2) == 1) && (bias.size(3) == q) && "bias_shape isn't (b, 1, 1, q)");

    int64_t off1 = h * q * q, off2 = q * q;
    std::cout << "batch_size:" << b << ", token_size(q):" << q << ", hidden_dim:(a)" << a << ", head_dim:" << h << ", channel_size(c):" << c
              << std::endl;

    TIMER_ST()
    auto broad_bias = torch::empty({b, h, q, q}, torch::dtype(torch::kFloat32));
    auto logits_bias_ptr = broad_bias.data_ptr<float>();
    auto bias_ptr = bias.data_ptr<float>();
    // CHECK_TENSOR_NO_NAN(broad_bias);
    if (nonbatched_bias.numel() != 0 && nonbatched_bias.size(0) > 0) {
        std::cout << "logits_bias = nonbatched_bias + bias " << std::endl;
        assert((nonbatched_bias.size(0) == h) && (nonbatched_bias.size(1) == q) && (nonbatched_bias.size(2) == q) &&
               "nonbatched_bias_shape isn't (h, q, q)");
        auto nonbatched_bias_ptr = nonbatched_bias.data_ptr<float>();
#pragma omp parallel for
        for (int64_t _b = 0; _b < b; ++_b) {
            for (int64_t _h = 0; _h < h; ++_h) {
                for (int64_t _q = 0; _q < q; ++_q) {
                    for (int64_t _c = 0; _c < q; _c += SVL_s) {
                        svbool_t pg = svwhilelt_b32(_c, q);
                        svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
                        svfloat32_t vec_nonbatched_bias = svld1(pg, nonbatched_bias_ptr + _h * q * q + _q * q + _c);
                        svfloat32_t add_vec = svadd_f32_z(pg, vec_bias, vec_nonbatched_bias);
                        svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, add_vec);
                    }
                }
            }
        }
    } else {
        std::cout << "logits_bias =  bias " << std::endl;
#pragma omp parallel for
        for (int64_t _b = 0; _b < b; ++_b) {
            for (int64_t _c = 0; _c < q; _c += SVL_s) {
                svbool_t pg = svwhilelt_b32(_c, q);
                svfloat32_t vec_bias = svld1(pg, bias_ptr + _b * q + _c);
                for (int64_t _h = 0; _h < h; ++_h) {
                    for (int64_t _q = 0; _q < q; ++_q) {
                        svst1(pg, logits_bias_ptr + _b * h * q * q + _h * q * q + _q * q + _c, vec_bias);
                    }
                }
            }
        }
    }
    // CHECK_TENSOR_NO_NAN(broad_bias);
    TIMER_ED()
    TIMER_LOG("quan_gating:expand_bias")
    if (q_data.dtype() == torch::kFloat16) {
        std::cout << "using fp16 logits cal" << std::endl;
        TIMER_ST()
        auto *q_data_ptr = (__fp16 *)q_data.data_ptr<at::Half>();
        auto *m_data_ptr = (__fp16 *)m_data.data_ptr<at::Half>();
        auto *linear_q_ptr = (__fp16 *)linear_q.data_ptr<at::Half>();
        auto *linear_k_ptr = (__fp16 *)linear_k.data_ptr<at::Half>();
        auto *linear_v_ptr = (__fp16 *)linear_v.data_ptr<at::Half>();
        auto *gating_w_ptr = (__fp16 *)gating_w.data_ptr<at::Half>();
        auto *output_w_ptr = (__fp16 *)output_w.data_ptr<at::Half>();
        auto *gating_b_ptr = (__fp16 *)gating_b.data_ptr<at::Half>(); // (self.num_head, self.value_dim)
        auto *output_b_ptr = (__fp16 *)output_b.data_ptr<at::Half>(); // output_dim -> q, output_dim
        TIMER_ED()
        TIMER_LOG("quan_gating:get_ptrs")

        TIMER_ST()
        //         auto output = torch::empty({b, q, output_dim}, torch::dtype(torch::kFloat16));
        //         auto *output_ptr = (__fp16 *)output.data_ptr<at::Half>();
        // #pragma omp parallel for collapse(2)
        //         for (int64_t _b = 0; _b < b; ++_b) {
        //             for (int64_t _q = 0; _q < q; ++_q) {
        //                 for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
        //                     svbool_t pg = svwhilelt_b16(_o, output_dim);
        //                     svfloat16_t vec_bias = svld1(pg, output_b_ptr + _o);
        //                     svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, vec_bias);
        //                 }
        //             }
        //         }

        // int OMP_NUM_THREADS = omp_get_max_threads();
        // int OMP_STEP = (b / OMP_NUM_THREADS)? (b / OMP_NUM_THREADS) * h : h;
        // std::cout << "OMP_NUM_THREADS = " << omp_get_max_threads() << ",OMP_STEP = " << OMP_STEP << std::endl;

        // #pragma omp parallel for collapse(2) schedule(static, h * OMP_STEP)
        // BlasSetNumThreads(h);
        // int nthreads = omp_get_max_threads();
        // std::vector<TimerStats> thread_stats(nthreads);
        // auto output_head = torch::empty({b, h, q, output_dim}, torch::dtype(torch::kFloat16));
        // auto *output_head_ptr = (__fp16 *)output_head.data_ptr<at::Half>();
        // auto weigth_avg = torch::empty({b, h, q, output_dim}, torch::dtype(torch::kFloat16));
        // auto *weigth_avg_base_ptr = (__fp16 *)weigth_avg.data_ptr<at::Half>();

        auto weighted_avg = torch::empty({b, h, q, value_dim}, torch::dtype(torch::kFloat16));
        auto *weighted_avg_ptr = (__fp16 *)weighted_avg.data_ptr<at::Half>();

#pragma omp parallel for collapse(2)
        for (int64_t _b = 0; _b < b; ++_b) {
            for (int64_t _h = 0; _h < h; ++_h) {
                // int tid = omp_get_thread_num();
                // TimerStats &stats = thread_stats[tid];
                // auto t1 = Clock::now();
                int64_t b_off = _b * q * a, h_off = _h * c * a;
                int64_t offset = _b * h * q * q + _h * q * q;
                auto bias_bh_ptr = logits_bias_ptr + offset;
                __fp16 *logits_bh_ptr = new __fp16[q * q];
                // logits: bqa, hca-> bhqc;  bhqc, bhqc->bhqq
                qk_softmax_kernel<__fp16>(q_data_ptr + b_off, linear_q_ptr + h_off, linear_k_ptr + h_off, logits_bh_ptr, bias_bh_ptr, q, a, c,
                                          key_dim);
                // stats.kernel_time += Duration(Clock::now() - t1).count();
                // auto t2 = Clock::now();
                // v: bka(m_data), hva(linear_v) -> bhqv
                // // weight_avg : bhqq(logits), bhqv(v) -> bhqv
                // // __fp16 *weighted_avg_ptr = new __fp16[q * value_dim];
                // // sme_gemm_kernel<false, true, false, false, false>(logits_bh_ptr, v_ptr,
                // //                                                   weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, q, value_dim,
                // q); cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f, logits_bh_ptr, q, v_ptr, value_dim, 0.0f,
                //             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);

                // cblas ver
                // __fp16 *v_ptr = new __fp16[q * value_dim];
                // cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, c, a, 1.0f, m_data_ptr + _b * q * a, a, linear_v_ptr + _h * value_dim * a,
                // a,
                //             0.0f, v_ptr, value_dim);
                // cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f, logits_bh_ptr, q, v_ptr, value_dim, 0.0f,
                //             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);

                /* pack input once */
                // __fp16 *q_data_packed = new __fp16[round_up(q, SVL_sx2) * round_up(a, 4)];
                __fp16 *q_data_packed = q_data_ptr + _b * q * a;
                int8_t* q_data_i8 = new int8_t[round_up(q, SVL_sx2) * round_up(a, 4)];
                float32_t *scales_q_data = new float32_t[round_up(q, SVL_sx2) / SVL_sx2];
                quan_per_block(q_data_packed, a, scales_q_data, q_data_i8, q, round_up(q, SVL_sx2), a, round_up(a, 4));
                // pack_from_row_major_no_sme(q_data_packed, q_data + _b * q * a, a, q, a);
                // sme_pack_fp16_SVLx4(q_data_packed, q_data_ptr + _b * q * a, a, q, a);
                // sme ver
                __fp16 *v_ptr = new __fp16[round_up(q, SVL_sx2) * round_up(value_dim, SVL_sx2)];
                // packA packB restopack transA transB
                // sme_gemm_kernel<false, false, false, false, PackPolicy::PackColMajor, false, true>(
                //     m_data_ptr + _b * q * a, linear_v_ptr + _h * value_dim * a, v_ptr, q, value_dim, a);
                // sme_gemm_kernel<false, false, false, false, PackPolicy::PackColMajor, false, true>(q_data_packed, linear_v_ptr + _h * value_dim *
                // a,
                //                                                                                    v_ptr, q, value_dim, a);
                // sme_gemm_kernel<false, false, true, true, PackPolicy::NoPack, false, false>(
                //     logits_bh_ptr, v_ptr, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, q, value_dim, q);

                sme_gemm_kernel_tiled<false, false, false, false, PackPolicy::PackColMajor, false, true /*transB*/>(
                    q_data_i8, a, scales_q_data, linear_v_ptr + _h * value_dim * a, a, v_ptr, value_dim, q, value_dim, a);
                delete [] q_data_i8;
                delete [] scales_q_data;
                // sme_gemm_kernel_tiled<false, false, false, false, PackPolicy::PackColMajor, false, true /*transB*/>(
                //     q_data_packed, a, linear_v_ptr + _h * value_dim * a, a, v_ptr, value_dim, q, value_dim, a);
                sme_gemm_kernel_tiled<false, false, true, true, PackPolicy::NoPack, false, false>(
                    logits_bh_ptr, q, v_ptr, value_dim, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim, q, value_dim, q);
                // cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, q, value_dim, q, 1.0f, logits_bh_ptr, q, v_ptr, value_dim, 0.0f,
                //             weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim);
                delete[] v_ptr;
                delete[] logits_bh_ptr;
                auto gate_values_ptr = new __fp16[q * value_dim];
                // sme_gemm_kernel<false, false, PackPolicy::NoPack, false, true>(q_data_ptr + _b * q * a, gating_w_ptr + _h * value_dim * a,
                //                                                                gate_values_ptr, q, value_dim, a);
                // sme_gemm_kernel<false, false, false, false, PackPolicy::NoPack, false, true>(q_data_packed, gating_w_ptr + _h * value_dim * a,
                //                                                                              gate_values_ptr, q, value_dim, a);
                // cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, value_dim, a, 1.0f, q_data_ptr + _b * q * a, a,
                //             gating_w_ptr + _h * value_dim * a, a, 0.0f, gate_values_ptr, value_dim);
                sme_gemm_kernel_tiled<false, false, false, false, PackPolicy::NoPack, false, true>(
                    q_data_packed, a, gating_w_ptr + _h * value_dim * a, a, gate_values_ptr, value_dim, q, value_dim, a);
                for (int64_t _q = 0; _q < q; ++_q) {
                    for (int64_t _v = 0; _v < value_dim; _v += SVL_sx2) {
                        svbool_t pg = svwhilelt_b16(_v, value_dim);
                        svfloat16_t vec = svld1(pg, gate_values_ptr + _q * value_dim + _v);
                        svfloat16_t vec_bias = svld1(pg, gating_b_ptr + _h * value_dim + _v);
                        svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
                        res = sv_sigmoid<svfloat16_t>(res);
                        svfloat16_t weighted_avg_vec =
                            svld1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v);
                        res = svmul_f16_z(pg, res, weighted_avg_vec);
                        svst1(pg, weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim + _q * value_dim + _v, res);
                    }
                }
                delete[] gate_values_ptr;
                // delete [] q_data_packed;
            }
        }
        // output = torch.einsum('bhqv,hov->bqo', weighted_avg, self.output_w) + self.output_b
        auto output = torch::zeros({b, q, output_dim}, torch::dtype(torch::kFloat16));
        auto *output_ptr = (__fp16 *)output.data_ptr<at::Half>();
#pragma omp parallel for
        for (int64_t _b = 0; _b < b; ++_b) {
            for (int64_t _h = 0; _h < h; ++_h) {
                cblas_hgemm(CblasRowMajor, CblasNoTrans, CblasTrans, q, output_dim, value_dim, 1.0f,
                            weighted_avg_ptr + _b * h * q * value_dim + _h * q * value_dim, value_dim, output_w_ptr + _h * output_dim * value_dim,
                            value_dim, 1.0f, output_ptr + _b * q * output_dim, output_dim);
            }
            for (int64_t _q = 0; _q < q; ++_q) {
                for (int64_t _o = 0; _o < output_dim; _o += SVL_sx2) {
                    svbool_t pg = svwhilelt_b16(_o, output_dim);
                    svfloat16_t vec = svld1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o);
                    svfloat16_t vec_bias = svld1(pg, output_b_ptr + _o);
                    svfloat16_t res = svadd_f16_z(pg, vec, vec_bias);
                    svst1(pg, output_ptr + _b * q * output_dim + _q * output_dim + _o, res);
                }
            }
        }
        return output;
    } else if (q_data.dtype() == torch::kFloat32) {
        std::cerr << "unimplemented q_data.dtype() == torch::kFloat32" << std::endl;
    }
}
