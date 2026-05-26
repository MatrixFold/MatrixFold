#pragma once
#include <arm_sme.h>
#include <arm_sve.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sys/time.h>
#include <type_traits>
#include <utility>
#include <vector>

inline uint32_t map0123_to_0213(uint32_t x) { return ((x & 1) << 1) | ((x >> 1) & 1); }
template <typename T>
uint32_t za_map(uint32_t x)
{
    return x;
    // if constexpr (std::is_same_v<T, __fp16>)
    // {
    //     return x;
    // }
    // else if constexpr (std::is_same_v<T, int8_t>)
    // {
    //     return map0123_to_0213(x % 4) + x / 4 * 4;
    // }
    // else
    // {
    //     static_assert(std::is_same_v<T, void>, "Unsupported type for za_map");
    // }
}
struct ElementWiseBase
{
    void *arg1;
    ElementWiseBase(void *arg1)
    : arg1(arg1)
    {
    }
    void *step_M() const { return arg1; }
    void *step_N() const { return arg1; }
};
template <typename T>
using _sv_t = decltype(svld1(svptrue_b64(), (T *)nullptr));

template <typename T>
auto _sv32_helper()
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, __fp16>)
    {
        return float(0);
    }
    else if constexpr (std::is_integral_v<T>)
    {
        return int32_t(0);
    }
    else
    {
        static_assert(std::is_same_v<T, void>, "Unsupported type for _sv32_helper");
    }
}

template <typename T>
using _sv32_t = _sv_t<decltype(_sv32_helper<T>())>;

template <int KEEP, int level = 1>
static inline void __attribute__((always_inline)) prefetch(const void *data) __arm_streaming_compatible
{
    if constexpr (level == 1)
    {
        if constexpr (KEEP)
        {
            __asm__ __volatile__("prfm PLDL1KEEP, [%[data], #256]         \n\t" ::[data] "r"(data));
        }
        else
        {
            __asm__ __volatile__("prfm PLDL1STRM, [%[data], #256]         \n\t" ::[data] "r"(data));
        }
    }
    else
    {
        if constexpr (KEEP)
        {
            __asm__ __volatile__("prfm PLDL2KEEP, [%[data], #256]         \n\t" ::[data] "r"(data));
        }
        else
        {
            __asm__ __volatile__("prfm PLDL2STRM, [%[data], #256]         \n\t" ::[data] "r"(data));
        }
    }
}
inline int64_t div_up(int64_t x, int64_t y) { return (x + y - 1) / y; }
inline int64_t round_up(int64_t x, int64_t y) { return div_up(x, y) * y; }
#define FORCE_INLINE __attribute__((always_inline))
template <class>
struct always_false : std::false_type
{
};

#define SVE_STATE

template <typename T>
svbool_t svwhile_lt(int i, int len) SVE_STATE
{
    if constexpr (sizeof(T) == 2)
    {
        return svwhilelt_b16(i, len);
    }
    else if constexpr (sizeof(T) == 1)
    {
        return svwhilelt_b8(i, len);
    }
    else if constexpr (sizeof(T) == 4)
    {
        return svwhilelt_b32(i, len);
    }
    else if constexpr (sizeof(T) == 8)
    {
        return svwhilelt_b64(i, len);
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled type");
    }
}
template <typename T>
void print(T *C, int M, int N)
{
    std::cout << "-------------------------------" << std::endl;
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            std::cout << (float)C[i * N + j] << " ";
        }
        std::cout << std::endl;
    }
}

// inline void print_fp32(svfloat32_t v)
// {
//     float buf[16];
//     svst1(svptrue_b8(), buf, v);
//     std::cout << "fp32: ";
//     for (int i = 0; i < 16; ++i)
//     {
//         std::cout << buf[i] << " ";
//     }
//     std::cout << "\n";
// }
// inline void print_fp16(svfloat16_t v)
// {
//     float16_t buf[32];
//     svst1(svptrue_b8(), buf, v);
//     std::cout << "fp16: ";
//     for (int i = 0; i < 32; ++i)
//     {
//         std::cout << buf[i] << " ";
//     }
//     std::cout << "\n";
// }
// inline void print_sv(svint8_t v)
// {
//     int8_t buf[64];
//     svst1(svptrue_b8(), buf, v);
//     std::cout << "int8: ";
//     for (int i = 0; i < 64; ++i)
//     {
//         std::cout << (int)buf[i] << " ";
//     }
//     std::cout << "\n";
// }
template <typename T>
constexpr uint64_t svcnt() SVE_STATE
{
    if constexpr (sizeof(T) == 2)
    {
        return 32;
    }
    else if constexpr (sizeof(T) == 1)
    {
        return 64;
    }
    else if constexpr (sizeof(T) == 4)
    {
        return 16;
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled type");
    }
}
// template <typename T>
// uint64_t svcnt() SVE_STATE
// {
//     if constexpr (sizeof(T) == 2)
//     {
//         return svcnth();
//     }
//     else if constexpr (sizeof(T) == 1)
//     {
//         return svcntb();
//     }
//     else if constexpr (sizeof(T) == 4)
//     {
//         return svcntw();
//     }
//     else
//     {
//         static_assert(always_false<T>::value, "Unhandled type");
//     }
// }
template <typename T>
uint64_t way()
{
    if constexpr (std::is_same_v<__fp16, T> || std::is_same_v<__bf16, T>)
    {
        return 2;
    }
    else if constexpr (std::is_same_v<int8_t, T>)
    {
        return 4;
    }
    else if constexpr (std::is_same_v<T, float>)
    {
        return 1;
    }
    else
    {
        static_assert(always_false<T>::value, "unsupported type");
    }
}
enum FORMAT_MODE
{
    M_TILE,
    N_TILE,
    ROW_MAJOR,
};
#define SME_STATE __arm_streaming __arm_inout("za")
template <std::size_t... Is>
__attribute__((always_inline)) constexpr void loop(std::index_sequence<Is...>, auto &&f) SME_STATE
{
    (f.template operator()<Is>(), ...);
}

// template <class F, class... Args, std::size_t... Is>
// __attribute__((always_inline)) constexpr void loop(std::index_sequence<Is...>, F &&f, Args &&...args) SME_STATE
// {
//     ((void)f.template operator()<Is>(std::forward<Args>(args)...), ...);
// }

#define CONSTEXPR_FOR_BEGIN(ITER, RANGE)                                                                               \
    loop(std::make_index_sequence<RANGE>{}, [=]<size_t ITER>() SME_STATE __attribute__((always_inline))                \
    {
#define CONSTEXPR_FOR_END                                                                                              \
    }                                                                                                                  \
    );
#define CONSTEXPR_FOR_MAX_BEGIN(ITER, RANGE)                                                                               \
    loop(std::make_index_sequence<RANGE>{}, [=, &reduce_max_value]<size_t ITER>() SME_STATE __attribute__((always_inline))                \
    {
#define CONSTEXPR_FOR_MAX_END                                                                                          \
    }                                                                                                                  \
    );
// #define CONSTEXPR_FOR_MAX_BEGIN(ITER, RANGE)                                                                                        \
//     loop(std::make_index_sequence<RANGE>{}, [=]<size_t ITER>(svfloat32_t reduce_max_value) SME_STATE __attribute__((always_inline))                \
//     {
// #define CONSTEXPR_FOR_MAX_END                                                                                          \
//     }                                                                                                                  \
//     );

// #define CONSTEXPR_FOR_MAX_BEGIN(ITER, RANGE, RM_NAME)                                                                  \
//     loop(std::make_index_sequence<RANGE>{}, \
//          [=]<size_t ITER>(svfloat16_t& RM_NAME) SME_STATE __attribute__((always_inline)) {
// #define CONSTEXPR_FOR_MAX_END(RM_EXPR)                                                                                 \
//     }, RM_EXPR );

template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T>
int64_t in_tile_offset(int64_t i, int64_t j, int64_t k, int64_t in_block_m, int64_t in_block_n, int64_t ldc) SVE_STATE
{
    if constexpr (mode == M_TILE)
    {
        return j * svcnt<int>() * svcnt<int>() * za_tile_M + k * svcnt<int>() * za_tile_M + i * svcnt<int>() * 2;
    }
    else if constexpr (mode == N_TILE)
    {
        return i * svcnt<int>() * svcnt<int>() * za_tile_N + k * svcnt<int>() * za_tile_N + j * svcnt<int>() * 2;
    }
    else if constexpr (mode == ROW_MAJOR)
    {
        static_assert(za_tile_N == 2, "za_tile_N must be 2 in ROW_MAJOR");
        return (i * svcnt<int>() + k + j) * ldc;
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
    }
}

template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T>
int64_t tile_offset(int64_t i, int64_t j, int64_t M, int64_t ldc) SVE_STATE
{
    if constexpr (mode == M_TILE)
    {
        return i * za_tile_M * svcnt<int>() * round_up(ldc, way<T>()) +
               j * za_tile_N * svcnt<int>() * za_tile_M * svcnt<int>();
    }
    else if constexpr (mode == N_TILE)
    {
        return j * za_tile_N * svcnt<int>() * round_up(M, way<T>()) +
               i * za_tile_M * svcnt<int>() * za_tile_N * svcnt<int>();
    }
    else if constexpr (mode == ROW_MAJOR)
    {
        return i * za_tile_M * svcnt<int>() * ldc + j * za_tile_N * svcnt<int>();
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
    }
}

template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T>
svbool_t tile_predicate(int64_t i, int64_t j, int64_t in_block_m, int64_t in_block_n) SVE_STATE
{
    if constexpr (mode == M_TILE)
    {
        return svwhile_lt<T>(i * svcnt<int>(), in_block_m * 2);
    }
    else if constexpr (mode == N_TILE)
    {
        return svwhile_lt<T>(j * svcnt<int>(), in_block_n * 2);
    }
    else if constexpr (mode == ROW_MAJOR)
    {
        return svwhile_lt<T>(j * svcnt<int>(), in_block_n * 2);
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
    }
}
template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T>
bool is_tile_valid(int64_t i, int64_t j, int64_t k, int64_t in_block_m, int64_t in_block_n) SVE_STATE
{
    if constexpr (mode == M_TILE)
    {
        return (j * svcnt<int>() + k < in_block_n);
    }
    else if constexpr (mode == N_TILE)
    {
        return (i * svcnt<int>() + k < in_block_m);
    }
    else if constexpr (mode == ROW_MAJOR)
    {
        return (i * svcnt<int>() + j + k < in_block_m);
    }
    else
    {
        static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
    }
}

template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T>
void load_C_M_tile(const T *C, T alpha, T beta, int64_t ldc, int64_t in_block_m, int64_t in_block_n) SME_STATE
{
    // svbool_t pm0 = svwhile_lt<T>(0, in_block_m * 2);
    // svbool_t pm1 = svwhile_lt<T>(svcnt<int>() * 2, in_block_m * 2);
    static_assert(za_tile_M == 2, "load only support za_tile_M == 2");
    if (beta == 0)
    {
        svzero_za();
        return;
    }
    const T coe = beta / alpha;
    CONSTEXPR_FOR_BEGIN(i, za_tile_M)
    CONSTEXPR_FOR_BEGIN(j, za_tile_N)
    svbool_t pm0 = tile_predicate<za_tile_M, za_tile_N, mode, T>(i, j, in_block_m, in_block_n);
    // loop(std::make_index_sequence<za_tile_M>{}, [&]<size_t i>() SME_STATE {
    // loop(std::make_index_sequence<za_tile_N / 2>{}, [&]<size_t j>() SME_STATE {
#pragma "GCC" unroll(4)
    for (int k = 0; k < svcnt<int>(); k += 2)
    {
        if (!is_tile_valid<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n))
        {
            break;
        }
        _sv32_t<T> c_32_0, c_32_1, c_32_2, c_32_3;
        // auto c0 = svld1(pm, C + i * svcnt<int>() * svcnt<int>() * 2 + j *
        // svcnt<int>() + k * svcnt<int>() * 2); svfloat32_t c0_32_0 =
        // svcvt_f32_z(pm, c0); svfloat32_t c0_32_1 = svcvtlt_f32_x(pm, c0); auto c0
        // = svld1(pm0, C + j * svcnt<int>() * svcnt<int>() * za_tile_M + k *
        // svcnt<int>() * za_tile_M);
        if constexpr (std::is_same_v<__fp16, T>)
        {
            if constexpr (mode == ROW_MAJOR)
            {
                pm0 = svwhile_lt<T>(0, in_block_n);
            }
            auto c0 =
                svld1(pm0, C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc));
            // auto c1 =
            //     svld1(pm1, C + j * svcnt<int>() * svcnt<int>() * za_tile_M + k *
            //     svcnt<int>() * za_tile_M + svcnt<T>());
            if (coe != 1)
            {
                c0 = svmul_m(pm0, c0, coe);
                // c1 = svmul_m(pm1, c1, beta / alpha);
            }
            c_32_0 = svcvt_f32_m(c_32_0, pm0, c0);
            c_32_1 = svcvtlt_f32_m(c_32_1, pm0, c0);
        }
        else if constexpr (std::is_same_v<float, T>)
        {
            if constexpr (mode == M_TILE || mode == N_TILE)
            {
                auto c0 =
                    svld2(pm0, C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc));
                c_32_0 = svget2(c0, 0);
                c_32_1 = svget2(c0, 1);
            }
            else if constexpr (mode == ROW_MAJOR)
            {
                c_32_0 = svld1(svwhile_lt<T>(0, in_block_n),
                               C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc));
                c_32_1 = svld1(svwhile_lt<T>(svcnt<T>(), in_block_n),
                               C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc) +
                                   svcnt<int>());
            }
            if (beta / alpha != 1)
            {
                c_32_0 = svmul_m(svptrue_b8(), c_32_0, beta / alpha);
                c_32_1 = svmul_m(svptrue_b8(), c_32_1, beta / alpha);
            }
        }
        // c_32_2 = svcvt_f32_m(c_32_2, pm1, c1);
        // c_32_3 = svcvtlt_f32_m(c_32_3, pm1, c1);
        // if (beta / alpha != 1)
        // {
        //     c_32_0 = svmul_m(pm, c_32_0, beta / alpha);
        //     c_32_1 = svmul_m(pm, c_32_1, beta / alpha);
        //     c_32_2 = svmul_m(pm, c_32_2, beta / alpha);
        //     c_32_3 = svmul_m(pm, c_32_3, beta / alpha);
        // }
        if constexpr (mode == M_TILE)
        {
            svwrite_ver_za32_m(i * za_tile_N + j, k, pm0, c_32_0);
            svwrite_ver_za32_m(i * za_tile_N + j, k + 1, pm0, c_32_1);
        }
        else if constexpr (mode == N_TILE)
        {
            svwrite_hor_za32_m(i * za_tile_N + j, k, pm0, c_32_0);
            svwrite_hor_za32_m(i * za_tile_N + j, k + 1, pm0, c_32_1);
        }
        else if constexpr (mode == ROW_MAJOR)
        {
            svbool_t pn0, pn1;
            if constexpr (std::is_same_v<T, __fp16>)
            {
                pn0 = svwhile_lt<int>(0, div_up(in_block_n, 2));
                pn1 = svwhile_lt<int>(0, in_block_n / 2);
            }
            else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, int>)
            {
                pn0 = svwhile_lt<int>(0, in_block_n);
                pn1 = svwhile_lt<int>(svcnt<int>(), in_block_n);
            }
            else
            {
                static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
            }
            svwrite_hor_za32_m(i * za_tile_N, k + j, pn0, c_32_0);
            svwrite_hor_za32_m(i * za_tile_N + 1, k + j, pn1, c_32_1);
        }
        else
        {
            static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
        }
        // svwrite_ver_za32_m((i + 1) * za_tile_N + j, k, pm1, c_32_2);
        // svwrite_ver_za32_m((i + 1) * za_tile_N + j, k + 1, pm1, c_32_3);
    }
    // });
    // });
    CONSTEXPR_FOR_END
    CONSTEXPR_FOR_END
}

template <int za_tile_M,
          int za_tile_N,
          FORMAT_MODE mode,
          typename T,
          typename T_INPUT,
          typename element_wise,
          bool reduce_max = false>
float32_t
store_C_M_tile(T *C, float alpha, float beta, int64_t ldc, int64_t in_block_m, int64_t in_block_n, void *arg1) SME_STATE
{
    // svbool_t pm1 = svwhile_lt<T>(svcnt<int>() * 2, in_block_m * 2);
    static_assert(za_tile_M == 2, "store only support za_tile_M == 2");
    using sv_t = decltype(svld1(svptrue_b64(), C));
    svfloat16_t reduce_max_value;
    if constexpr (reduce_max)
    {
        reduce_max_value = svdup_f16(-65504.0f);
    }
    // __fp16 reduce_max_value = -65504.0f;

    // CONSTEXPR_FOR_BEGIN(i, za_tile_M)
    // CONSTEXPR_FOR_BEGIN(j, za_tile_N)
    CONSTEXPR_FOR_MAX_BEGIN(i, za_tile_M)
    CONSTEXPR_FOR_MAX_BEGIN(j, za_tile_N)
    svbool_t pm0 = tile_predicate<za_tile_M, za_tile_N, mode, T>(i, j, in_block_m, in_block_n);
#pragma "GCC" unroll(4)
    for (int k = 0; k < svcnt<int>(); k += 2)
    {
        if (!is_tile_valid<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n))
        {
            break;
        }
        _sv32_t<T_INPUT> c_32_0, c_32_1, c_32_2, c_32_3;
        if constexpr (mode == M_TILE)
        {
            c_32_0 = svread_ver_za32_m(c_32_0, pm0, i * za_tile_N + j, za_map<T_INPUT>(k));
            c_32_1 = svread_ver_za32_m(c_32_1, pm0, i * za_tile_N + j, za_map<T_INPUT>(k + 1));
            // c_32_2 = svread_ver_za32_m(c_32_1, pm1, (i + 1) * za_tile_N + j, k);
            // c_32_3 = svread_ver_za32_m(c_32_1, pm1, (i + 1) * za_tile_N + j, k +
            // 1);
        }
        else if constexpr (mode == N_TILE)
        {
            // c_32_0 = svread_hor_za32_m(c_32_0, pm0, i * za_tile_N + j, k);
            // c_32_1 = svread_hor_za32_m(c_32_1, pm0, i * za_tile_N + j, k + 1);
            c_32_0 = svread_hor_za32_m(c_32_0, pm0, i * za_tile_N + j, za_map<T_INPUT>(k));
            c_32_1 = svread_hor_za32_m(c_32_1, pm0, i * za_tile_N + j, za_map<T_INPUT>(k + 1));
        }
        else if constexpr (mode == ROW_MAJOR)
        {
            pm0 = svwhile_lt<T>(0, in_block_n);
            svbool_t pn0, pn1;
            if constexpr (std::is_same_v<T, __fp16>)
            {
                pn0 = svwhile_lt<int>(0, div_up(in_block_n, 2));
                pn1 = svwhile_lt<int>(0, in_block_n / 2);
            }
            else if constexpr (std::is_same_v<T, float> || std::is_same_v<T, int>)
            {
                pn0 = svwhile_lt<int>(0, in_block_n);
                pn1 = svwhile_lt<int>(svcnt<int>(), in_block_n);
            }
            else if constexpr (std::is_same_v<T, int8_t>)
            {
                pn0 = svwhile_lt<int>(0, div_up(in_block_n, 4));
                pn1 = svwhile_lt<int>(0, in_block_n / 4);
            }
            else
            {
                static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
            }
            // pm0 = svptrue_b8();
            // auto pm1 = svptrue_b8();
            c_32_0 = svread_hor_za32_m(c_32_0, pn0, i * za_tile_N, k + j);
            c_32_1 = svread_hor_za32_m(c_32_1, pn1, i * za_tile_N + 1, k + j);
        }
        else
        {
            static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
        }
        if constexpr (std::is_same_v<__fp16, T>)
        {
            sv_t c0, c1;
            if constexpr (std::is_same_v<__fp16, T_INPUT>)
            {
                if (alpha != 1)
                {
                    c_32_0 = svmul_m(pm0, c_32_0, alpha);
                    c_32_1 = svmul_m(pm0, c_32_1, alpha);
                    // c1 = svmul_m(pm1, c1, alpha);
                }
                c_32_0 = svmin_m(svptrue_b8(), c_32_0, 65504.0f);
                c_32_1 = svmin_m(svptrue_b8(), c_32_1, 65504.0f);
                c_32_0 = svmax_m(svptrue_b8(), c_32_0, -65504.0f);
                c_32_1 = svmax_m(svptrue_b8(), c_32_1, -65504.0f);
            }
            if constexpr (std::is_same_v<T_INPUT, __fp16>)
            {
                c0 = svcvt_f16_m(c0, pm0, c_32_0);
                c0 = svcvtnt_f16_m(c0, pm0, c_32_1);
                if constexpr (!std::is_same_v<void, element_wise>)
                {
                    c0 = element_wise(arg1)(c0);
                }
            }
            else if constexpr (std::is_same_v<T_INPUT, int8_t>)
            {
                svfloat32_t c_f32_0;
                c_f32_0 = svcvt_f32_m(c_f32_0, pm0, c_32_0);
                svfloat32_t c_f32_1;
                c_f32_1 = svcvt_f32_m(c_f32_1, pm0, c_32_1);
                if constexpr (!std::is_same_v<void, element_wise>)
                {
                    c_f32_0 = element_wise(arg1)(c_f32_0);
                    c_f32_1 = element_wise(arg1)(c_f32_1);
                }
                if (alpha != 1)
                {
                    c_f32_0 = svmul_m(pm0, c_f32_0, alpha);
                    c_f32_1 = svmul_m(pm0, c_f32_1, alpha);
                    // c1 = svmul_m(pm1, c1, alpha);
                }
                c_32_0 = svmin_m(svptrue_b8(), c_32_0, 65504.0f);
                c_32_1 = svmin_m(svptrue_b8(), c_32_1, 65504.0f);
                c_32_0 = svmax_m(svptrue_b8(), c_32_0, -65504.0f);
                c_32_1 = svmax_m(svptrue_b8(), c_32_1, -65504.0f);

                // svfloat32_t c_max_value = svdup_f32(-65504.0f);

                // std::cout << "hear" <<std::endl;
                // reduce_max_value = svmax_m(svptrue_b8(), reduce_max_value, c_f32_0);

                // c_max_value = svmax_m(svptrue_b8(), c_max_value, c_f32_0);
                // c_max_value = svmax_m(svptrue_b8(), c_max_value, c_f32_1);

                // reduce_max_value = std::max(reduce_max_value, svmaxv(svptrue_b8(), c_max_value));

                c0 = svcvt_f16_m(c0, pm0, c_f32_0);
                c0 = svcvtnt_f16_m(c0, pm0, c_f32_1);
            }
            // c1 = svcvt_f16_m(c1, pm1, c_32_2);
            // c1 = svcvtnt_f16_m(c1, pm1, c_32_3);
            if constexpr (std::is_same_v<T_INPUT, int8_t>)
            {
                if (beta != 0)
                {
                    auto c0_bias = svld1(
                        pm0, C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc));
                    if (beta != 1)
                    {
                        c0_bias = svmul_m(pm0, c0_bias, beta);
                    }
                    c0 = svadd_z(pm0, c0_bias, c0);
                }
            }
            reduce_max_value = svmax_m(svptrue_b8(), reduce_max_value, svabs_f16_z(svptrue_b8(), c0));
            // reduce_max_value = std::max(reduce_max_value, svmaxv(svptrue_b8(), c0));

            svstnt1(pm0, C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc), c0);
            // print(C, 64, 64);
        }
        else if constexpr (std::is_same_v<float, T> || std::is_same_v<int, T>)
        {
            if (alpha != 1)
            {
                c_32_0 = svmul_m(svptrue_b8(), c_32_0, alpha);
                c_32_1 = svmul_m(svptrue_b8(), c_32_1, alpha);
            }
            if constexpr (mode == M_TILE || mode == N_TILE)
            {
                auto c0 = svcreate2(c_32_0, c_32_1);
                svst2(pm0, C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc), c0);
            }
            else
            {
                svst1(svwhile_lt<T>(0, in_block_n),
                      C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc),
                      c_32_0);
                svst1(svwhile_lt<T>(svcnt<T>(), in_block_n),
                      C + in_tile_offset<za_tile_M, za_tile_N, mode, T>(i, j, k, in_block_m, in_block_n, ldc) +
                          svcnt<int>(),
                      c_32_1);
            }
            // print(C, 64, 64);
        }
        else
        {
            static_assert(always_false<T>::value, "Unhandled type");
        }
        // std::cout << "c offset: " << in_tile_offset<za_tile_M, za_tile_N, mode,
        // T>(i, j, k, in_block_m, in_block_n, ldc)
        //           << std::endl;
        // // svstnt1(
        // //     pm0, C + j * svcnt<int>() * svcnt<int>() * za_tile_M + k *
        // svcnt<int>() * za_tile_M + i * svcnt<T>(), c0);
        // // svstnt1(pm1, C + j * svcnt<int>() * svcnt<int>() * za_tile_M + k *
        // svcnt<int>() * za_tile_M + svcnt<T>(), c1); print(C, 64, 64);
    }
    CONSTEXPR_FOR_MAX_END
    CONSTEXPR_FOR_MAX_END
    if constexpr (reduce_max)
    {
        return static_cast<__fp16>(svmaxv(svptrue_b8(), reduce_max_value));
        // return static_cast<__fp16>(reduce_max_value);
        // return 0;
    }
    else
    {
        return 0;
    }
}
template <typename T>
void gemm_kernel_1x4(const T *A, const T *B, int64_t K, svbool_t pm, svbool_t pn) SME_STATE
{
    for (int i = 0; i < K; ++i)
    {
        auto a0 = svld1(pm, A + i * svcnth());
        auto b0 = svld1(pn, B + i * svcnth() * 4 + 0 * svcnth());
        auto b1 = svld1(pn, B + i * svcnth() * 4 + 1 * svcnth());
        auto b2 = svld1(pn, B + i * svcnth() * 4 + 2 * svcnth());
        auto b3 = svld1(pn, B + i * svcnth() * 4 + 3 * svcnth());
        svmopa_za32_m(0, pm, pn, a0, b0);
        svmopa_za32_m(1, pm, pn, a0, b1);
        svmopa_za32_m(2, pm, pn, a0, b2);
        svmopa_za32_m(3, pm, pn, a0, b3);
    }
}
template <FORMAT_MODE mode, typename T, typename O>
void gemm_kernel_2x2(const T *A, const T *B, int64_t K, svbool_t pm, svbool_t pn) SME_STATE
{
    constexpr int prefetch_distance = 2;

#pragma unroll 4
    for (int i = 0; i < K; ++i)
    {
        // if constexpr (mode == M_TILE || mode == N_TILE || (mode == ROW_MAJOR &&
        // std::is_same_v<O, float>))
        // {
        //     if (i + prefetch_distance < K)
        //     {
        //         __builtin_prefetch(A + (i + prefetch_distance) * svcnt<T>() * 2,
        //         0, 3);
        //         __builtin_prefetch(B + (i + prefetch_distance) * svcnt<T>() * 2 +
        //         0 * svcnt<T>(), 0, 3);
        //         __builtin_prefetch(B + (i + prefetch_distance) * svcnt<T>() * 2 +
        //         1 * svcnt<T>(), 0, 3);
        //     }
        // }
        // auto a = svld2(pm, A + i * svcnt<T>() * 2);
        auto a0 = svld1(pm, A + i * svcnt<T>() * 2);
        auto a1 = svld1(pm, A + i * svcnt<T>() * 2 + svcnt<T>());
        using sv_t = decltype(a0);
        // auto a0 = svget2(a, 0);
        // auto a1 = svget2(a, 1);
        // auto b_32 = svld2(pm, (float *)(B + i * svcnt<T>() * 2));
        sv_t b0, b1;
        if constexpr (mode == M_TILE || mode == N_TILE || (mode == ROW_MAJOR && sizeof(O) == 4))
        {
            b0 = svld1(pn, B + i * svcnt<T>() * 2 + 0 * svcnt<T>());
            b1 = svld1(pn, B + i * svcnt<T>() * 2 + 1 * svcnt<T>());
        }
        else if constexpr (mode == ROW_MAJOR && std::is_same_v<O, __fp16> && std::is_same_v<T, __fp16>)
        {
            auto b_32 = svld2(pn, (float *)(B + i * svcnt<T>() * 2));
            b0 = svreinterpret_f16(svget2(b_32, 0));
            b1 = svreinterpret_f16(svget2(b_32, 1));
        }
        else if constexpr (mode == ROW_MAJOR && std::is_same_v<O, __fp16> && std::is_same_v<T, int8_t>)
        {
            auto b_32 = svld2(pn, (float *)(B + i * svcnt<T>() * 2));
            b0 = svreinterpret_s8(svget2(b_32, 0));
            b1 = svreinterpret_s8(svget2(b_32, 1));
        }
        else
        {
            static_assert(always_false<T>::value, "Unhandled FORMAT_MODE");
        }
        // prefetch<1>(A + (i + 1) * svcnt<T>() * 2);
        // prefetch<1>(B + (i + 1) * svcnt<T>() * 2);
        // auto b0_32 = svget2(b_32, 0);
        // auto b1_32 = svget2(b_32, 1);
        // auto b0 = svreinterpret_f16(b0_32);
        // auto b1 = svreinterpret_f16(b1_32);
        // print_sv(a0);
        // print_sv(a1);
        // print_sv(b0);
        // print_sv(b1);
        // print_fp16(a0);
        // print_fp16(a1);
        // print_fp16(b0);
        // print_fp16(b1);
        svmopa_za32_m(0, pm, pn, a0, b0);
        svmopa_za32_m(1, pm, pn, a0, b1);
        svmopa_za32_m(2, pm, pn, a1, b0);
        svmopa_za32_m(3, pm, pn, a1, b1);

        svfloat32_t c_32_0;
        // std::cout << "in kernel: ";
        // c_32_0 = svread_hor_za32_m(c_32_0, pm, 0, i);
        // float buf[16];
        // svst1(svptrue_b8(), buf, c_32_0);
        // for (int j = 0; j < 16; ++j)
        // {
        //     std::cout << buf[j] << " ";
        // }
        // std::cout << "\n";
    }
}
template <typename T>
void gemm_kernel_2x1(const T *A, const T *B, int64_t K, svbool_t pm, svbool_t pn) SME_STATE
{
    for (int i = 0; i < K; ++i)
    {
        // auto a = svld2(pm, A + i * svcnt<T>() * 2);
        auto a0 = svld1(pm, A + i * svcnt<T>() * 2);
        auto a1 = svld1(pm, A + i * svcnt<T>() * 2 + svcnt<T>());
        // auto a0 = svget2(a, 0);
        // auto a1 = svget2(a, 1);
        // auto b_32 = svld2(pm, (float *)(B + i * svcnt<T>() * 2));
        auto b0 = svld1(pn, B + i * svcnt<T>());
        // auto b0_32 = svget2(b_32, 0);
        // auto b1_32 = svget2(b_32, 1);
        // auto b0 = svreinterpret_f16(b0_32);
        // auto b1 = svreinterpret_f16(b1_32);
        // print_fp16(a0);
        // print_fp16(a1);
        // print_fp16(b0);
        // print_fp16(b1);
        svmopa_za32_m(0, pm, pn, a0, b0);
        svmopa_za32_m(1, pm, pn, a1, b0);

        svfloat32_t c_32_0;
        // std::cout << "in kernel: ";
        // c_32_0 = svread_hor_za32_m(c_32_0, pm, 0, i);
        // float buf[16];
        // svst1(svptrue_b8(), buf, c_32_0);
        // for (int j = 0; j < 16; ++j)
        // {
        //     std::cout << buf[j] << " ";
        // }
        // std::cout << "\n";
    }
}
template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T, typename O>
void gemm_kernel(const T *A, const T *B, int64_t K, svbool_t pm, svbool_t pn) SME_STATE
{
    if constexpr (za_tile_M == 1 && za_tile_N == 4)
    {
        gemm_kernel_1x4(A, B, K, pm, pn);
        static_assert(mode != ROW_MAJOR, "1x4 kernel only support M_TILE and N_TILE");
    }
    else if constexpr (za_tile_M == 2 && za_tile_N == 2)
    {
        gemm_kernel_2x2<mode, T, O>(A, B, K, pm, pn);
    }
    else if constexpr (za_tile_M == 2 && za_tile_N == 1)
    {
        gemm_kernel_2x1(A, B, K, pm, pn);
        static_assert(mode != ROW_MAJOR, "2x1 kernel only support M_TILE and N_TILE");
    }
    else
    {
        throw std::runtime_error("unsupported za tile");
    }
    // static_assert(za_tile_M * za_tile_N == 4, "must use 4 za tile");
}

/*
 * A: [(M/za_tile_M/svl_32), (K/way), za_tile_M, svl_32, way]
 * B: [(N/za_tile_N/svl_32), (K/way), za_tile_N, svl_32, way]
 * C: [(M/za_tile_M/svl_32), (N/way), za_tile_M, svl_32, way]
 * q_data, q_weight -> q
 * k_data, k_weight -> k
 * q, k -> logits
 */

template <int za_tile_M,
          int za_tile_N,
          FORMAT_MODE mode,
          typename T,
          typename O,
          typename element_wise,
          bool reduce_max = false>
__arm_new("za") float32_t kernel(const T *A,
                                 const T *B,
                                 O *C,
                                 int64_t ldc,
                                 O alpha,
                                 O beta,
                                 int64_t in_block_m,
                                 int64_t in_block_n,
                                 int64_t K,
                                 void *arg1) __arm_streaming_compatible
{
    if constexpr (std::is_same_v<T, int8_t>)
    {
        svzero_za();
    }
    else
    {
        load_C_M_tile<za_tile_M, za_tile_N, mode, O>(C, alpha, beta, ldc, in_block_m, in_block_n);
    }

    gemm_kernel<za_tile_M, za_tile_N, mode, T, O>(A, B, div_up(K, way<T>()), svptrue_b8(), svptrue_b8());
    return store_C_M_tile<za_tile_M, za_tile_N, mode, O, T, element_wise, reduce_max>(
        C, alpha, beta, ldc, in_block_m, in_block_n, arg1);
}
template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T, typename O, typename element_wise = void>
__attribute__((noinline)) float32_t gemm_sme(const int64_t M,
                                             const int64_t N,
                                             const int64_t K,
                                             const float alpha,
                                             const T *A,
                                             const int64_t lda,
                                             const T *B,
                                             const int64_t ldb,
                                             const float beta,
                                             O *C,
                                             const int64_t ldc,
                                             void *arg1 = nullptr)
{
    // float sp[32 * 32];
    // save2sp(sp);
    // std::cout << "1" << "\n";
    // asm volatile("smstart");
    // restoresp(sp);
    // #pragma omp parallel for collapse(1)
    float32_t max_c = 0;
    for (int64_t i = 0; i < div_up(M, (za_tile_M * svcnt<int>())); ++i)
    {
        // for A
        int64_t stride_i_a = za_tile_M * svcnt<int>() * div_up(K, way<T>()) * way<T>();
        for (int64_t j = 0; j < div_up(N, (za_tile_N * svcnt<int>())); ++j)
        {
            int64_t in_block_m = std::min(za_tile_M * svcnt<int>(), M - i * za_tile_M * svcnt<int>());
            int64_t in_block_n = std::min(za_tile_N * svcnt<int>(), N - j * za_tile_N * svcnt<int>());
            // for B
            // int64_t stride_j = za_tile_N * svcnt<int>() * div_up(K, way<T>()) *
            // way<T>();
            int64_t stride_j = za_tile_N * svcnt<int>() * div_up(K, way<T>()) * way<T>();
            // std::cout << "tile offset: " << tile_offset<za_tile_M, za_tile_N, mode,
            // T>(i, j, M, ldc) << "," << i << " "
            //           << j << " " << ldc << "\n";
            float32_t max_c_tmp = kernel<za_tile_M, za_tile_N, mode, T, O, element_wise, true>(
                A + i * stride_i_a,
                B + j * stride_j,
                C + tile_offset<za_tile_M, za_tile_N, mode, __fp16>(i, j, M, ldc),
                // C + i * za_tile_M * svcnt<int>() * ldc +
                //     j * za_tile_M * svcnt<int>() * za_tile_N * svcnt<int>(),
                ldc,
                (O)alpha,
                (O)beta,
                in_block_m,
                in_block_n,
                K,
                arg1);
            max_c = std::max(max_c, max_c_tmp);
            // print(C, M, N);
            if constexpr (!std::is_same_v<element_wise, void>)
            {
                arg1 = element_wise(arg1).step_N();
            }
        }
        if constexpr (!std::is_same_v<element_wise, void>)
        {
            arg1 = element_wise(arg1).step_M();
        }
    }
    return max_c;
}
void quantize_fp16_to_int8_sve(
    const __fp16 *C_buffer, int8_t *C, float amax_val, int64_t in_block_m, int64_t N, int64_t ldc, int64_t round_up_n)
{
    const __fp16 scale_val = (__fp16)(127.0f / amax_val);
    svfloat16_t scale = svdup_f16(scale_val);

    for (int64_t ii = 0; ii < in_block_m; ++ii)
    {
        int64_t jj = 0;
        for (; jj <= N - svcntb(); jj += svcntb())
        {
            svbool_t pg = svptrue_b16();

            // Load fp16
            svfloat16_t fp16_vals = svld1(pg, &C_buffer[ii * round_up_n + jj]);
            svfloat16_t fp16_vals2 = svld1(pg, &C_buffer[ii * round_up_n + jj + svcnth()]);

            // Scale
            svfloat16_t scaled = svmul_f16_z(pg, fp16_vals, scale);
            svfloat16_t scaled2 = svmul_f16_z(pg, fp16_vals2, scale);

            // Convert to s16
            svint16_t int16_vals = svcvt_s16_f16_z(pg, scaled);
            svint16_t int16_vals2 = svcvt_s16_f16_z(pg, scaled2);

            // Narrow to s8: lower and upper halves
            svint8_t low = svqxtnb_s16(int16_vals);        // Narrow bottom half
            svint8_t high = svqxtnt_s16(low, int16_vals2); // Narrow top half

            // Store
            svst1_s8(svptrue_b8(), &C[ii * ldc + jj], high);
        }

        // 尾部处理
    }
}
template <int za_tile_M, int za_tile_N, FORMAT_MODE mode, typename T, typename element_wise = void>
__attribute__((noinline)) void gemm_sme(const int64_t M,
                                        const int64_t N,
                                        const int64_t K,
                                        const float alpha,
                                        const T *A,
                                        const int64_t lda,
                                        const T *B,
                                        const int64_t ldb,
                                        const float beta,
                                        int8_t *C,
                                        const int64_t ldc,
                                        void *arg1,
                                        float *scales)
{
    for (int64_t i = 0; i < div_up(M, (za_tile_M * svcnt<int>())); ++i)
    {
        // for A
        int64_t stride_i_a = za_tile_M * svcnt<int>() * div_up(K, way<T>) * way<T>;
        int64_t round_up_n = round_up(N, (za_tile_N * svcnt<int>()));
        int64_t in_block_m = std::min(za_tile_M * svcnt<int>(), M - i * za_tile_M * svcnt<int>());
        __fp16 C_buffer[za_tile_M * round_up_n * svcnt<int>()];
        float amax_val = 0;
        for (int64_t j = 0; j < div_up(N, (za_tile_N * svcnt<int>())); ++j)
        {
            int64_t in_block_n = std::min(za_tile_N * svcnt<int>(), N - j * za_tile_N * svcnt<int>());
            // for B
            int64_t stride_j = za_tile_N * svcnt<int>() * div_up(K, way<T>) * way<T>;

            auto res = kernel<za_tile_M, za_tile_N, mode, T, __fp16, element_wise, false>(
                A + i * stride_i_a,
                B + j * stride_j,
                C_buffer + tile_offset<za_tile_M, za_tile_N, mode, __fp16>(0, j, M, round_up_n),
                // C + i * za_tile_M * svcnt<int>() * ldc +
                //     j * za_tile_M * svcnt<int>() * za_tile_N * svcnt<int>(),
                round_up_n,
                (T)alpha,
                (T)beta,
                in_block_m,
                in_block_n,
                K,
                arg1);
            amax_val = std::max(amax_val, res);
            // print(C, M, N);
        }
        // 将 C_buffer 中的值转换为 int8_t，并存储到 C 中
        // for (int64_t ii = 0; ii < in_block_m; ++ii)
        // {
        //     for (int64_t jj = 0; jj < N; ++jj)
        //     {
        //         C[ii * ldc + jj] = static_cast<int8_t>(C_buffer[ii * round_up_n +
        //         jj] / amax_val * 127);
        //     }
        // }
        // quantize_fp16_to_int8_sve(
        //     C_buffer, C + i * za_tile_M * svcnt<int>() * ldc, amax_val,
        //     in_block_m, N, ldc, round_up_n);
        // *(scales++) = amax_val;
    }
}

const float EPSILON = 1e-3f;

// 将标准矩阵排布转换为 SME 格式
#define FILL_ZA_FROM_I8_BLOCK(za_idx)                                                                                  \
    do                                                                                                                 \
    {                                                                                                                  \
        a1_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 0 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 0) * ld8) + j);                                                        \
        a2_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 1 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 1) * ld8) + j);                                                        \
        a3_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 2 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 2) * ld8) + j);                                                        \
        a4_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 3 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 3) * ld8) + j);                                                        \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 0, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 1, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 2, svptrue_b32(), a3_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 3, svptrue_b32(), a4_i32);                                                    \
                                                                                                                       \
        a1_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 4 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 4) * ld8) + j);                                                        \
        a2_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 5 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 5) * ld8) + j);                                                        \
        a3_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 6 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 6) * ld8) + j);                                                        \
        a4_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 7 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 7) * ld8) + j);                                                        \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 4, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 5, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 6, svptrue_b32(), a3_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 7, svptrue_b32(), a4_i32);                                                    \
                                                                                                                       \
        a1_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 8 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 8) * ld8) + j);                                                        \
        a2_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 9 < M ? svptrue_b8() : svpfalse()),  \
                      src + ((i + za_idx * 16 + 9) * ld8) + j);                                                        \
        a3_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 10 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 10) * ld8) + j);                                                       \
        a4_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 11 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 11) * ld8) + j);                                                       \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 8, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 9, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 10, svptrue_b32(), a3_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 11, svptrue_b32(), a4_i32);                                                   \
                                                                                                                       \
        a1_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 12 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 12) * ld8) + j);                                                       \
        a2_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 13 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 13) * ld8) + j);                                                       \
        a3_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 14 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 14) * ld8) + j);                                                       \
        a4_i8 = svld1(svand_z(svptrue_b8(), svwhilelt_b8(j, N), i + za_idx * 16 + 15 < M ? svptrue_b8() : svpfalse()), \
                      src + ((i + za_idx * 16 + 15) * ld8) + j);                                                       \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 12, svptrue_b32(), a1_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 13, svptrue_b32(), a2_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 14, svptrue_b32(), a3_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 15, svptrue_b32(), a4_i32);                                                   \
    } while (0)

#define READ_ZA_AND_STORE_2X2(za_in_idx)                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        a1_i32 = svread_ver_za32_s32_m(a1_i32, svptrue_b32(), 0, (za_in_idx));                                         \
        a2_i32 = svread_ver_za32_s32_m(a2_i32, svptrue_b32(), 0, (za_in_idx + 1));                                     \
        a3_i32 = svread_ver_za32_s32_m(a3_i32, svptrue_b32(), 1, (za_in_idx));                                         \
        a4_i32 = svread_ver_za32_s32_m(a4_i32, svptrue_b32(), 1, (za_in_idx + 1));                                     \
                                                                                                                       \
        svst1(j + za_in_idx < N ? svptrue_b32() : svpfalse(), dst_i32, a1_i32);                                        \
        dst_i32 += 16 & (-(j + za_in_idx * 4 < N));                                                                    \
        svst1(j + za_in_idx < N ? svptrue_b32() : svpfalse(), dst_i32, a3_i32);                                        \
        dst_i32 += 16 & (-(j + za_in_idx * 4 < N));                                                                    \
        svst1(j + za_in_idx + 1 < N ? svptrue_b32() : svpfalse(), dst_i32, a2_i32);                                    \
        dst_i32 += 16 & (-(j + (za_in_idx + 1) * 4 < N));                                                              \
        svst1(j + za_in_idx + 1 < N ? svptrue_b32() : svpfalse(), dst_i32, a4_i32);                                    \
        dst_i32 += 16 & (-(j + (za_in_idx + 1) * 4 < N));                                                              \
    } while (0)

#define SVL_s 16
#define SVL_sx2 32
__arm_new("za") void _pack_to_sme(
    const int64_t M, const int64_t N, const int64_t ld8, const int8_t *src, int8_t *dst) __arm_streaming
{
    int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);
    svint32_t a1_i32, a2_i32, a3_i32, a4_i32;
    svint8_t a1_i8, a2_i8, a3_i8, a4_i8;

    for (int64_t i = 0; i < M; i += SVL_s * 2)
    {
        // quan & load2za
        for (int64_t j = 0; j < N; j += 64)
        {
            FILL_ZA_FROM_I8_BLOCK(0);
            FILL_ZA_FROM_I8_BLOCK(1);

            READ_ZA_AND_STORE_2X2(0);
            READ_ZA_AND_STORE_2X2(2);
            READ_ZA_AND_STORE_2X2(4);
            READ_ZA_AND_STORE_2X2(6);
            READ_ZA_AND_STORE_2X2(8);
            READ_ZA_AND_STORE_2X2(10);
            READ_ZA_AND_STORE_2X2(12);
            READ_ZA_AND_STORE_2X2(14);
        }
    }
    return;
}
#define __LOAD_ROW_FP16_TO_I8(za_idx, row_rel, out_i8)                                                                 \
    do                                                                                                                 \
    {                                                                                                                  \
        /* 两段列块：j 与 j + SVL_s*2，对应各自的列掩码 */                                                             \
        a_fp16_1 = svld1(svand_z(svptrue_b16(),                                                                        \
                                 svwhilelt_b16(j + SVL_sx2 * 0, N),                                                    \
                                 (i + (za_idx) * 16 + (row_rel) < M ? svptrue_b16() : svpfalse())),                    \
                         src + ((i + (za_idx) * 16 + (row_rel)) * ld16) + j);                                          \
        a_fp16_2 = svld1(svand_z(svptrue_b16(),                                                                        \
                                 svwhilelt_b16(j + SVL_sx2 * 1, N),                                                    \
                                 (i + (za_idx) * 16 + (row_rel) < M ? svptrue_b16() : svpfalse())),                    \
                         src + ((i + (za_idx) * 16 + (row_rel)) * ld16) + j + SVL_s * 2);                              \
        /* 缩放（使用你已有的 inv_scale_f32 变量名） */                                                                \
        a_fp16_1 = svmul_f16_z(svptrue_b16(), a_fp16_1, inv_scale_f32);                                                \
        a_fp16_2 = svmul_f16_z(svptrue_b16(), a_fp16_2, inv_scale_f32);                                                \
        /* fp16 -> s16 */                                                                                              \
        a_i16_vec1 = svcvt_s16_f16_z(svptrue_b16(), a_fp16_1);                                                         \
        a_i16_vec2 = svcvt_s16_f16_z(svptrue_b16(), a_fp16_2);                                                         \
        /* 交织合并两段列块 */                                                                                         \
        z2 = svuzp1_s16(a_i16_vec1, a_i16_vec2);                                                                       \
        z3 = svuzp2_s16(a_i16_vec1, a_i16_vec2);                                                                       \
        /* s16 -> s8（下半 + 上半）*/                                                                                  \
        out_i8 = svqxtnb_s16(z2);                                                                                      \
        out_i8 = svqxtnt_s16(out_i8, z3);                                                                              \
    } while (0)

/* 块级：生成 16 行（分 4 组，每组 4 行），写入 ZA32 槽位 0..15 */
#define FILL_ZA_FROM_I8_BLOCK_FP16(za_idx)                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        /* rows 0..3 -> slots 0..3 */                                                                                  \
        __LOAD_ROW_FP16_TO_I8(za_idx, 0, a1_i8);                                                                       \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 1, a2_i8);                                                                       \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 2, a3_i8);                                                                       \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 3, a4_i8);                                                                       \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 0, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 1, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 2, svptrue_b32(), a3_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 3, svptrue_b32(), a4_i32);                                                    \
        /* rows 4..7 -> slots 4..7 */                                                                                  \
        __LOAD_ROW_FP16_TO_I8(za_idx, 4, a1_i8);                                                                       \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 5, a2_i8);                                                                       \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 6, a3_i8);                                                                       \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 7, a4_i8);                                                                       \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 4, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 5, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 6, svptrue_b32(), a3_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 7, svptrue_b32(), a4_i32);                                                    \
        /* rows 8..11 -> slots 8..11 */                                                                                \
        __LOAD_ROW_FP16_TO_I8(za_idx, 8, a1_i8);                                                                       \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 9, a2_i8);                                                                       \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 10, a3_i8);                                                                      \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 11, a4_i8);                                                                      \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 8, svptrue_b32(), a1_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 9, svptrue_b32(), a2_i32);                                                    \
        svwrite_hor_za32_s32_m((za_idx), 10, svptrue_b32(), a3_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 11, svptrue_b32(), a4_i32);                                                   \
        /* rows 12..15 -> slots 12..15 */                                                                              \
        __LOAD_ROW_FP16_TO_I8(za_idx, 12, a1_i8);                                                                      \
        a1_i32 = svreinterpret_s32(a1_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 13, a2_i8);                                                                      \
        a2_i32 = svreinterpret_s32(a2_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 14, a3_i8);                                                                      \
        a3_i32 = svreinterpret_s32(a3_i8);                                                                             \
        __LOAD_ROW_FP16_TO_I8(za_idx, 15, a4_i8);                                                                      \
        a4_i32 = svreinterpret_s32(a4_i8);                                                                             \
        svwrite_hor_za32_s32_m((za_idx), 12, svptrue_b32(), a1_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 13, svptrue_b32(), a2_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 14, svptrue_b32(), a3_i32);                                                   \
        svwrite_hor_za32_s32_m((za_idx), 15, svptrue_b32(), a4_i32);                                                   \
    } while (0)

__arm_new("za") float32_t _pack_to_sme_quan(
    const int64_t M, const int64_t N, const int64_t ld16, const __fp16 *src, int8_t *dst) __arm_streaming
{
    svfloat16_t in_vec;
    svfloat16_t abs_vec;
    svfloat16_t max_vec = svdup_f16(0.0f);

    for (int64_t i = 0; i < M; ++i)
    {
        for (int64_t j = 0; j < N; j += SVL_sx2)
        {
            svbool_t pg = svwhilelt_b16(j, N);
            in_vec = svld1(pg, src + i * ld16 + j);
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

    int32_t *dst_i32 = reinterpret_cast<int32_t *>(dst);
    svfloat16_t a_fp16_1, a_fp16_2;
    svint32_t a1_i32, a2_i32, a3_i32, a4_i32;
    svint16_t a_i16_vec1, a_i16_vec2, z2, z3;
    svint8_t a1_i8, a2_i8, a3_i8, a4_i8;

    for (int64_t i = 0; i < M; i += SVL_s * 2)
    {
        // quan & load2za
        for (int64_t j = 0; j < N; j += 64)
        {
            FILL_ZA_FROM_I8_BLOCK_FP16(0);
            FILL_ZA_FROM_I8_BLOCK_FP16(1);

            READ_ZA_AND_STORE_2X2(0);
            READ_ZA_AND_STORE_2X2(2);
            READ_ZA_AND_STORE_2X2(4);
            READ_ZA_AND_STORE_2X2(6);
            READ_ZA_AND_STORE_2X2(8);
            READ_ZA_AND_STORE_2X2(10);
            READ_ZA_AND_STORE_2X2(12);
            READ_ZA_AND_STORE_2X2(14);
        }
    }
    return scale;
}
// 将标准矩阵排布转换为 SME 格式
template <typename T, typename O>
void _pack_to_sme(const T *src,
                  O *dst,
                  int64_t _M,
                  int64_t _K,
                  int64_t za_tile_M,
                  int64_t za_tile_N,
                  int64_t svl_32,
                  int64_t way,
                  int64_t ld,
                  bool transpose)
{
    int64_t M = _M;
    int64_t K = _K;
    int64_t za_tile = za_tile_M;
    if (transpose)
    {
        std::swap(M, K);
        za_tile = za_tile_N;
    }
    // src 是标准 row-major 或 column-major 矩阵，取决于 transpose
    int64_t M_blk = div_up(M, za_tile * svl_32);
    int64_t K_blk = div_up(K, way);

    for (int64_t mb = 0; mb < M_blk; ++mb)
    {
        for (int64_t kb = 0; kb < K_blk; ++kb)
        {
            for (int64_t zm = 0; zm < za_tile; ++zm)
            {
                for (int64_t svl = 0; svl < svl_32; ++svl)
                {
                    for (int64_t w = 0; w < way; ++w)
                    {
                        int64_t m = mb * za_tile * svl_32 + zm * svl_32 + svl;
                        int64_t k = kb * way + w;
                        int64_t dst_idx = ((((mb * K_blk + kb) * za_tile + zm) * svl_32 + svl) * way + w);
                        dst[dst_idx] = (m < M && k < K) ? (transpose ? src[k * ld + m] : src[m * ld + k]) : 0.0f;
                    }
                }
            }
        }
    }
}

// 将标准矩阵排布转换为 SME 格式
template <typename T, typename O, bool quantize = false>
float32_t pack_to_sme(const T *src,
                 O *dst,
                 int64_t _M,
                 int64_t _K,
                 int64_t za_tile_M,
                 int64_t za_tile_N,
                 int64_t svl_32,
                 int64_t way,
                 int64_t ld,
                 bool transpose)
{
    if (!transpose)
    {
        if constexpr (quantize && std::is_same_v<T, __fp16> && std::is_same_v<O, int8_t>)
        {
            // std::cout << "[INFO]: quantize & pack_to_sme_quan" << std::endl;
            return _pack_to_sme_quan(_M, _K, ld, src, dst);
        }
        else if constexpr (std::is_same_v<T, int8_t> && std::is_same_v<O, int8_t>)
        {
            _pack_to_sme(_M, _K, ld, src, dst);
            // _pack_to_sme(src, dst, _M, _K, za_tile_M, za_tile_N, svl_32, way, ld, transpose);
        }
        else
        {
            _pack_to_sme(src, dst, _M, _K, za_tile_M, za_tile_N, svl_32, way, ld, transpose);
        }
    }
    else
    {
        if constexpr (quantize && std::is_same_v<T, __fp16> && std::is_same_v<O, int8_t>)
        {
            // std::cout << "[INFO]: quantize & pack_to_sme_quan" << std::endl;
            _pack_to_sme(src, dst, _M, _K, za_tile_M, za_tile_N, svl_32, way, ld, transpose);
            // return _pack_to_sme_quan_trans(_M, _K, ld, src, dst);
        }else{
            _pack_to_sme(src, dst, _M, _K, za_tile_M, za_tile_N, svl_32, way, ld, transpose);
        }   
    }
    return 1.0f;
}

// 将 SME 格式的结果矩阵转换回标准格式
template <typename T>
void unpack_from_sme(T *dst,
                     const T *src,
                     int64_t _M,
                     int64_t _N,
                     int64_t za_tile_M,
                     int64_t za_tile_N,
                     int64_t svl_32,
                     int64_t way,
                     bool transpose = false)
{
    int64_t M = _M;
    int64_t N = _N;
    int64_t za_tile = za_tile_M;
    if (transpose)
    {
        std::swap(M, N);
        za_tile = za_tile_N;
    }
    int64_t M_blk = div_up(M, za_tile * svl_32);
    int64_t N_blk = div_up(N, way);

    for (int64_t mb = 0; mb < M_blk; ++mb)
    {
        for (int64_t nb = 0; nb < N_blk; ++nb)
        {
            for (int64_t zm = 0; zm < za_tile; ++zm)
            {
                for (int64_t svl = 0; svl < svl_32; ++svl)
                {
                    for (int64_t w = 0; w < way; ++w)
                    {
                        int64_t m = mb * za_tile * svl_32 + zm * svl_32 + svl;
                        int64_t n = nb * way + w;
                        int64_t src_idx = ((((mb * N_blk + nb) * za_tile + zm) * svl_32 + svl) * way + w);
                        if (m < M && n < N)
                        {
                            if (src[src_idx] == -1)
                            {
                                std::cout << "src_idx: " << src_idx << " m: " << m << " n: " << n
                                          << " src[src_idx]: " << src[src_idx] << std::endl;
                            }
                            (transpose ? dst[n * M + m] : dst[m * N + n]) = src[src_idx];
                        }
                    }
                }
            }
        }
    }
}

// Naive GEMM 参考实现
template <typename T, typename O>
void reference_gemm(const T *A, const T *B, O *C, int M, int N, int K, float alpha, float beta)
{
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            O acc = 0.0f;
            for (int k = 0; k < K; ++k)
            {
                acc += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = alpha * acc + beta * C[i * N + j];
        }
    }
}
