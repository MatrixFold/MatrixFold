#ifndef COMMON_SVE_H
#define COMMON_SVE_H

#include <arm_sve.h>
#include <cstdint>
#include <type_traits>
constexpr int64_t SVL_s = 16;
constexpr int64_t SVL_sx2 = 32;
constexpr int64_t SVL_sx3 = 48;
constexpr int64_t SVL_sx4 = 64;
constexpr int64_t SVL_d = 8;

template <class>
struct always_false : std::false_type
{
};

template <typename T> struct sve_vec;
template <> struct sve_vec<float> {
    using type = svfloat32_t;
};
template <> struct sve_vec<__fp16> {
    using type = svfloat16_t;
};
template <> struct sve_vec<int8_t> {
    using type = svint8_t;
};

template <typename T> uint64_t svcnt() {
    if constexpr (sizeof(T) == 2) {
        return svcnth();
    } else if constexpr (sizeof(T) == 1) {
        return svcntb();
    } else if constexpr (sizeof(T) == 4) {
        return svcntw();
    } else {
        static_assert(always_false<T>::value, "Unhandled type");
    }
}

template <typename T> svbool_t pgall();
template <> inline svbool_t pgall<float>() { return svptrue_b32(); }
template <> inline svbool_t pgall<__fp16>() { return svptrue_b16(); }
template <> inline svbool_t pgall<int8_t>() { return svptrue_b8(); }

template <typename T> svbool_t pgwhilelt_t(int a, int b);
template <> inline svbool_t pgwhilelt_t<float>(int a, int b) { return svwhilelt_b32(a, b); }
template <> inline svbool_t pgwhilelt_t<__fp16>(int a, int b) { return svwhilelt_b16(a, b); }
template <> inline svbool_t pgwhilelt_t<int8_t>(int a, int b) { return svwhilelt_b8(a, b); }

template <typename T> inline typename sve_vec<T>::type dup_n(T value);
template <> inline svfloat32_t dup_n<float>(float v) { return svdup_f32(v); }
template <> inline svfloat16_t dup_n<__fp16>(__fp16 v) { return svdup_f16(v); }

template <typename T> T sv_exp(T a);
template <typename T> T sv_sigmoid(T a);

template <> inline svfloat32_t sv_exp(svfloat32_t a) {
    constexpr float exp_const = 64 / 0.6931471805599453; // 64/ln(2)
    return svexpa_f32(svcvt_u32_z(svptrue_b32(), svrinta_z(svptrue_b32(), svmad_z(svptrue_b32(), a, svdup_f32(exp_const), (float)(127 << 6)))));
}

template <> inline svfloat32_t sv_sigmoid<svfloat32_t>(svfloat32_t a) {
    auto pg = svptrue_b32();
    auto exp_a = sv_exp(svneg_z(pg, a));
    return svrecpe(svadd_m(pg, exp_a, svdup_f32(1.0f)));
}

// 对 svfloat16_t 做特化
template <> inline svfloat16_t sv_sigmoid<svfloat16_t>(svfloat16_t a) {
    auto pg = svptrue_b16();
    svfloat32_t a0 = svcvt_f32_m(svdup_n_f32(0.0f), pg, a);
    svfloat32_t a1 = svcvtlt_f32_m(svdup_n_f32(0.0f), pg, a);
    svfloat32_t r0 = sv_sigmoid<svfloat32_t>(a0);
    svfloat32_t r1 = sv_sigmoid<svfloat32_t>(a1);
    svfloat16_t r = svcvt_f16_m(svdup_n_f16(0.0f), pg, r0);
    r = svcvtnt_f16_m(r, pg, r1);
    return r;
}

template <typename T> T find_absmax_sve(const T *activate_ptr, int size) {
    using vec_t = typename sve_vec<T>::type;
    int step = 0;
    if constexpr (sizeof(T) == 4) {
        step = SVL_s;
    } else if constexpr (sizeof(T) == 2) {
        step = SVL_sx2;
    }

    vec_t a_max_vec = dup_n<T>(0.0f);
    for (int i = 0; i < size; i += step) {
        svbool_t pg_i = pgwhilelt_t<T>(i, size);
        vec_t vec1 = svld1(pg_i, activate_ptr + i);
        vec1 = svabs_z(pg_i, vec1);
        a_max_vec = svmax_m(pg_i, a_max_vec, vec1);
    }
    T global_a_max = svmaxv(pgall<T>(), a_max_vec);
    return global_a_max;
}

#endif // COMMON_SVE_H
