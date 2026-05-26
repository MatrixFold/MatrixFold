#include <arm_sme.h>
#include <cstdint>

// __arm_new("za") float32_t quan_per_tensor_fp16toint8_ld256(const int64_t M, const __fp16 *src, int8_t *dst) __arm_streaming;
// __arm_new("za") float32_t quan_per_tensor_fp16toint8_ld128(const int64_t M, const __fp16 *src, int8_t *dst) __arm_streaming;
float32_t quan_per_tensor_fp16toint8_ld256(const int64_t M, const __fp16 *src, int8_t *dst) SME_STATE;
float32_t quan_per_tensor_fp16toint8_ld128(const int64_t M, const __fp16 *src, int8_t *dst) SME_STATE;