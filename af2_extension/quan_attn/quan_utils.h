#include <arm_sve.h>
#include <cstdint>
#include <torch/torch.h>
#include <torch/extension.h>

/*
    convert a(i32) to fp32 and multiply a scale
*/
at::Tensor tensor_cvt2fp32_mul_scaler(at::Tensor a, float scale);

std::pair<at::Tensor, at::Tensor> quantize_per_token_opt(at::Tensor x);

std::pair<at::Tensor, at::Tensor> quantize_per_channel_opt(const at::Tensor& x);

std::pair<at::Tensor, float> quantize_per_tensor_opt(at::Tensor& x);

float32_t quantize_per_tensor(float16_t* src, int8_t* dst, int64_t size);