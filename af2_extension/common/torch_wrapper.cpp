#include <cstdint>
#include <torch/extension.h>
#include <vector>
#include "torch_wrapper.h"
#include "gemm.h"

template <typename T>
static T *get_ptr(at::Tensor &tensor)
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
// 实现部分
struct TensorImpl
{
    at::Tensor tensor;
};

auto getTorchDtype(TensorDataType dataType)
{
    switch (dataType)
    {
    case TensorDataType::FLOAT32:
        return torch::dtype(torch::kFloat32);
    case TensorDataType::INT32:
        return torch::dtype(torch::kInt32);
    case TensorDataType::BF16:
        return torch::dtype(torch::kBFloat16);
    case TensorDataType::FP16:
        return torch::dtype(torch::kFloat16);
    case TensorDataType::INT8:
        return torch::dtype(torch::kInt8);
    default:
        return torch::dtype(torch::kFloat32);
    }
}

TensorWrapper::RefCountedTensorImpl::~RefCountedTensorImpl() { delete impl; }
TensorImpl *createTensor(const std::vector<int64_t> &sizes, TensorDataType dtype)
{
    auto *impl = new TensorImpl;
    impl->tensor = torch::empty(sizes, getTorchDtype(dtype));
    return impl;
}

TensorWrapper::TensorWrapper(TensorPtr tensorPtr)
: originalTensorPtr(tensorPtr)
{
    auto *impl = new TensorImpl;
    impl->tensor = *(reinterpret_cast<at::Tensor *>(tensorPtr));
    ref = new RefCountedTensorImpl(impl);
}

TensorWrapper::TensorWrapper(const std::vector<int64_t> &sizes, TensorDataType dataType)
: originalTensorPtr(nullptr)
{
    auto *impl = createTensor(sizes, dataType);
    ref = new RefCountedTensorImpl(impl);
}

TensorWrapper::TensorWrapper(const TensorWrapper &other)
: ref(other.ref)
, originalTensorPtr(other.originalTensorPtr)
{
    incrementRefCount();
}

TensorWrapper &TensorWrapper::operator=(const TensorWrapper &other)
{
    if (this != &other)
    {
        decrementRefCount();
        ref = other.ref;
        originalTensorPtr = other.originalTensorPtr;
        incrementRefCount();
    }
    return *this;
}

TensorWrapper::~TensorWrapper() { decrementRefCount(); }

void TensorWrapper::incrementRefCount() { ++ref->refCount; }

void TensorWrapper::decrementRefCount()
{
    if (--ref->refCount == 0)
    {
        delete ref;
    }
}

void TensorWrapper::updateOriginalTensor()
{
    if (originalTensorPtr)
    {
        *(reinterpret_cast<at::Tensor *>(originalTensorPtr)) = ref->impl->tensor;
    }
}

TensorWrapper &TensorWrapper::contiguous()
{
    ref->impl->tensor = ref->impl->tensor.contiguous();
    updateOriginalTensor();
    return *this;
}
at::Tensor *TensorWrapper::get() { return &ref->impl->tensor; }

template <typename T>
T *TensorWrapper::data()
{
    return get_ptr<T>(ref->impl->tensor);
}
template <typename T>
const T *TensorWrapper::data() const
{
    return get_ptr<T>(ref->impl->tensor);
}
int64_t TensorWrapper::size(int i) const { return ref->impl->tensor.size(i); }

template __bf16 *TensorWrapper::data<__bf16>();
template __fp16 *TensorWrapper::data<__fp16>();
template float *TensorWrapper::data<float>();

int64_t TensorWrapper::stride(int i) const { return ref->impl->tensor.stride(i); }
int64_t TensorWrapper::dim() const { return ref->impl->tensor.dim(); }

// PackedTensor::PackedTensor(TensorWrapper tensor)
// : _tensor(tensor)
// {
// }

// PackedTensor PackedTensor::empty(const std::vector<int64_t> &sizes,
//                                  TensorDataType dataType,
//                                  const std::vector<int64_t> &batch_dim,
//                                  const std::vector<int64_t> &M_dim,
//                                  const std::vector<int64_t> &K_dim)
// {
//     std::vector<int64_t> real_sizes;
//     for (auto b : batch_dim)
//     {
//         real_sizes.push_back(sizes[b]);
//     }
//     int64_t M_len = 1;
//     for (auto m : M_dim)
//     {
//         M_len *= sizes[m];
//     }
//     int64_t K_len = 1;
//     for (auto k : K_dim)
//     {
//         K_len *= sizes[k];
//     }
//     M_len = round_up(M_len, svcnt<int>() * way(dataType));
//     K_len = round_up(K_len, way(dataType));
//     real_sizes.push_back(M_len);
//     real_sizes.push_back(K_len);
//     auto tensor = torch::empty(real_sizes, getTorchDtype(dataType));
//     auto res = PackedTensor(&tensor);
//     res.original_sizes = sizes;
//     return res;
// }

// template <typename T>
// T *PackedTensor::data()
// {
//     return _tensor.data<T>();
// }
// template int8_t *PackedTensor::data<int8_t>();
// template __bf16 *PackedTensor::data<__bf16>();
// template __fp16 *PackedTensor::data<__fp16>();
// template float *PackedTensor::data<float>();

// PYBIND11_MODULE(torch_wrapper, m) { py::class_<PackedTensor>(m, "PackedTensor").def("get", &PackedTensor::get); }