#pragma once
#include <stddef.h>
#include <stdint.h>
#include <vector>
#include <stdio.h>

// 定义一个枚举类型，用于指定张量的数据类型
enum class TensorDataType
{
    FLOAT32,
    INT32,
    BF16,
    FP16,
    INT8,
    UNKNOWN
};

inline int64_t way(TensorDataType dataType)
{
    if (dataType == TensorDataType::FLOAT32 || dataType == TensorDataType::INT32)
    {
        return 1;
    }
    else if (dataType == TensorDataType::BF16 || dataType == TensorDataType::FP16)
    {
        return 2;
    }
    else if (dataType == TensorDataType::INT8)
    {
        return 4;
    }
    else
    {
        fprintf(stderr, "Unknown tensor data type\n");
        return 1;
    }
}

namespace at
{
class Tensor;
} // namespace at
// 前向声明一个结构体来隐藏 torch::Tensor
struct TensorImpl;

// 定义一个不暴露 torch::Tensor 的包装指针类型
using TensorPtr = at::Tensor *;

class TensorWrapper
{
private:
    struct RefCountedTensorImpl
    {
        TensorImpl *impl;
        int refCount;

        RefCountedTensorImpl(TensorImpl *p)
        : impl(p)
        , refCount(1)
        {
        }
        ~RefCountedTensorImpl();
    };

    RefCountedTensorImpl *ref;
    TensorPtr originalTensorPtr;

    // 根据枚举类型返回对应的 torch::dtype
    // static torch::dtype getTorchDtype(TensorDataType dataType);

    // 内部函数，用于创建新的 TensorImpl
    // static TensorImpl* createTensor(const std::vector<int64_t>& sizes, torch::dtype dtype);

    // 更新原始 Tensor 引用
    void updateOriginalTensor();

    // 增加引用计数
    void incrementRefCount();

    // 减少引用计数，如果为 0 则释放资源
    void decrementRefCount();

public:
    // 构造函数 1：接收一个不暴露类型的指针
    TensorWrapper(TensorPtr tensorPtr);

    // 构造函数 2：接收一个 vector 和一个枚举，创建新的张量
    TensorWrapper(const std::vector<int64_t> &sizes, TensorDataType dataType);

    // 复制构造函数
    TensorWrapper(const TensorWrapper &other);

    // 赋值运算符重载
    TensorWrapper &operator=(const TensorWrapper &other);

    // 析构函数
    ~TensorWrapper();

    // 封装 contiguous 方法
    TensorWrapper &contiguous();

    // 一些常用的方法封装
    template <typename T>
    T *data();
    template <typename T>
    const T *data() const;
    int64_t size(int i) const;
    int64_t dim() const;
    at::Tensor *get();
    int64_t stride(int i) const;
};

// class PackedTensor
// {
//     TensorWrapper _tensor;
//     std::vector<int64_t> original_sizes;

//     PackedTensor(TensorWrapper t);

// public:
//     int64_t size(int i) const { return original_sizes.at(i); }
//     int64_t dim() const { return original_sizes.size(); }
//     at::Tensor &get();
//     template <typename T>
//     T *data();
//     static PackedTensor empty(const std::vector<int64_t> &sizes,
//                               TensorDataType dataType,
//                               const std::vector<int64_t> &batch_dim,
//                               const std::vector<int64_t> &M_dim,
//                               const std::vector<int64_t> &K_dim);
// };