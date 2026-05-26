#pragma once

#include <iostream>
#include <arm_sve.h>

template<typename T>
void delete_arrays(T* ptr) {
    delete[] ptr;
}

template<typename T, typename... Args>
void delete_arrays(T* first, Args*... rest) {
    delete[] first;
    delete_arrays(rest...);
}

template<typename T, typename output>
void print_matrix_2d(T* arr, int m, int n, int ld_matrix){
    int cnt = 0;
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; ++j){
            std::cout << static_cast<output>(arr[i * ld_matrix + j]) << " ";
        }
        std::cout << std::endl;
    }    
}

template<typename T, typename output>
void print_matrix(T* arr, int size){
    int cnt = 0;
    for (int i = 0; i < size; i++) {
        std::cout << static_cast<output>(arr[cnt++]) << " ";
    }    
    std::cout << std::endl;
}

template<typename Func, typename... Args>
void check(Func func, Args&&... args) {
    bool result = func(std::forward<Args>(args)...);
    if (result) {
        std::cout << "is Same !!!" << std::endl;
    } else {
        std::cout << "Wrong !!!" << std::endl;
    }
}

template<typename T>
bool isSame(T* arr1, T* arr2, int size){
    for(int i=0; i<size; i++){
        if(arr1[i] != arr2[i]) return false;
    }
    return true;
}

template<typename T>
void transpose(const T *input, T *output, int M, int K) {
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            output[j * M + i] = input[i * K + j];
        }
    }
}

template<typename T1, typename addT>
void naive_gemm(const T1* a, const T1* b, addT* c, int m, int n, int k)
{
  for (int _i = 0; _i < m; ++_i)
  {
    for (int _j = 0; _j < n; ++_j)
    {
      for (int _k = 0; _k < k; ++_k)
      {
        c[_i*n+_j] += addT(a[_i*k+_k]) * addT(b[_k*n + _j]);
      }
    }
  }
}

void gen_mat_i8(int m, int n, int8_t *mat);
float* gen_mat_fp32(int m, int n);

#include <random>   
template<typename T>
T* gen_mat(int m, int n, T low, T high, T* mat) {
    // 线程局部随机数引擎，避免多线程冲突
    static thread_local std::mt19937 rng{ std::random_device{}() };
    // 根据 T 类型选择分布
    if constexpr (std::is_integral_v<T>) {
        std::uniform_int_distribution<T> dist(low, high);
        for (std::size_t i = 0, sz = static_cast<std::size_t>(m) * n; i < sz; ++i) {
            mat[i] = dist(rng);
        }
    }
    else if constexpr (std::is_floating_point_v<T>) {
        std::uniform_real_distribution<T> dist(low, high);
        for (std::size_t i = 0, sz = static_cast<std::size_t>(m) * n; i < sz; ++i) {
            mat[i] = dist(rng);
        }
    }
    else {
        static_assert(std::is_arithmetic_v<T>, "gen_mat 仅支持算术类型");
    }

    return mat;  // 调用方记得 delete[] mat;
}

template<typename T>
T* gen_mat1(int m, int n, T low, T high, T* mat) {
    // for (std::size_t i = 0, sz = static_cast<std::size_t>(m) * n; i < sz; ++i) {
    //     mat[i] = 1;
    // }
    for (int i = 0; i < m; ++i) {
        for(int j = 0; j < n; ++j){
            mat[i * n + j] = i + 1;
        }
        
    }
    return mat;  // 调用方记得 delete[] mat;
}

template<typename T>
T* gen_matn(int m, int n, T low, T high, T* mat) {
    for (int i = 0; i < m; ++i) {
        for(int j = 0; j < n; ++j){
            mat[i * n + j] = i + j + 1;
        }
        
    }
    return mat;  // 调用方记得 delete[] mat;
}

bool compareMatrixElementsMul(const int32_t* matrix1, const float* matrix2, int M, int N, float alpha);
bool compareMatrixElements(const int32_t* matrix1, const int32_t* matrix2, int M, int N);
bool compareMatrixElementsExcept0(const int32_t* matrix1, const int32_t* matrix2, int size1, int size2);
