#include <stdint.h>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <iostream>
#include <arm_sve.h>
#include <random>
#include <memory>
using namespace std;



bool compareMatrixElementsMul(const int32_t* matrix1, const float* matrix2, int M, int N, float alpha) {
    unordered_map<int32_t, int> freq;
    int size = M * N;
    
    // 统计第一个矩阵中每个元素出现的次数
    for (int i = 0; i < size; ++i) {
        if(static_cast<float>(matrix1[i]) * alpha != matrix2[i]){
          std::cout << static_cast<float>(matrix1[i]) * alpha  << "," << matrix2[i] << std::endl;
          return false;
        }
    }
    
    return true;
  }

bool compareMatrixElements(const int32_t* matrix1, const int32_t* matrix2, int M, int N) {
  unordered_map<int32_t, int> freq;
  int size = M * N;
  
  // 统计第一个矩阵中每个元素出现的次数
  for (int i = 0; i < size; ++i) {
      freq[matrix1[i]]++;
  }
  
  // 对第二个矩阵的每个元素进行减计数
  for (int i = 0; i < size; ++i) {
      freq[matrix2[i]]--;
  }
  
  // 检查所有元素的计数是否都为0
  for (const auto &p : freq) {
      if (p.second != 0)
          return false;
  }
  return true;
}  

bool compareMatrixElementsExcept0(const int32_t* matrix1, const int32_t* matrix2, int size1, int size2) {
    unordered_map<int32_t, int> freq;
    
    // 统计第一个矩阵中每个元素出现的次数
    for (int i = 0; i < size1; ++i) {
        freq[matrix1[i]]++;
    }
    
    // 对第二个矩阵的每个元素进行减计数
    for (int i = 0; i < size2; ++i) {
        freq[matrix2[i]]--;
    }
    
    // 检查所有元素的计数是否都为0
    for (const auto &p : freq) {
        if (p.second != 0){
            if(p.first == 0){
                std::cout << "Zero over :" << p.second  << std::endl;
                continue;
            }else{
                return false;
            }
        }
            
    }
    return true;
}  

bool compareMatrixElementsExcept0Alpha(const int32_t* matrix1, const float* matrix2, int size1, int size2, float alpha) {
    unordered_map<int32_t, int> freq;
    
    // 统计第一个矩阵中每个元素出现的次数
    for (int i = 0; i < size1; ++i) {
        freq[matrix1[i]]++;
    }
    
    // 对第二个矩阵的每个元素进行减计数
    for (int i = 0; i < size2; ++i) {
        freq[int(matrix2[i] * alpha)]--;
    }
    
    // 检查所有元素的计数是否都为0
    for (const auto &p : freq) {
        if (p.second != 0){
            if(p.first == 0){
                std::cout << "Zero over :" << p.second  << std::endl;
                continue;
            }else{
                return false;
            }
        }
            
    }
    return true;
}  

void gen_mat_i8(int m, int n, int8_t *mat)
{
    srand(time(NULL));
    for (int i = 0; i < m * n; ++i) {
        mat[i] = (int8_t)(rand() % 256) - 128; 
    }
}

float* gen_mat_fp32(int m, int n)
{
    auto mat = std::make_unique<float[]>(static_cast<std::size_t>(m) * n);

    static thread_local std::mt19937 rng{std::random_device{}()};
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);  // 例如 -1~1

    for (std::size_t i = 0, sz = static_cast<std::size_t>(m) * n; i < sz; ++i)
        mat[i] = dist(rng);

    return mat.release();   // 调用方记得 delete[]
}