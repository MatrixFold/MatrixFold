#pragma once
#include <chrono>
#include <random>
#include <vector>
constexpr int qmin = -128;
constexpr int qmax = 127;
constexpr float fp16_max = 65504.0f;
constexpr float fp16_min = -65504.0f;
constexpr float fp16_eps = 6.1e-5f;
#define GET_PADDINGED(m, BLOCK_SIZE) (((m) % (BLOCK_SIZE) == 0) ? (m) : ((((m) + (BLOCK_SIZE) - 1) / (BLOCK_SIZE)) * (BLOCK_SIZE)))

constexpr unsigned long long random_seed = 20250425;
static std::mt19937_64 rng{random_seed};

struct TimerStats {
    double contiguous_time = 0.0; // ms
    double kernel_time = 0.0;     // ms
    double left_time = 0.0;         // ms
    long long cnt = 0;
    std::vector<double> a;
    std::vector<double> b;
    std::vector<double> kernelq;
    std::vector<double> kernelk;
    std::vector<double> kernelqk;
};

#ifdef USE_STACK_ALLOC
#include <alloca.h> // 或者 #include <cstdlib> 在某些平台下也能找到 alloca
#define STACK_HEAP_ALLOC(name, type, count) type *name = (type *)alloca((count) * sizeof(type))
#define STACK_HEAP_FREE(name) /* nothing */
#else
#define STACK_HEAP_ALLOC(name, type, count) type *name = new type[count]
#define STACK_HEAP_FREE(name) delete[] name
#endif