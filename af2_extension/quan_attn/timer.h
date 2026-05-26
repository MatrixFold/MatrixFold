#pragma once

#undef ENABLE_TIMER
#ifdef ENABLE_TIMER
#    include <chrono>
#    include <cstdio>
#    define TIMER_SETUP()                                                                                                                            \
        auto start = std::chrono::high_resolution_clock::now();                                                                                      \
        auto end = std::chrono::high_resolution_clock::now();                                                                                        \
        std::chrono::duration<double, std::milli> elapsed = end - start;

#    define TIMER_ST() start = std::chrono::high_resolution_clock::now();
#    define TIMER_ED()                                                                                                                               \
        end = std::chrono::high_resolution_clock::now();                                                                                             \
        elapsed = end - start;

#    define TIMER_LOG(fmt) std::fprintf(stderr, "[INFO] " fmt ": %8.3f ms\n", elapsed.count());
#else
#    define TIMER_SETUP()
#    define TIMER_ST()
#    define TIMER_ED()
#    define TIMER_LOG(fmt)
#endif