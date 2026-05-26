#include <cstdint>
#include <fcntl.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <numaif.h>
#include <stdbool.h>
#include <chrono>
#include <atomic>
#include <string>
#include <algorithm>

inline int64_t div_up(int64_t x, int64_t y) { return (x + y - 1) / y; }

static int shm_fd;
static size_t shm_size = 1L << 35;
static void *shared_mem;
static int barrier_fd;
static int *barrier;
static int num_ranks;
static int rank;
const char *safe_getenv(const char *argc, const char *default_val);

// alltoall buffer
static char **alltoall_bufs = nullptr;

void init_alltoall();

void init_shm()
{
    const char *shm_prefix = safe_getenv("SHM_PREFIX", "af2_");
    shm_fd = shm_open((std::string(shm_prefix) + "comm_buffer").c_str(), O_CREAT | O_RDWR, 0666);
    if (shm_fd == -1)
    {
        perror("shm_open");
        exit(EXIT_FAILURE);
    }

    if (ftruncate(shm_fd, shm_size) == -1)
    {
        perror("ftruncate");
        exit(EXIT_FAILURE);
    }

    shared_mem = mmap(NULL, shm_size, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0);
    if (shared_mem == MAP_FAILED)
    {
        perror("mmap");
        exit(EXIT_FAILURE);
    }

    // 创建/打开屏障共享内存
    barrier_fd = shm_open((std::string(shm_prefix) + "comm_barrier").c_str(), O_CREAT | O_RDWR, 0666);
    if (barrier_fd == -1)
    {
        perror("shm_open (barrier)");
        exit(EXIT_FAILURE);
    }
    num_ranks = atoi(safe_getenv("WORLD_SIZE", "2"));

    // 设置屏障共享内存大小：num_ranks * sizeof(int)
    size_t barrier_size = num_ranks * sizeof(int);
    if (ftruncate(barrier_fd, barrier_size) == -1)
    {
        perror("ftruncate (barrier)");
        exit(EXIT_FAILURE);
    }
    barrier = (int *)mmap(NULL, barrier_size, PROT_READ | PROT_WRITE, MAP_SHARED, barrier_fd, 0);
    if (barrier == MAP_FAILED)
    {
        perror("mmap (barrier)");
        exit(EXIT_FAILURE);
    }

    // memset(barrier, 0, barrier_size);

    rank = atoi(safe_getenv("RANK", "0"));

    init_alltoall();
}
char *local_buffer()
{
    if (rank < 0 || rank >= num_ranks)
    {
        fprintf(stderr, "Invalid rank: %d\n", rank);
        exit(EXIT_FAILURE);
    }
    return (char *)shared_mem + rank * shm_size / num_ranks;
}
char *rank_buffer(int r)
{
    if (r < 0 || r >= num_ranks)
    {
        fprintf(stderr, "Invalid rank: %d\n", r);
        exit(EXIT_FAILURE);
    }
    return (char *)shared_mem + r * shm_size / num_ranks;
}
size_t rank_buffer_size()
{
    if (rank < 0 || rank >= num_ranks)
    {
        fprintf(stderr, "Invalid rank: %d\n", rank);
        exit(EXIT_FAILURE);
    }
    return shm_size / num_ranks;
}

void barrier_sync()
{
    std::atomic_ref sense(barrier[0]);
    std::atomic_ref count(barrier[1]);
    int local_sense = sense.load(std::memory_order_relaxed);
    if (count.fetch_add(1, std::memory_order_acq_rel) == num_ranks - 1)
    {
        count.store(0, std::memory_order_relaxed);
        sense.store(!local_sense, std::memory_order_relaxed);
    }
    else
    {
        while (sense.load(std::memory_order_acquire) == local_sense)
            ;
    }
}
void init_alltoall()
{
    unsigned long node_mask = 1UL << rank;
    auto res = mbind(local_buffer(),
                     rank_buffer_size(),
                     MPOL_BIND,
                     &node_mask,
                     sizeof(node_mask) * 8,
                     MPOL_MF_MOVE | MPOL_MF_STRICT);
    for (int64_t i = 0; i < rank_buffer_size(); i += 4096)
    {
        local_buffer()[i] = 0;
    }
    if (res != 0)
    {
        perror("mbind");
        exit(EXIT_FAILURE);
    }
}

void shm_all_gather(char *recv_buf, const char *send_buf, size_t len)
{
    auto st0 = std::chrono::high_resolution_clock::now();
    if (num_ranks * len > shm_size)
    {
        fprintf(stderr, "buffer overflow: %d * %ld = %ld > %ld\n", num_ranks, len, num_ranks * len, shm_size);
        exit(-1);
    }
    auto st = std::chrono::high_resolution_clock::now();

    int num_threads = omp_get_max_threads();
    for (int k = 0; k < num_ranks; ++k)
    {
        int target_rank = (k + rank) % num_ranks;
#pragma omp parallel for
        for (int i = 0; i < num_threads; ++i)
        {
            size_t block_size = (len + num_threads - 1) / num_threads;
            size_t local_block_size = std::min(block_size, len - i * block_size);

            if (i * block_size < len)
            {
                memcpy((char *)rank_buffer(target_rank) + rank * len + i * block_size,
                       send_buf + i * block_size,
                       local_block_size);
            }
        }
    }

    auto ed = std::chrono::high_resolution_clock::now();

    fprintf(stderr,
            "rank %d send time: %ld\n",
            rank,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());
    fprintf(stderr, "rank %d start to wait\n", rank);
    // refs[rank]->store(1);
    barrier_sync();
    fprintf(stderr, "rank %d pass barrier\n", rank);

    // bool all_done = false;
    // while (!all_done) {
    //     all_done = true;
    //     for (int i = 0; i < num_ranks; i++) {
    //         if (refs[i]->load() == 0) {
    //             all_done = false;
    //             break;
    //         }
    //     }
    // }

    // fprintf(stderr, "rank %d finish sync\n", rank);
    st = std::chrono::high_resolution_clock::now();
#pragma omp parallel for
    for (int i = 0; i < num_threads; i++)
    {
        size_t block_size = (num_ranks * len + num_threads - 1) / num_threads;
        size_t local_block_size = std::min(block_size, num_ranks * len - i * block_size);
        if (i * block_size < num_ranks * len)
        {
            memcpy(recv_buf + i * block_size, (char *)local_buffer() + i * block_size, local_block_size);
        }
    }
    ed = std::chrono::high_resolution_clock::now();

    fprintf(stderr,
            "rank %d recv time: %ld\n",
            rank,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());

    fprintf(stderr, "rank %d finish recv\n", rank);
    // refs[rank]->store(0);
    fprintf(stderr, "rank %d finish gather\n", rank);
    auto ed0 = std::chrono::high_resolution_clock::now();

    fprintf(stderr,
            "rank %d gather time in cpp: %ld\n",
            rank,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed0 - st0).count());
}
size_t slice_len(size_t len)
{
    size_t block_len = (len + num_ranks - 1) / num_ranks;
    return std::min(block_len, len - rank * block_len);
}
size_t block_len(size_t len) { return (len + num_ranks - 1) / num_ranks; }

void parallel_memcpy(char *dst, const char *src, size_t len)
{
    int num_threads = omp_get_max_threads();
#pragma omp parallel for
    for (int i = 0; i < num_threads; ++i)
    {
        size_t block_size = (len + num_threads - 1) / num_threads;
        size_t local_block_size = std::min(block_size, len - i * block_size);
        if (i * block_size < len)
        {
            memcpy(dst + i * block_size, src + i * block_size, local_block_size);
        }
    }
}

template <bool is_large_batch>
void shm_all_gather_cat(
    char *recv_buf, const char *send_buf, size_t batch_dim, size_t res_leading_dim, size_t local_dim, size_t block_dim)
{
    auto st = std::chrono::high_resolution_clock::now();
    int num_threads = omp_get_max_threads();
    if constexpr (is_large_batch)
    {
#pragma omp parallel for collapse(1)
        for (int j = 0; j < batch_dim; ++j)
        {
            for (int k = 0; k < num_ranks; ++k)
            {
                int target_rank = (k + rank) % num_ranks;
                memcpy((char *)rank_buffer(target_rank) + j * res_leading_dim + rank * block_dim,
                       send_buf + j * local_dim,
                       local_dim);
            }
        }
    }
    else
    {
        for (int k = 0; k < num_ranks; ++k)
        {
            int target_rank = (k + rank) % num_ranks;
            for (int j = 0; j < batch_dim; ++j)
            {
                parallel_memcpy((char *)rank_buffer(target_rank) + j * res_leading_dim + rank * block_dim,
                                send_buf + j * local_dim,
                                local_dim);
            }
        }
    }

    auto ed = std::chrono::high_resolution_clock::now();
    fprintf(stderr,
            "send_%d time: %ld\n",
            is_large_batch,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());
    st = std::chrono::high_resolution_clock::now();
    barrier_sync();
    ed = std::chrono::high_resolution_clock::now();
    fprintf(stderr,
            "barrier_sync_%d time: %ld\n",
            is_large_batch,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());

    st = std::chrono::high_resolution_clock::now();
    parallel_memcpy(recv_buf, (char *)local_buffer(), batch_dim * res_leading_dim);
    ed = std::chrono::high_resolution_clock::now();
    fprintf(stderr,
            "recv_%d time: %ld\n",
            is_large_batch,
            std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());
}
int64_t shm_reduce(int64_t val)
{
    auto st = std::chrono::high_resolution_clock::now();
    barrier_sync();
    auto val_comm = std::atomic_ref(((int64_t *)shared_mem)[rank]);
    val_comm.store(val, std::memory_order_release);
    barrier_sync();
    int64_t sum = 0;
    for (int i = 0; i < num_ranks; ++i)
    {
        sum += std::atomic_ref(((int64_t *)shared_mem)[i]).load();
    }
    barrier_sync();
    auto ed = std::chrono::high_resolution_clock::now();
    // fprintf(stderr, "rank %d finish reduce with val %ld\n", rank, sum);
    fprintf(stderr, "shm_reduce: %ld\n", std::chrono::duration_cast<std::chrono::milliseconds>(ed - st).count());
    return sum;
}

void shm_alltoall(char *recv_buf,
                  char const *send_buf,
                  int64_t len0,
                  int64_t len1,
                  int64_t len2,
                  int64_t recv_len,
                  int64_t global_len0)
{
    if (num_ranks * len0 * len1 * len2 > shm_size)
    {
        fprintf(stderr,
                "buffer overflow: %d * %ld * %ld  = %ld > %ld\n",
                num_ranks,
                len0,
                len1,
                num_ranks * len0 * len1,
                shm_size);
        exit(-1);
    }

    // int num_threads = omp_get_max_threads();
    int num_threads = 1;
    // #pragma omp parallel for
    for (int64_t i = 0; i < num_threads; ++i)
    {
#pragma omp parallel for
        for (int64_t j = 0; j < len0; ++j)
        {
            int64_t rank_size = div_up(len1, num_ranks);
            for (int64_t k = 0; k < num_ranks; ++k)
            {
                int64_t local_rank_size = std::min(rank_size, len1 - k * rank_size);
                int64_t block_size = div_up(local_rank_size, num_threads);
                int64_t local_block_size = std::min(block_size, local_rank_size - i * block_size);
                // if (k * block_size < len1)
                if (local_block_size > 0)
                {
                    memcpy((char *)rank_buffer(k) + j * local_rank_size * len2 +
                               (rank) * (div_up(global_len0, num_ranks))*local_rank_size * len2 + i * block_size * len2,
                           send_buf + k * rank_size * len2 + j * len1 * len2 + i * block_size * len2,
                           local_block_size * len2);
                }
            }
        }
    }
    num_threads = omp_get_max_threads();
    barrier_sync();
#pragma omp parallel for
    for (int i = 0; i < num_threads; ++i)
    {
        int64_t block_size = (recv_len + num_threads - 1) / num_threads;
        int64_t local_block_size = std::min(block_size, recv_len - i * block_size);
        if (local_block_size > 0)
        {
            memcpy(recv_buf + i * block_size, (char *)local_buffer() + i * block_size, local_block_size);
        }
    }
}
void shm_alltoall0(char *recv_buf, char *send_buf, int64_t len0, int64_t len1)
{
    if (num_ranks * len0 * len1 > shm_size)
    {
        fprintf(stderr,
                "buffer overflow: %d * %ld * %ld  = %ld > %ld\n",
                num_ranks,
                len0,
                len1,
                num_ranks * len0 * len1,
                shm_size);
        exit(-1);
    }

    int num_threads = omp_get_max_threads();
    // #pragma omp parallel for
    for (int64_t i = 0; i < num_threads; ++i)
    {
        {
            int64_t rank_size = div_up(len0, num_ranks);
            for (int64_t k = 0; k < num_ranks; ++k)
            {
                int64_t local_rank_size = std::min(rank_size, len0 - k * rank_size);
                int64_t block_size = div_up(local_rank_size * len1, num_threads);
                int64_t local_block_size = std::min(block_size, (local_rank_size * len1 - i * block_size));
                // if (k * block_size < len1)
                if (local_block_size > 0)
                {
                    memcpy((char *)rank_buffer(k) + (rank)*len1 + i * block_size,
                           send_buf + k * len1 + i * block_size,
                           local_block_size);
                    // fprintf(stderr,
                    //         "[rank %d] thread %ld copy to rank %ld, i=%ld, block_size=%ld, "
                    //         "local_block_size=%ld, dst_offset=%ld, src_offset=%ld, len=%d\n",
                    //         rank,
                    //         i,
                    //         k,
                    //         i,
                    //         block_size,
                    //         local_block_size,
                    //         (rank) * (len1) + i * block_size,
                    //         k * (len1) + i * block_size,
                    //         (int)local_block_size);
                }
            }
        }
    }
    barrier_sync();
#pragma omp parallel for
    for (int i = 0; i < num_threads; ++i)
    {
        int64_t block_size = (len0 * len1 + num_threads - 1) / num_threads;
        int64_t local_block_size = std::min(block_size, len0 * len1 - i * block_size);
        if (local_block_size > 0)
        {
            memcpy(recv_buf + i * block_size,
                   (char *)local_buffer() + i * block_size,
                   std::min(block_size, len0 * len1 - i * block_size));
        }
    }
}
template void shm_all_gather_cat<true>(
    char *recv_buf, const char *send_buf, size_t batch_dim, size_t res_leading_dim, size_t local_dim, size_t block_dim);
template void shm_all_gather_cat<false>(
    char *recv_buf, const char *send_buf, size_t batch_dim, size_t res_leading_dim, size_t local_dim, size_t block_dim);