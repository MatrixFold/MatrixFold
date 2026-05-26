#include <mpi.h>
#include <stdio.h>
#include <algorithm>
#include <string.h>
constexpr int COMM_THREADS = 8;
// void omp_all_gather(char* recv_buf, const char* send_buf, size_t len)
// {
//     int local_rank;
//     int num_procs;

//     MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
//     MPI_Comm_size(MPI_COMM_WORLD, &num_procs);
//     // #pragma omp parallel for num_threads(COMM_THREADS)
//     for (int i = 0; i < COMM_THREADS; ++i)
//     {
//         size_t block_size = (len + COMM_THREADS - 1) / COMM_THREADS;
//         size_t local_block_size = block_size;
//         if (i == COMM_THREADS - 1)
//         {
//             local_block_size = std::min(block_size, len - block_size * (COMM_THREADS-1));
//         }
//         for (int dest = 0; dest <num_procs; ++dest)
//         {
//             if (dest == local_rank)
//             {
//                 memcpy(recv_buf + dest * len + i * block_size, send_buf + i * block_size, local_block_size);
//             }
//             else
//             {
//                 MPI_Status status;
//                 MPI_Sendrecv(send_buf + i * block_size, local_block_size, MPI_CHAR, dest, i,
//                             recv_buf + dest * len + i * block_size, local_block_size, MPI_CHAR, dest, i,
//                             MPI_COMM_WORLD, &status);
//             }
//         }
//     }
// }

static int base = 0;
void omp_all_gather(char *recv_buf, const char *send_buf, size_t len)
{
    int local_rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &local_rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

#pragma omp parallel for num_threads(2)
    for (int i = 0; i < COMM_THREADS; ++i)
    {
        size_t block_size = (len + COMM_THREADS - 1) / COMM_THREADS;
        size_t start = i * block_size;

        if (start >= len)
        {
            continue; // 跳过无效分块
        }

        size_t remaining = len - start;
        size_t local_block_size = std::min(block_size, remaining);

        for (int dest = 0; dest < num_procs; ++dest)
        {
            char *dest_ptr = recv_buf + dest * len + start;
            const char *src_ptr = send_buf + start;

            if (dest == local_rank)
            {
                // if (1) {
                memcpy(dest_ptr, src_ptr, local_block_size);
            }
            else
            {
                MPI_Status status;
                auto res = MPI_Sendrecv(src_ptr,
                                        local_block_size,
                                        MPI_CHAR,
                                        dest,
                                        i + base,
                                        dest_ptr,
                                        local_block_size,
                                        MPI_CHAR,
                                        dest,
                                        i + base,
                                        MPI_COMM_WORLD,
                                        &status);

                fprintf(stderr, "ret: %d\n", res);
                // if (status.MPI_ERROR != MPI_SUCCESS) {
                //     char err_string[MPI_MAX_ERROR_STRING];
                //     int err_len;
                //     MPI_Error_string(status.MPI_ERROR, err_string, &err_len);
                //     fprintf(stderr, "MPI_Sendrecv failed: %s\n", err_string);
                // }
            }
        }
    }
    base += 8;
}