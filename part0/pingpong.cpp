#include <cstdio>
#include <vector>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank;
    int size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != 2) {
        if (rank == 0) {
            std::fprintf(stderr, "Run this benchmark with exactly two ranks.\n");
        }
        MPI_Finalize();
        return 1;
    }

    char host[MPI_MAX_PROCESSOR_NAME];
    int host_length;
    MPI_Get_processor_name(host, &host_length);
    std::fprintf(stderr, "rank=%d host=%s\n", rank, host);

    constexpr int max_bytes = 16 * 1024 * 1024;
    constexpr int warmup_rounds = 2;
    std::vector<unsigned char> buffer(max_bytes, 0);

    auto exchange = [&](int bytes, int rounds) {
        for (int i = 0; i < rounds; ++i) {
            if (rank == 0) {
                MPI_Send(buffer.data(), bytes, MPI_BYTE, 1, 0, MPI_COMM_WORLD);
                MPI_Recv(buffer.data(), bytes, MPI_BYTE, 1, 1,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            } else {
                MPI_Recv(buffer.data(), bytes, MPI_BYTE, 0, 0,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                MPI_Send(buffer.data(), bytes, MPI_BYTE, 0, 1, MPI_COMM_WORLD);
            }
        }
    };

    if (rank == 0) {
        std::puts("bytes,reps,roundtrip_s,oneway_s");
    }

    for (int bytes = 8; bytes <= max_bytes; bytes *= 2) {
        int reps = 10;
        if (bytes <= 64 * 1024) {
            reps = 100;
        } else if (bytes <= 1024 * 1024) {
            reps = 30;
        }

        exchange(bytes, warmup_rounds);
        MPI_Barrier(MPI_COMM_WORLD);

        const double start = rank == 0 ? MPI_Wtime() : 0.0;
        exchange(bytes, reps);

        if (rank == 0) {
            const double roundtrip = (MPI_Wtime() - start) / reps;
            std::printf("%d,%d,%.12g,%.12g\n",
                        bytes, reps, roundtrip, roundtrip / 2.0);
            std::fflush(stdout);
        }
    }

    MPI_Finalize();
    return 0;
}
