#include <cstdio>
#include <mpi.h>

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank;
    int size;
    char host[MPI_MAX_PROCESSOR_NAME];
    int host_length;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(host, &host_length);

    std::printf("rank=%d size=%d host=%s\n", rank, size, host);

    MPI_Finalize();
    return 0;
}
