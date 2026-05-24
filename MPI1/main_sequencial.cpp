#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>

#define NPROCS 8

int main(int argc, char* argv[]) {
    int rank, new_rank, sendbuf, recvbuf, numtasks;
    
    int ranks_sum[2] = { 0, 1 };
    int ranks_prod[2] = { 2, 3 };
    int ranks_min[2] = { 4, 5 };
    int ranks_max[2] = { 6, 7 };

    MPI_Group orig_group, new_group;
    MPI_Comm new_comm;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &numtasks);

    if (numtasks != NPROCS) {
        MPI_Finalize();
        exit(0);
    }

    sendbuf = rank + 1;

    MPI_Comm_group(MPI_COMM_WORLD, &orig_group);

    if (rank == 0 || rank == 1) {
        MPI_Group_incl(orig_group, 2, ranks_sum, &new_group);
    }
    else if (rank == 2 || rank == 3) {
        MPI_Group_incl(orig_group, 2, ranks_prod, &new_group);
    }
    else if (rank == 4 || rank == 5) {
        MPI_Group_incl(orig_group, 2, ranks_min, &new_group);
    }
    else {
        MPI_Group_incl(orig_group, 2, ranks_max, &new_group);
    }

    MPI_Comm_create(MPI_COMM_WORLD, new_group, &new_comm);

    MPI_Group_rank(new_group, &new_rank);

    if (rank == 0 || rank == 1) {
        MPI_Allreduce(&sendbuf, &recvbuf, 1, MPI_INT, MPI_SUM, new_comm);
        printf("SUM: %d\n", recvbuf);
    }
    else if (rank == 2 || rank == 3) {
        MPI_Allreduce(&sendbuf, &recvbuf, 1, MPI_INT, MPI_PROD, new_comm);
        printf("PROD: %d\n", recvbuf);
    }
    else if (rank == 4 || rank == 5) {
        MPI_Allreduce(&sendbuf, &recvbuf, 1, MPI_INT, MPI_MIN, new_comm);
        printf("MIN: %d\n", recvbuf);
    }
    else {
        MPI_Allreduce(&sendbuf, &recvbuf, 1, MPI_INT, MPI_MAX, new_comm);
        printf("MAX: %d\n", recvbuf);
    }

    MPI_Group_free(&new_group);
    MPI_Group_free(&orig_group);
    MPI_Comm_free(&new_comm);

    MPI_Finalize();
    return 0;
}