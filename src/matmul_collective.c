#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include "common.h"

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    //======CHECK=======
    if (argc < 4) {
        if (rank == 0)
            fprintf(stderr, "USE: mpirun -np P %s n p m\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    size_t n = parse_size(argv[1]);
    size_t p = parse_size(argv[2]);
    size_t m = parse_size(argv[3]);

    //======CHECK=======
    if (!n || !p || !m) {
        if (rank == 0)
            fprintf(stderr, "USE: mpirun -np P %s A<n><p> B<p><m>\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    if (n % (size_t)size != 0) {
        if (rank == 0)
            fprintf(stderr, "USE: n needs to be divisible by the count of processes\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const size_t rowsperblock = n / (size_t)size;
    const int blocksizeA = (int)(rowsperblock * p);  
    const int blocksizeB = (int)(p * m);             
    const int blocksizeC = (int)(rowsperblock * m);   

    double *A_local = matrix_alloc(rowsperblock, p);
    double *B       = matrix_alloc(p, m);
    double *C_local = matrix_alloc(rowsperblock, m);

    double *A = NULL;
    double *C = NULL;

    if (rank == 0) {
        A = matrix_alloc(n, p);
        C = matrix_alloc(n, m);
        matrix_fill_random(A, n, p, 1);
        matrix_fill_random(B, p, m, 2);
    }


    MPI_Scatter(A,       blocksizeA, MPI_DOUBLE,
                A_local, blocksizeA, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Bcast(B, blocksizeB, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    matmul(A_local, B, C_local, rowsperblock, p, m);

    MPI_Gather(C_local, blocksizeC, MPI_DOUBLE,
               C,       blocksizeC, MPI_DOUBLE,
               0, MPI_COMM_WORLD);

    if (rank == 0) {
        printf("Resultado C (%zu x %zu):\n", n, m);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < m; j++)
                printf("%8.4f%s", C[i * m + j], j + 1 == m ? "\n" : " ");
        }
    }

    free(A_local);
    free(B);
    free(C_local);
    free(A); 
    free(C);

    MPI_Finalize();
    return EXIT_SUCCESS;
}