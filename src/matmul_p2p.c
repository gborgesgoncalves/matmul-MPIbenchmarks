#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include "common.h"

#define TAG_A 0
#define TAG_B 1
#define TAG_C 2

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
    if (!n || !p || !m){
        if (rank == 0)
            fprintf(stderr, "USE: mpirun -np P %s A<n><p> B<p><m>\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    if (n % size != 0){
        if (rank == 0)
            fprintf(stderr, "USE: n needs to be divisible by the count of processes\n");
        MPI_Finalize();
        return EXIT_FAILURE;
    }
    
    const size_t rowsperblock = n / (size_t)size;          
    const int blocksizeA = (int)(rowsperblock * p);
    const int blocksizeB = (int)(p * m);  
    const int blocksizeC = (int)(rowsperblock * m);  

    if (rank == 0){
    //==============ROOT===============
        double *A = matrix_alloc(n, p);
        double *B = matrix_alloc(p, m);
        double *C = matrix_alloc(n, m);
        matrix_fill_random(A, n, p, 1);
        matrix_fill_random(B, p, m, 2);
        
        for (int i = 1; i < size; i++){
            MPI_Send(&A[(size_t)i * blocksizeA], blocksizeA, MPI_DOUBLE, i, TAG_A, MPI_COMM_WORLD);
            MPI_Send(B, blocksizeB, MPI_DOUBLE, i, TAG_B, MPI_COMM_WORLD);}

        matmul(A, B, C, rowsperblock, p, m);

        for (int i = 1; i < size; i++)
        MPI_Recv(&C[(size_t)i * blocksizeC], blocksizeC, MPI_DOUBLE, i, TAG_C, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        printf("Resultado C (%zu x %zu):\n", n, m);
        for (size_t i = 0; i < n; i++) {
            for (size_t j = 0; j < m; j++)
                printf("%8.4f%s", C[i * m + j], j + 1 == m ? "\n" : " ");
        }
        
        free(A); free(B); free(C);
    } else {
    //==============WORKERS===============
        double *A_local = matrix_alloc(rowsperblock, p);
        double *B = matrix_alloc(p, m);
        double *C_local = matrix_alloc(rowsperblock, m);

        MPI_Recv(A_local, blocksizeA, MPI_DOUBLE, 0, TAG_A, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        MPI_Recv(B,       blocksizeB, MPI_DOUBLE, 0, TAG_B, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        matmul(A_local, B, C_local, rowsperblock, p, m);

        MPI_Send(C_local, blocksizeC, MPI_DOUBLE, 0, TAG_C, MPI_COMM_WORLD);

        free(A_local); free(B); free(C_local);
    }

    MPI_Finalize();
    return EXIT_SUCCESS;
}