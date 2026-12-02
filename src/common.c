#include "common.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>

double *matrix_alloc(size_t rows, size_t cols) {
    double *m = calloc(rows * cols, sizeof(double));
    if (!m) {
        fprintf(stderr, "erro: falha ao alocar %zu x %zu doubles\n", rows, cols);
        exit(EXIT_FAILURE);
    }
    return m;
}

void matrix_fill_random(double *m, size_t rows, size_t cols, unsigned seed) {
    srand(seed);
    for (size_t i = 0; i < rows * cols; i++)
        m[i] = (double)rand() / ((double)RAND_MAX + 1.0);
}

void matmul(const double *a, const double *b, double *c,
                  size_t rows, size_t p, size_t m) {
    for (size_t i = 0; i < rows; i++)
        for (size_t k = 0; k < p; k++) {
            const double aik = a[i * p + k];
            for (size_t j = 0; j < m; j++)
                c[i * m + j] += aik * b[k * m + j];
        }
}

double matrix_max_abs_diff(const double *x, const double *y, size_t count) {
    double max = 0.0;
    for (size_t i = 0; i < count; i++) {
        double d = fabs(x[i] - y[i]);
        if (d > max) max = d;
    }
    return max;
}

size_t parse_size(const char *text) {
    char *end = NULL;
    long v = strtol(text, &end, 10);
    return (end && *end == '\0' && v > 0) ? (size_t)v : 0;
}