#ifndef MATMUL_COMMON_H
#define MATMUL_COMMON_H

#include <stddef.h>

size_t parse_size(const char *text);

double *matrix_alloc(size_t rows, size_t cols);

void matrix_fill_random(double *m, size_t rows, size_t cols, unsigned seed);

void matmul(const double *a, const double *b, double *c,
            size_t rows, size_t p, size_t m);

double matrix_max_abs_diff(const double *x, const double *y, size_t count);

#endif