#pragma once
#include <cmath>
#include <cfloat>

#ifdef __CUDACC__
#define MATRIX_INLINE __host__ __device__ __forceinline__
#else
#define MATRIX_INLINE inline
#endif

// A cyclic Jacobi rotation removes one off-diagonal entry of a symmetric matrix.
// V stores eigenvectors as C-order columns. A is updated in the same coordinates.
MATRIX_INLINE void rotate_pair(double* A, double* V, int p, int q) {
    const double off_diagonal = A[3*p+q];
    if (off_diagonal == 0.0) return;
    const double half_diagonal_difference = 0.5*(A[3*q+q] - A[3*p+p]);
    const double denominator = half_diagonal_difference +
        copysign(hypot(half_diagonal_difference, off_diagonal), half_diagonal_difference);
    const double tangent = off_diagonal/denominator;
    const double cosine = 1.0/sqrt(1.0 + tangent*tangent);
    const double sine = tangent*cosine;
    A[3*p+p] -= tangent*off_diagonal;
    A[3*q+q] += tangent*off_diagonal;
    A[3*p+q] = A[3*q+p] = 0.0;
    for (int row=0; row<3; ++row) {
        if (row != p && row != q) {
            const double old_p = A[3*row+p];
            const double old_q = A[3*row+q];
            A[3*row+p] = A[3*p+row] = cosine*old_p - sine*old_q;
            A[3*row+q] = A[3*q+row] = sine*old_p + cosine*old_q;
        }
        const double old_vp = V[3*row+p];
        const double old_vq = V[3*row+q];
        V[3*row+p] = cosine*old_vp - sine*old_vq;
        V[3*row+q] = sine*old_vp + cosine*old_vq;
    }
}

MATRIX_INLINE void symmetric_eigh3(const double* input, double* eigenvalues, double* V) {
    double A[9];
    double scale = 0.0;
    for (int row=0; row<3; ++row) {
        for (int col=0; col<3; ++col) {
            // Matches JAX eigh's default symmetrisation without overflowing a+b.
            A[3*row+col] = 0.5*input[3*row+col] + 0.5*input[3*col+row];
            scale = fmax(scale, fabs(A[3*row+col]));
            V[3*row+col] = row == col ? 1.0 : 0.0;
        }
    }
    if (scale == 0.0) {
        eigenvalues[0] = eigenvalues[1] = eigenvalues[2] = 0.0;
        return;
    }
    // Scaling makes the stopping rule relative and avoids large intermediate values.
    for (int entry=0; entry<9; ++entry) A[entry] /= scale;
    for (int sweep=0; sweep<12; ++sweep) {
        const double largest_off_diagonal = fmax(fabs(A[1]), fmax(fabs(A[2]), fabs(A[5])));
        if (largest_off_diagonal <= 4.0*DBL_EPSILON) break;
        rotate_pair(A,V,0,1);
        rotate_pair(A,V,0,2);
        rotate_pair(A,V,1,2);
    }
    for (int col=0; col<3; ++col) eigenvalues[col] = A[3*col+col]*scale;
    // Ascending eigenvalues, with the corresponding eigenvector columns.
    for (int p=0; p<2; ++p) {
        for (int q=p+1; q<3; ++q) {
            if (eigenvalues[p] > eigenvalues[q]) {
                const double saved_value=eigenvalues[p];
                eigenvalues[p]=eigenvalues[q]; eigenvalues[q]=saved_value;
                for (int row=0; row<3; ++row) {
                    const double saved_vector=V[3*row+p];
                    V[3*row+p]=V[3*row+q]; V[3*row+q]=saved_vector;
                }
            }
        }
    }
}

MATRIX_INLINE void symmetric_exp3(const double* input, double* output) {
    double values[3], vectors[9];
    symmetric_eigh3(input, values, vectors);
    for(int col=0; col<3; ++col) values[col]=exp(values[col]);
    for(int row=0; row<3; ++row) {
        for(int col=0; col<3; ++col) {
            double value=0.0;
            for(int direction=0; direction<3; ++direction)
                value += vectors[3*row+direction]*values[direction]*vectors[3*col+direction];
            output[3*row+col]=value;
        }
    }
}
