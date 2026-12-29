#include <cuda_runtime.h>
#include <cstdint>
// Shared symmetric 3x3 matrix routines (formerly jacobi3.h).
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

MATRIX_INLINE double symmetric_max_eigenvalue3(const double* input) {
    double values[3], vectors[9];
    symmetric_eigh3(input, values, vectors);
    return values[2];
}

MATRIX_INLINE void symmetric_exp3(const double* input, double* output, double largest_eigenvalue_limit = DBL_MAX) {
    double values[3], vectors[9];
    symmetric_eigh3(input, values, vectors);
    const double excess = fmax(values[2] - largest_eigenvalue_limit, 0.0);
    for (int col = 0; col < 3; ++col) values[col] = exp(values[col] - excess);
    for(int row=0; row<3; ++row) {
        for(int col=0; col<3; ++col) {
            double value=0.0;
            for(int direction=0; direction<3; ++direction)
                value += vectors[3*row+direction]*values[direction]*vectors[3*col+direction];
            output[3*row+col]=value;
        }
    }
}


// First candidate: one CUDA thread owns one complete symmetric 3x3 matrix.
// The matrices use the same row-major layout as the JAX FFI buffers.
__global__ void eigh3_kernel(const double* matrices, double* eigenvalues,
                             double* eigenvectors, int64_t matrix_count) {
    const int64_t matrix = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (matrix >= matrix_count) return;
    symmetric_eigh3(matrices+9*matrix, eigenvalues+3*matrix, eigenvectors+9*matrix);
}

extern "C" cudaError_t launch_eigh3(cudaStream_t stream, const double* matrices,
                                    double* eigenvalues, double* eigenvectors,
                                    int64_t matrix_count) {
    if (matrix_count == 0) return cudaSuccess;
    constexpr int threads_per_block=128;
    const int blocks=int((matrix_count+threads_per_block-1)/threads_per_block);
    eigh3_kernel<<<blocks,threads_per_block,0,stream>>>(matrices,eigenvalues,eigenvectors,matrix_count);
    return cudaGetLastError(); // No device synchronisation or host copy here.
}

__global__ void exp3_kernel(const double* matrices, double* exponentials, int64_t matrix_count) {
    const int64_t matrix=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(matrix>=matrix_count) return;
    symmetric_exp3(matrices+9*matrix,exponentials+9*matrix);
}
extern "C" cudaError_t launch_exp3(cudaStream_t stream,const double* matrices,
                                   double* exponentials,int64_t matrix_count) {
    if(matrix_count==0) return cudaSuccess;
    constexpr int threads_per_block=128;
    const int blocks=int((matrix_count+threads_per_block-1)/threads_per_block);
    exp3_kernel<<<blocks,threads_per_block,0,stream>>>(matrices,exponentials,matrix_count);
    return cudaGetLastError();
}

__device__ double log_stretch_pair(double lambda_i, double lambda_j, double m_ij, double m_ji) {
    
    double d = log(lambda_j) - log(lambda_i);
    double a = fabs(d);

    if (a == 0.0) {
        return m_ij + m_ji;
    }

    double factor = a / (-expm1(-a));
    double q = exp(-a);

        if (d >= 0.0) {
        return factor * (m_ij + q * m_ji);
    }

    return factor * (q * m_ij + m_ji);
}

__device__ void polymerSource (const double* P, const double* GradU, double* S, double Wi, double L, bool includeRelaxation) {

    double Psi[9] = {P[0], P[3], P[4],
                     P[3], P[1], P[5],
                     P[4], P[5], P[2]
                    };

    double mu[3], R[9], lam[3];

    symmetric_eigh3(Psi, mu, R);

    for (int i = 0; i < 3; i++) {
        lam[i] = exp(mu[i]);
    }

    double B[9] = {};
    double M[9] = {};

    // B = R^T * GradU
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                B[3*i+j] += R[3*k+i] * GradU[3*k+j];
            }
        }
    }

    // M = B * R
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                M[3*i+j] += B[3*i+k] * R[3*k+j];
            }
        }
    }

    double W[9] = {};

    //diagonal components
    for (int i = 0; i < 3; i++) {
        W[3*i+i] = 2*M[3*i+i];   
    }

    //off-diagonal components
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            double value = log_stretch_pair(lam[i], lam[j], M[3*i+j], M[3*j+i]);
        W[3*i+j] = value;
        W[3*j+i] = value;
        }
    }

    if (includeRelaxation) {

        double traceA = lam[0] + lam[1] + lam[2];

        double f = (L*L - 3.0) / (L*L - traceA);

        for (int i = 0; i < 3; ++i) {
            W[3*i+i] += (1.0 / lam[i] - f) / Wi;
        }
    }

    //stretching = R * W * R^T
    double C[9] = {};
    double stretching[9] = {};

    // C = R * W
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                C[3*i+j] += R[3*i+k] * W[3*k+j];
            }
        }
    }

    // stretching = C * R^T
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            for (int k = 0; k < 3; ++k) {
                stretching[3*i+j] += C[3*i+k] * R[3*j+k];
            }
        }
    }

    S[0] = stretching[0]; //S11
    S[1] = stretching[4]; //S22
    S[2] = stretching[8]; //S33
    S[3] = stretching[1]; //S12
    S[4] = stretching[2]; //S13
    S[5] = stretching[5]; //S23
}

__global__ void polymerSource_kernel(const double* P, const double* GradU, double* S, const double* Wi, const double* L, bool includeRelaxation, int64_t cell_count) {
    const int64_t cell = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (cell >= cell_count) return;
    polymerSource(P + 6 * cell, GradU + 9 * cell, S + 6 * cell, Wi[0], L[0], includeRelaxation);
}

extern "C" cudaError_t launch_polymerSource(cudaStream_t stream, const double* P, const double* GradU, double* S, 
                                            const double* Wi, const double* L, bool includeRelaxation, int64_t cell_count) {
    if (cell_count == 0) return cudaSuccess;
    constexpr int threads_per_block = 128;
    const int blocks = int((cell_count + threads_per_block - 1) / threads_per_block);
    polymerSource_kernel<<<blocks, threads_per_block, 0, stream>>>(P, GradU, S, Wi, L, includeRelaxation, cell_count);
    return cudaGetLastError();
}

__device__ void reconstructTensor(const double* B, const double* G, const double* H, const double* d, double* reconstructed) {
    for (int v = 0; v < 9; ++v) {

        double linear = 0.0;
        double quadratic = 0.0;

        for (int i = 0; i < 3; ++i) {

            linear += G[3*v + i] * d[i];

            for (int j = 0; j < 3; ++j) {

                quadratic += H[9*v + 3*i + j] * d[i] * d[j];
            }
        }

        reconstructed[v] = B[v] + linear + 0.5 * quadratic;
    }
}

__device__ void reflectTensor(double* B, const double* normal) {
    double Q[9];

    // Construct reflection matrix
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            Q[3*i+j] = (i == j ? 1.0 : 0.0) - 2.0*normal[i]*normal[j];
        }
    }

    double C[9] = {};
    double reflected[9] = {};

    // C = Q * B
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                C[3*i+j] += Q[3*i+k]*B[3*k+j];

    // reflected = C * Q^T
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k)
                reflected[3*i+j] += C[3*i+k]*Q[3*j+k];

    // Enforce symmetry
    for (int v = 0; v < 9; ++v)
        B[v] = 0.5*(B[v] + reflected[v]);
}

__global__ void faceTraction_kernel(const double* B, const double* G, const double* H, const double* B_boundary, const int32_t* owners, const int32_t* neighbours,
                                    const double* cell_centroids, const double* xN, const bool* connected, const bool* dirichlet, const double* interp_weight, 
                                    const double* points, const double* weights, const double* Sf, const bool* symmetry, const double* normals,
                                    const bool* symmetry_odd, const double* L, bool coupled_boundary, bool pseudo_2D, 
                                    int64_t face_count, int quadrature_count, double* output) {

    const int64_t face = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;

    if (face >= face_count) return;

    const int64_t owner = owners[face];
    const int64_t neighbour = neighbours[face];

    const double weight = interp_weight[face];
    const double stress_scale = L[0]*L[0] - 3.0;
    double face_limit = DBL_MAX;
    if (connected[face] || !dirichlet[face]) {
        face_limit = symmetric_max_eigenvalue3(B + 9*owner);
        if (connected[face]) {
            face_limit = fmax(face_limit, symmetric_max_eigenvalue3(B + 9*neighbour));
        }
    }

    double area[3] = {Sf[3*face], Sf[3*face+1], pseudo_2D ? 0.0 : Sf[3*face+2]};
    double traction[3] = {};

    for (int q = 0; q < quadrature_count; ++q) {

        const int64_t index = face*quadrature_count + q;

        const double quadrature_weight = weights[index];
        const double* position = points + 3*index;

        double d_owner[3];

        for (int i = 0; i < 3; ++i)
            d_owner[i] = position[i] - cell_centroids[3*owner+i];

        double B_face[9];

        // Internal and periodic faces
        if (connected[face]) {

            double d_neighbour[3];

            for (int i = 0; i < 3; ++i)
                d_neighbour[i] = position[i] - xN[3*face+i];

            double B_owner[9];
            double B_neighbour[9];

            reconstructTensor(B + 9*owner, G + 27*owner, H + 81*owner, d_owner, B_owner);
            reconstructTensor(B + 9*neighbour, G + 27*neighbour, H + 81*neighbour, d_neighbour, B_neighbour);

            for (int v = 0; v < 9; ++v)
                B_face[v] = weight*B_owner[v] + (1.0-weight)*B_neighbour[v];
        }

        // Physical boundary faces
        else {

            if (dirichlet[face]) {

                for (int v = 0; v < 9; ++v)
                    B_face[v] = B_boundary[9*face+v];
            }
            else {

                reconstructTensor(B + 9*owner, G + 27*owner, H + 81*owner, d_owner, B_face);
            }

            if (coupled_boundary) {

                if (symmetry[face])
                    reflectTensor(B_face, normals + 3*face);
            }
            else {

                for (int v = 0; v < 9; ++v)
                    if (symmetry_odd[9*face+v])
                        B_face[v] = 0.0;
            }
        }

        // Shift all log eigenvalues equally if the reconstructed maximum
        // exceeds the adjacent cell envelope. Limit before exponentiating.
        double tau[9];
        symmetric_exp3(B_face, tau, face_limit);

        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                tau[3*i+j] = stress_scale*tau[3*i+j]
                             - (i == j ? 1.0 : 0.0);

        // Accumulate weighted traction
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                traction[i] += quadrature_weight
                               * tau[3*i+j]*area[j];
    }

    // Write integrated face traction
    for (int i = 0; i < 3; ++i)
        output[3*face+i] = traction[i];
}

extern "C" cudaError_t launch_faceTraction(cudaStream_t stream, const double* B, const double* G, const double* H, const double* B_boundary, const int32_t* owners,
                                           const int32_t* neighbours, const double* cell_centroids, const double* xN, const bool* connected, const bool* dirichlet, 
                                           const double* interp_weight, const double* points, const double* weights, const double* Sf, const bool* symmetry,
                                           const double* normals, const bool* symmetry_odd, const double* L, bool coupled_boundary, bool pseudo_2D,
                                           int64_t face_count, int quadrature_count, double* output) {
    if (face_count == 0) return cudaSuccess;
    constexpr int threads_per_block = 128;
    const int blocks = int((face_count + threads_per_block - 1) / threads_per_block);
    faceTraction_kernel<<<blocks, threads_per_block, 0, stream>>>(B, G, H, B_boundary, owners, neighbours, cell_centroids, xN, connected, dirichlet, interp_weight, points, weights, Sf,
                                                                  symmetry, normals, symmetry_odd, L, coupled_boundary, pseudo_2D, face_count, quadrature_count, output);
    return cudaGetLastError();
}


__device__ void quadraticWLS(const double* values, const int32_t* q_ids, const double* q_ai, const int32_t* q_bf, const double* q_h, const double* q_inverse,
                             const double* q_lifting, const double* bc, const double* nbc, const bool* dmask, const bool* nmask, int64_t cell,
                             int component, int nvar, int stencil_count, int boundary_count, int operator_count, double* coefficients) {

    const int64_t index = cell * nvar + component;
    const int op = operator_count == 1 ? 0 : component;
    const double phi_c = values[index];
    const double h = q_h[cell];

    double rhs[9] = {};

    for (int s = 0; s < stencil_count; ++s)
    {
        const int64_t slot = cell * stencil_count + s;
        const int64_t neighbour = q_ids[slot];

        const double difference =
            values[neighbour * nvar + component] - phi_c;

        for (int i = 0; i < 9; ++i)
        {
            rhs[i] += q_ai[slot * 9 + i] * difference;
        }
    }

    const int64_t operator_index = cell * operator_count + op;
    const double* Q = q_inverse + operator_index * 81;

    double a[9] = {};

    for (int i = 0; i < 9; ++i)
    {
        for (int j = 0; j < 9; ++j)
        {
            a[i] += Q[i * 9 + j] * rhs[j];
        }
    }

    const double* L = q_lifting + operator_index * 9 * boundary_count;

    for (int b = 0; b < boundary_count; ++b)
    {
        const int64_t face = q_bf[cell * boundary_count + b];
        const int64_t face_index = face * nvar + component;

        double boundary_rhs = 0.0;

        if (dmask[face_index])
        {
            boundary_rhs = bc[face_index] - phi_c;
        }
        else if (nmask[face_index])
        {
            boundary_rhs = h * nbc[face_index];
        }

        for (int i = 0; i < 9; ++i)
        {
            a[i] += L[i * boundary_count + b] * boundary_rhs;
        }
    }

    for (int i = 0; i < 9; ++i)
    {
        coefficients[i] = a[i];
    }
}

__global__ void quadraticWLS_kernel(const double* values, const int32_t* q_ids, const double* q_ai, const int32_t* q_bf, const double* q_h, const double* q_inverse,
                                    const double* q_lifting, const double* bc, const double* nbc, const bool* dmask, const bool* nmask, int64_t cell_count,
                                    int nvar, int stencil_count, int boundary_count, int operator_count, double* coefficients){
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= cell_count * nvar) return;

    const int64_t cell = index / nvar;
    const int component = index % nvar;

    quadraticWLS(values, q_ids, q_ai, q_bf, q_h, q_inverse, q_lifting, bc, nbc, dmask, nmask, cell, component, nvar, stencil_count, boundary_count,
                 operator_count, coefficients + index * 9);
}

__device__ __forceinline__ void gradientWLS(const double* a, double h, double* G){
    for (int i = 0; i < 3; ++i)
    {
        G[i] = a[i] / h;
    }
}

__device__ __forceinline__ void hessianWLS(const double* a, double h, double* H) {
    const double inv_h2 = 1.0 / (h * h);

    H[0] = a[3] * inv_h2;
    H[1] = a[6] * inv_h2;
    H[2] = a[7] * inv_h2;

    H[3] = H[1];
    H[4] = a[4] * inv_h2;
    H[5] = a[8] * inv_h2;

    H[6] = H[2];
    H[7] = H[5];
    H[8] = a[5] * inv_h2;
}

__global__ void gradientHessian_kernel(const double* coefficients, const double* q_h, int64_t cell_count, int nvar, double* G, double* H){
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= cell_count * nvar) return;

    const int64_t cell = index / nvar;
    const double* a = coefficients + index * 9;
    const double h = q_h[cell];

    gradientWLS(a, h, G + index * 3);
    hessianWLS(a, h, H + index * 9);
}

__device__ __forceinline__ double reconstructValue(double phi_c, const double* G, const double* H, const double* r){
    double value = phi_c;

    for (int i = 0; i < 3; ++i)
    {
        value += G[i] * r[i];

        for (int j = 0; j < 3; ++j)
        {
            value += 0.5 * H[i * 3 + j] * r[i] * r[j];
        }
    }

    return value;
}

__device__ __forceinline__ void reconstructGradient(const double* G, const double* H, const double* r, double* Gf) {
    for (int i = 0; i < 3; ++i)
    {
        Gf[i] = G[i];

        for (int j = 0; j < 3; ++j)
        {
            Gf[i] += H[i * 3 + j] * r[j];
        }
    }
}

__device__ __forceinline__ double divergenceFlux(const double* flux, const int32_t* cell_faces, const double* cell_face_sign, const double* cell_volumes, int64_t cell,
                                                 int component, int nvar, int faces_per_cell) {
    double sum = 0.0;

    for (int f = 0; f < faces_per_cell; ++f)
    {
        const int64_t slot = cell * faces_per_cell + f;

        const double sign = cell_face_sign[slot];

        if (sign == 0.0) continue;

        const int64_t face = cell_faces[slot];

        sum += sign * flux[face * nvar + component];
    }
    return sum / cell_volumes[cell];
}

__global__ void divergenceFlux_kernel(const double* flux, const int32_t* cell_faces, const double* cell_face_sign, const double* cell_volumes, int64_t cell_count,
                                      int nvar, int faces_per_cell, double* divergence){
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (index >= cell_count * nvar) return;

    const int64_t cell = index / nvar;
    const int component = index % nvar;

    divergence[index] = divergenceFlux(flux, cell_faces, cell_face_sign, cell_volumes, cell, component, nvar, faces_per_cell);
}

__device__ __forceinline__ double quadraticForm(const double* H, const double* r){
    double result = 0.0;

    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            result += r[i] * H[i * 3 + j] * r[j];
        }
    }

    return result;
}

__device__ __forceinline__ double diffusionFluxInternal(double phi_O, double phi_N, const double* GO, const double* GN, const double* HO, const double* HN,
                                                        const double* rO, const double* rN, const double* k, double alpha, double w) {
    double GOf[3];
    double GNf[3];

    reconstructGradient(GO, HO, rO, GOf);
    reconstructGradient(GN, HN, rN, GNf);

    const double qO = quadraticForm(HO, rO);
    const double qN = quadraticForm(HN, rN);

    const double curvature = 0.5 * (qN - qO);

    double flux = alpha * (phi_N - phi_O - curvature);

    for (int i = 0; i < 3; ++i)
    {
        const double Gf = w * GOf[i] + (1.0 - w) * GNf[i];
        flux += Gf * k[i];
    }
    return flux;
}

__device__ __forceinline__ double diffusionFluxBoundary(double phi_O, double phi_bc, const double* GO, const double* HO, const double* rO,
                                                        const double* covariance, const double* k, double alpha) {
    double GOf[3];

    reconstructGradient(GO, HO, rO, GOf);

    double qO = quadraticForm(HO, rO);

    for (int i = 0; i < 9; ++i)
    {
        qO -= HO[i] * covariance[i];
    }

    double flux = alpha * (phi_bc - phi_O + 0.5 * qO);

    for (int i = 0; i < 3; ++i)
    {
        flux += GOf[i] * k[i];
    }
    return flux;
}

__global__ void diffusionFlux_kernel(const double* values, const double* G, const double* H, const double* bulk_G, const double* bulk_H, const double* bc,
                                     const double* nbc, const int32_t* owners, const int32_t* neighbours, const bool* connected, const bool* dmask,
                                     const bool* nmask, const double* rO, const double* rN, const double* covariance, const double* k, const double* alpha,
                                     const double* interp_weight, const double* face_areas, const double* normals, const bool* symmetry, const bool* impermeable,
                                     bool coupled_velocity, int64_t face_count, int nvar, double* output) {
    const int64_t face = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;

    if (face >= face_count) return;

    const int64_t owner = owners[face];
    const int64_t neighbour = neighbours[face];

    double flux[9] = {};

    // Velocity boundary faces use unconstrained WLS.
    const bool use_bulk = nvar == 3 && !connected[face];
    const double* owner_G = use_bulk ? bulk_G : G;
    const double* owner_H = use_bulk ? bulk_H : H;

    for (int v = 0; v < nvar; ++v)
    {
        const int64_t O = owner*nvar + v;
        const int64_t N = neighbour*nvar + v;
        const int64_t F = face*nvar + v;

        if (connected[face])
        {
            flux[v] = diffusionFluxInternal(values[O], values[N], G + O*3, G + N*3, H + O*9, H + N*9, rO + face*3, rN + face*3, 
                                            k + face*3, alpha[face], interp_weight[face]);
        }
        else
        {
            flux[v] = diffusionFluxBoundary(values[O], bc[F], owner_G + O*3, owner_H + O*9, rO + face*3, covariance + face*9, k + face*3, alpha[face]);
        }
    }

    // Tensor symmetry
    if (nvar == 9 && symmetry[face])
    {
        double homogeneous[9];

        for (int v = 0; v < 9; ++v)
            homogeneous[v] = flux[v] - alpha[face]*bc[face*9+v];

        double even[9];

        for (int v = 0; v < 9; ++v)
            even[v] = homogeneous[v];

        reflectTensor(even, normals + face*3);

        for (int v = 0; v < 9; ++v)
            flux[v] = homogeneous[v] - even[v];
    }

    // Coupled velocity slip/symmetry
    else if (nvar == 3 && coupled_velocity
             && impermeable[face])
    {
        const double* normal = normals + face*3;
        double normal_flux = 0.0;
        double prescribed_normal = 0.0;

        for (int v = 0; v < 3; ++v)
        {
            const int64_t F = face*3 + v;
            normal_flux += (flux[v] - alpha[face]*bc[F])*normal[v];
            prescribed_normal += nbc[F]*face_areas[face]*normal[v];
        }

        for (int v = 0; v < 3; ++v)
        {
            const int64_t F = face*3 + v;
            flux[v] = normal_flux*normal[v] + nbc[F]*face_areas[face] - prescribed_normal*normal[v];
        }
    }

    // Ordinary Dirichlet/Neumann boundaries
    else if (!connected[face])
    {
        for (int v = 0; v < nvar; ++v)
        {
            const int64_t F = face*nvar + v;

            if (!dmask[F])
                flux[v] = nmask[F] ? nbc[F]*face_areas[face] : 0.0;
        }
    }

    for (int v = 0; v < nvar; ++v)
        output[face*nvar + v] = flux[v];
}

__device__ __forceinline__ void correctFaceVelocity(const double* Uf, const double* Sf, double face_flux, double* corrected){
    double dot = 0.0;
    double area_squared = 0.0;

    for (int i = 0; i < 3; ++i)
    {
        dot += Uf[i] * Sf[i];
        area_squared += Sf[i] * Sf[i];
    }

    const double correction =
        (face_flux - dot) / area_squared;

    for (int i = 0; i < 3; ++i)
        corrected[i] = Uf[i] + correction * Sf[i];
}

__global__ void gaussFaceFlux_kernel(const double* Uf, const double* Sf, const double* face_flux, int64_t face_count, bool pseudo_2D, double* output){
    const int64_t face = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;

    if (face >= face_count) return;

    const double* area = Sf + face*3;
    double corrected[3];

    correctFaceVelocity(Uf + face*3, area, face_flux[face], corrected);

    for (int i = 0; i < 3; ++i)
    {
        for (int j = 0; j < 3; ++j)
        {
            output[face*9 + i*3 + j] = (pseudo_2D && j == 2) ? 0.0 : corrected[i]*area[j];
        }
    }
}

extern "C" cudaError_t launch_quadraticWLS(cudaStream_t stream, const double* values, const int32_t* q_ids, const double* q_ai, const int32_t* q_bf, const double* q_h,
                                           const double* q_inverse, const double* q_lifting, const double* bc, const double* nbc, const bool* dmask, const bool* nmask,
                                           int64_t cell_count, int nvar, int stencil_count, int boundary_count, int operator_count, double* coefficients) {
    const int64_t count = cell_count*nvar;
    if (count == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int blocks = int((count+threads-1)/threads);
    quadraticWLS_kernel<<<blocks, threads, 0, stream>>>(values, q_ids, q_ai, q_bf, q_h, q_inverse, q_lifting, bc, nbc, dmask, nmask, cell_count, 
                                                        nvar, stencil_count, boundary_count, operator_count, coefficients);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_gradientHessian(cudaStream_t stream, const double* coefficients, const double* q_h, int64_t cell_count, int nvar, double* G, double* H) {
    const int64_t count = cell_count*nvar;
    if (count == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int blocks = int((count+threads-1)/threads);
    gradientHessian_kernel<<<blocks, threads, 0, stream>>>(coefficients, q_h, cell_count, nvar, G, H);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_divergenceFlux(cudaStream_t stream, const double* flux, const int32_t* cell_faces, const double* cell_face_sign,
                                             const double* cell_volumes, int64_t cell_count, int nvar, int faces_per_cell, double* divergence){
    const int64_t count = cell_count*nvar;
    if (count == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int blocks = int((count+threads-1)/threads);
    divergenceFlux_kernel<<<blocks, threads, 0, stream>>>(flux, cell_faces, cell_face_sign, cell_volumes, cell_count, nvar, faces_per_cell, divergence);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_diffusionFlux(cudaStream_t stream, const double* values, const double* G, const double* H, const double* bulk_G, const double* bulk_H,
                                            const double* bc, const double* nbc, const int32_t* owners, const int32_t* neighbours, const bool* connected, const bool* dmask,
                                            const bool* nmask, const double* rO, const double* rN, const double* covariance, const double* k, const double* alpha, 
                                            const double* interp_weight, const double* face_areas, const double* normals, const bool* symmetry, const bool* impermeable,
                                            bool coupled_velocity, int64_t face_count, int nvar, double* output){
    if (face_count == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int blocks = int((face_count+threads-1)/threads);
    diffusionFlux_kernel<<<blocks, threads, 0, stream>>>(values, G, H, bulk_G, bulk_H, bc, nbc, owners, neighbours, connected, dmask, nmask, rO, rN, covariance, k, alpha, interp_weight,
                                                         face_areas, normals, symmetry, impermeable, coupled_velocity, face_count, nvar, output);
    return cudaGetLastError();
}

extern "C" cudaError_t launch_gaussFaceFlux(cudaStream_t stream, const double* Uf, const double* Sf, const double* face_flux, 
                                            int64_t face_count, bool pseudo_2D, double* output) {
    if (face_count == 0) return cudaSuccess;
    constexpr int threads = 128;
    const int blocks = int((face_count+threads-1)/threads);
    gaussFaceFlux_kernel<<<blocks, threads, 0, stream>>>(Uf, Sf, face_flux, face_count, pseudo_2D, output);
    return cudaGetLastError();
}
// ============================================================================
// CSR matrix products
// ============================================================================
// One thread per output row/component: suitable for short rows.
__global__ void csr_thread(const double* a,const int* col,const int* ptr,const double* x,double* y,int64_t rows,int vars){
  int64_t t=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
  if(t>=rows*vars)return;
  int64_t row=t/vars;int v=t%vars;double sum=0.;
  for(int k=ptr[row];k<ptr[row+1];++k)sum+=a[k]*x[int64_t(col[k])*vars+v];
  y[t]=sum;
}
// One warp per output row/component: lanes cooperate on the row reduction.
__global__ void csr_warp(const double* a,const int* col,const int* ptr,const double* x,double* y,int64_t rows,int vars){
  int lane=threadIdx.x&31;
  int64_t t=(int64_t(blockIdx.x)*blockDim.x+threadIdx.x)/32;
  if(t>=rows*vars)return;
  int64_t row=t/vars;int v=t%vars;double sum=0.;
  for(int k=ptr[row]+lane;k<ptr[row+1];k+=32)sum+=a[k]*x[int64_t(col[k])*vars+v];
  for(int offset=16;offset;offset/=2)sum+=__shfl_down_sync(0xffffffff,sum,offset);
  if(lane==0)y[t]=sum;
}
extern "C" cudaError_t launch_csr(cudaStream_t s,const double* a,const int* col,const int* ptr,const double* x,double* y,int64_t rows,int vars,bool warp){
  if(!rows)return cudaSuccess;
  int64_t threads=rows*vars*(warp?32:1);int blocks=int((threads+255)/256);
  if(warp)csr_warp<<<blocks,256,0,s>>>(a,col,ptr,x,y,rows,vars);
  else csr_thread<<<blocks,256,0,s>>>(a,col,ptr,x,y,rows,vars);
  return cudaGetLastError();
}

// ============================================================================
// Analytical polymer reaction Jacobian
// Six components: (11, 22, 33, 12, 13, 23).
// Reuse one eigensystem and its coefficients for all six Jacobian columns.
// ============================================================================

__device__ __forceinline__ double exp_divided(double a, double b) {
    const double distance = fabs(a - b);

    if (distance == 0.0) {
        return exp(fmax(a, b));
    }

    return exp(fmax(a, b)) * (-expm1(-distance) / distance);
}

__device__ __forceinline__ double exp_second(double a, double b, double c) {
    const double low = fmin(a, fmin(b, c));
    const double high = fmax(a, fmax(b, c));
    const double middle = fmax(fmin(a, b), fmin(fmax(a, b), c));
    const double span = high - low;

    if (span > 0.5) {
        return (exp_divided(middle, high) - exp_divided(low, middle)) / span;
    }

    // Same close-eigenvalue series as the existing analytical derivative.
    const double x = low - high;
    const double y = middle - high;
    double previous = 1.0;
    double current = x + y;
    double series = 0.5 + current / 6.0;
    double factorial = 6.0;

    for (int order = 2; order < 18; ++order) {
        const double following = (x + y) * current - x * y * previous;
        previous = current;
        current = following;
        factorial *= order + 2;
        series += current / factorial;
    }

    return exp(high) * series;
}

// B = R^T * A * R.
__device__ __forceinline__ void to_basis(const double* R, const double* A, double* B) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double value = 0.0;

            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    value += R[3*a+i] * A[3*a+b] * R[3*b+j];
                }
            }

            B[3*i+j] = value;
        }
    }
}

// A = R * B * R^T.
__device__ __forceinline__ void from_basis(const double* R, const double* B, double* A) {
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            double value = 0.0;

            for (int a = 0; a < 3; ++a) {
                for (int b = 0; b < 3; ++b) {
                    value += R[3*i+a] * B[3*a+b] * R[3*j+b];
                }
            }

            A[3*i+j] = value;
        }
    }
}

__device__ __forceinline__ double stretch_pair(double a, double b, double mij, double mji) {
    const double difference = b - a;
    const double distance = fabs(difference);

    if (distance == 0.0) {
        return mij + mji;
    }

    const double q = exp(-distance);
    const double factor = distance / (-expm1(-distance));

    if (difference >= 0.0) {
        return factor * (mij + q * mji);
    }

    return factor * (q * mij + mji);
}

__device__ __forceinline__ void reaction_jacobian(
    const double* P, const double* G, double Wi, double L, double* J) {

    double Psi[9] = {P[0], P[3], P[4],
                     P[3], P[1], P[5],
                     P[4], P[5], P[2]};

    double mu[3], R[9], lam[3];
    double M[9], W[9], divided[9], second[27];

    symmetric_eigh3(Psi, mu, R);

    for (int i = 0; i < 3; ++i) {
        lam[i] = exp(mu[i]);
    }

    to_basis(R, G, M);

    // Stretching and exponential derivative coefficients in the eigenbasis.
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            divided[3*i+j] = exp_divided(mu[i], mu[j]);

            if (i == j) {
                W[3*i+j] = 2.0 * M[3*i+i];
            } else {
                W[3*i+j] = stretch_pair(mu[i], mu[j], M[3*i+j], M[3*j+i]);
            }

            for (int k = 0; k < 3; ++k) {
                second[(i*3+k)*3+j] = exp_second(mu[i], mu[k], mu[j]);
            }
        }
    }

    const double traceA = lam[0] + lam[1] + lam[2];
    const double gap = L * L - traceA;
    const double fene_derivative = (L * L - 3.0) / (gap * gap);

    const int row[6] = {0, 1, 2, 0, 0, 1};
    const int col[6] = {0, 1, 2, 1, 2, 2};

    // Each symmetric coordinate perturbation supplies one Jacobian column.
    for (int direction = 0; direction < 6; ++direction) {
        double dPsi[9], dA[9], dW[9], physical[9];
        const int a = row[direction];
        const int b = col[direction];

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double value = R[3*a+i] * R[3*b+j];

                if (a != b) {
                    value += R[3*b+i] * R[3*a+j];
                }

                dPsi[3*i+j] = value;
                dA[3*i+j] = divided[3*i+j] * value;
            }
        }

        const double df = fene_derivative * (dA[0] + dA[4] + dA[8]);

        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                double change_stretch = 0.0;
                double change_exp = 0.0;

                for (int k = 0; k < 3; ++k) {
                    change_stretch += M[3*i+k] * dA[3*k+j] + dA[3*i+k] * M[3*j+k];
                    change_exp += second[(i*3+k)*3+j]
                        * (dPsi[3*i+k] * W[3*k+j] + W[3*i+k] * dPsi[3*k+j]);
                }

                const double stretch = (change_stretch - change_exp) / divided[3*i+j];
                const double relaxation = (-dA[3*i+j] / (lam[i] * lam[j])
                                           - (i == j ? df : 0.0)) / Wi;

                dW[3*i+j] = stretch + relaxation;
            }
        }

        from_basis(R, dW, physical);

        for (int component = 0; component < 6; ++component) {
            J[component*6+direction] = physical[row[component]*3+col[component]];
        }
    }
}

__global__ void jacobian_kernel(const double* P, const double* G,
                                const double* parameters, double* J, int64_t cell_count) {
    const int64_t cell = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (cell >= cell_count) return;

    reaction_jacobian(P + 6*cell, G + 9*cell, parameters[0], parameters[1], J + 36*cell);
}

extern "C" cudaError_t launch_jacobian(cudaStream_t stream, const double* P,
                                      const double* G, const double* parameters,
                                      double* J, int64_t cell_count) {
    if (cell_count == 0) return cudaSuccess;

    constexpr int threads_per_block = 128;
    const int blocks = int((cell_count + threads_per_block - 1) / threads_per_block);

    jacobian_kernel<<<blocks, threads_per_block, 0, stream>>>(P, G, parameters, J, cell_count);
    return cudaGetLastError();
}
