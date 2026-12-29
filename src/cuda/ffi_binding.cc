#include <cuda_runtime.h>
#include <cstdint>
#include <string>
#include "xla/ffi/api/ffi.h"
#include <initializer_list>
#include <limits>
namespace ffi = xla::ffi;

extern "C" cudaError_t launch_eigh3(cudaStream_t, const double*, double*, double*, int64_t);

ffi::Error Eigh3Impl(cudaStream_t stream, ffi::Buffer<ffi::F64> matrices,
                     ffi::Result<ffi::Buffer<ffi::F64>> eigenvalues,
                     ffi::Result<ffi::Buffer<ffi::F64>> eigenvectors) {
    const auto shape=matrices.dimensions();
    if (shape.size()!=3 || shape[1]!=3 || shape[2]!=3)
        return ffi::Error::InvalidArgument("Expected float64 matrices with shape (batch,3,3).");
    const auto status=launch_eigh3(stream, matrices.typed_data(),
        eigenvalues->typed_data(), eigenvectors->typed_data(), shape[0]);
    if (status != cudaSuccess)
        return ffi::Error::Internal(std::string("CUDA launch failed: ")+cudaGetErrorString(status));
    return ffi::Error::Success();
}

// XLA supplies its current stream and device buffers. This registers no Python callback.
XLA_FFI_DEFINE_HANDLER_SYMBOL(Eigh3, Eigh3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>()
        .Ret<ffi::Buffer<ffi::F64>>());

extern "C" cudaError_t launch_exp3(cudaStream_t,const double*,double*,int64_t);
ffi::Error Exp3Impl(cudaStream_t stream,ffi::Buffer<ffi::F64> matrices,
                    ffi::Result<ffi::Buffer<ffi::F64>> exponentials) {
    const auto shape=matrices.dimensions();
    if(shape.size()!=3 || shape[1]!=3 || shape[2]!=3)
        return ffi::Error::InvalidArgument("Expected float64 matrices with shape (batch,3,3).");
    const auto status=launch_exp3(stream,matrices.typed_data(),exponentials->typed_data(),shape[0]);
    if(status!=cudaSuccess)
        return ffi::Error::Internal(std::string("CUDA launch failed: ")+cudaGetErrorString(status));
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Exp3,Exp3Impl,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>().Ret<ffi::Buffer<ffi::F64>>());

extern "C" cudaError_t launch_polymerSource(cudaStream_t, const double*, const double*, double*, const double*, const double*, bool, int64_t);
ffi::Error PolymerSourceImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> P, ffi::Buffer<ffi::F64> GradU, 
                             ffi::Buffer<ffi::F64> Wi, ffi::Buffer<ffi::F64> L, bool includeRelaxation, ffi::Result<ffi::Buffer<ffi::F64>> S) {
    const auto shape = P.dimensions();
    const auto grad_shape = GradU.dimensions();

    if (shape.size() != 2 || shape[1] != 6)
        return ffi::Error::InvalidArgument("Expected P with shape (Ncells, 6).");

    if (grad_shape.size() != 3 ||
        grad_shape[0] != shape[0] ||
        grad_shape[1] != 3 ||
        grad_shape[2] != 3)
        return ffi::Error::InvalidArgument("Expected GradU with shape (Ncells, 3, 3).");

    if (Wi.dimensions().size()!=0 || L.dimensions().size()!=0)
        return ffi::Error::InvalidArgument("Wi and L must be scalar device buffers.");
    const auto status = launch_polymerSource(stream, P.typed_data(), GradU.typed_data(), S->typed_data(), Wi.typed_data(), L.typed_data(), includeRelaxation, shape[0]);

    if (status != cudaSuccess)
        return ffi::Error::Internal(std::string("CUDA launch failed: ") + cudaGetErrorString(status));
    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(PolymerSource,PolymerSourceImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Arg<ffi::Buffer<ffi::F64>>()
        .Attr<bool>("includeRelaxation")
        .Ret<ffi::Buffer<ffi::F64>>()
);

extern "C" cudaError_t launch_faceTraction(cudaStream_t stream, const double* B, const double* G, const double* H, const double* B_boundary, const int32_t* owners,
                                           const int32_t* neighbours, const double* cell_centroids, const double* xN, const bool* connected, const bool* dirichlet,
                                           const double* interp_weight, const double* points, const double* weights, const double* Sf, const bool* symmetry,
                                           const double* normals, const bool* symmetry_odd, const double* L, bool coupled_boundary, bool pseudo_2D,
                                           int64_t face_count, int quadrature_count, double* output);

ffi::Error FaceTractionImpl(cudaStream_t stream, ffi::Buffer<ffi::F64> B, ffi::Buffer<ffi::F64> G, ffi::Buffer<ffi::F64> H, ffi::Buffer<ffi::F64> B_boundary,
                            ffi::Buffer<ffi::S32> owners, ffi::Buffer<ffi::S32> neighbours, ffi::Buffer<ffi::F64> cell_centroids, ffi::Buffer<ffi::F64> xN,
                            ffi::Buffer<ffi::PRED> connected, ffi::Buffer<ffi::PRED> dirichlet, ffi::Buffer<ffi::F64> interp_weight, ffi::Buffer<ffi::F64> points, 
                            ffi::Buffer<ffi::F64> weights, ffi::Buffer<ffi::F64> Sf, ffi::Buffer<ffi::PRED> symmetry, ffi::Buffer<ffi::F64> normals,
                            ffi::Buffer<ffi::PRED> symmetry_odd, ffi::Buffer<ffi::F64> L, bool coupled_boundary, bool pseudo_2D, ffi::Result<ffi::Buffer<ffi::F64>> output){
    const auto shape = points.dimensions();
    const auto cell_shape = B.dimensions();

    if (shape.size() != 3 || shape[2] != 3 ||
        shape[1] <= 0 ||
        shape[1] > std::numeric_limits<int>::max())
        return ffi::Error::InvalidArgument(
            "Expected points with shape (Nfaces, Nquadrature, 3).");

    if (cell_shape.size() != 2 || cell_shape[1] != 9)
        return ffi::Error::InvalidArgument(
            "Expected B with shape (Ncells, 9).");

    const int64_t face_count = shape[0];
    const int64_t cell_count = cell_shape[0];
    const int quadrature_count = int(shape[1]);

    // Compare actual and expected dimensions
    auto validShape = [](const auto& buffer,
                        std::initializer_list<int64_t> expected) {
        const auto dimensions = buffer.dimensions();

        if (dimensions.size() != expected.size())
            return false;

        int i = 0;

        for (const auto dimension : expected) {
            if (dimensions[i++] != dimension)
                return false;
        }

        return true;
    };

    // Cell fields
    if (!validShape(G, {cell_count, 9, 3}))
        return ffi::Error::InvalidArgument("Invalid G shape.");

    if (!validShape(H, {cell_count, 9, 3, 3}))
        return ffi::Error::InvalidArgument("Invalid H shape.");

    if (!validShape(cell_centroids, {cell_count, 3}))
        return ffi::Error::InvalidArgument("Invalid cell_centroids shape.");

    // Face fields
    if (!validShape(B_boundary, {face_count, 9}))
        return ffi::Error::InvalidArgument("Invalid B_boundary shape.");

    if (!validShape(owners, {face_count}))
        return ffi::Error::InvalidArgument("Invalid owners shape.");

    if (!validShape(neighbours, {face_count}))
        return ffi::Error::InvalidArgument("Invalid neighbours shape.");

    if (!validShape(xN, {face_count, 3}))
        return ffi::Error::InvalidArgument("Invalid xN shape.");

    if (!validShape(interp_weight, {face_count}))
        return ffi::Error::InvalidArgument("Invalid interp_weight shape.");

    if (!validShape(Sf, {face_count, 3}))
        return ffi::Error::InvalidArgument("Invalid Sf shape.");

    // Boundary conditions
    if (!validShape(connected, {face_count}))
        return ffi::Error::InvalidArgument("Invalid connected shape.");

    if (!validShape(dirichlet, {face_count}))
        return ffi::Error::InvalidArgument("Invalid dirichlet shape.");

    if (!validShape(symmetry, {face_count}))
        return ffi::Error::InvalidArgument("Invalid symmetry shape.");

    if (!validShape(normals, {face_count, 3}))
        return ffi::Error::InvalidArgument("Invalid normals shape.");

    if (!validShape(symmetry_odd, {face_count, 9}))
        return ffi::Error::InvalidArgument("Invalid symmetry_odd shape.");

    // Quadrature weights
    if (!validShape(weights, {face_count, quadrature_count}))
        return ffi::Error::InvalidArgument("Invalid weights shape.");

    // Physical parameter
    if (!validShape(L, {}))
        return ffi::Error::InvalidArgument("Expected L to be a scalar.");

    // Output
    if (!validShape(*output, {face_count, 3}))
        return ffi::Error::InvalidArgument("Invalid output shape.");

    const auto status = launch_faceTraction(stream,B.typed_data(), G.typed_data(), H.typed_data(), B_boundary.typed_data(), owners.typed_data(), neighbours.typed_data(),
                                            cell_centroids.typed_data(), xN.typed_data(), connected.typed_data(), dirichlet.typed_data(), interp_weight.typed_data(), 
                                            points.typed_data(), weights.typed_data(), Sf.typed_data(), symmetry.typed_data(), normals.typed_data(),
                                            symmetry_odd.typed_data(), L.typed_data(), coupled_boundary, pseudo_2D, face_count, quadrature_count, output->typed_data());

    if (status != cudaSuccess)
        return ffi::Error::Internal(std::string("CUDA launch failed: ") + cudaGetErrorString(status));

    return ffi::Error::Success();
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    FaceTraction, FaceTractionImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // B
        .Arg<ffi::Buffer<ffi::F64>>()   // G
        .Arg<ffi::Buffer<ffi::F64>>()   // H
        .Arg<ffi::Buffer<ffi::F64>>()   // B_boundary
        .Arg<ffi::Buffer<ffi::S32>>()   // owners
        .Arg<ffi::Buffer<ffi::S32>>()   // neighbours
        .Arg<ffi::Buffer<ffi::F64>>()   // cell_centroids
        .Arg<ffi::Buffer<ffi::F64>>()   // xN
        .Arg<ffi::Buffer<ffi::PRED>>()  // connected
        .Arg<ffi::Buffer<ffi::PRED>>()  // dirichlet
        .Arg<ffi::Buffer<ffi::F64>>()   // interp_weight
        .Arg<ffi::Buffer<ffi::F64>>()   // points
        .Arg<ffi::Buffer<ffi::F64>>()   // weights
        .Arg<ffi::Buffer<ffi::F64>>()   // Sf
        .Arg<ffi::Buffer<ffi::PRED>>()  // symmetry
        .Arg<ffi::Buffer<ffi::F64>>()   // normals
        .Arg<ffi::Buffer<ffi::PRED>>()  // symmetry_odd
        .Arg<ffi::Buffer<ffi::F64>>()   // L
        .Attr<bool>("coupled_boundary")
        .Attr<bool>("pseudo_2D")
        .Ret<ffi::Buffer<ffi::F64>>()
);

template <typename Buffer>
bool validShape(const Buffer& buffer, std::initializer_list<int64_t> expected){
    const auto dimensions = buffer.dimensions();

    if (dimensions.size() != expected.size())
        return false;

    int i = 0;

    for (const auto dimension : expected)
        if (dimensions[i++] != dimension)
            return false;

    return true;
}

ffi::Error launchStatus(cudaError_t status)
{
    if (status != cudaSuccess)
        return ffi::Error::Internal(std::string("CUDA launch failed: ") + cudaGetErrorString(status));

    return ffi::Error::Success();
}

extern "C" cudaError_t launch_quadraticWLS(cudaStream_t, const double*, const int32_t*, const double*, const int32_t*, const double*, const double*, 
                                           const double*, const double*, const double*, const bool*, const bool*, int64_t, int, int, int, int, double*);


ffi::Error QuadraticWLSImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> values,
    ffi::Buffer<ffi::S32> q_ids,
    ffi::Buffer<ffi::F64> q_ai,
    ffi::Buffer<ffi::S32> q_bf,
    ffi::Buffer<ffi::F64> q_h,
    ffi::Buffer<ffi::F64> q_inverse,
    ffi::Buffer<ffi::F64> q_lifting,
    ffi::Buffer<ffi::F64> bc,
    ffi::Buffer<ffi::F64> nbc,
    ffi::Buffer<ffi::PRED> dmask,
    ffi::Buffer<ffi::PRED> nmask,
    ffi::Result<ffi::Buffer<ffi::F64>> coefficients)
{
    const auto shape = values.dimensions();
    const auto stencil_shape = q_ids.dimensions();
    const auto boundary_shape = q_bf.dimensions();
    const auto operator_shape = q_inverse.dimensions();
    const auto bc_shape = bc.dimensions();

    if (shape.size() != 2 ||
        stencil_shape.size() != 2 ||
        boundary_shape.size() != 2 ||
        operator_shape.size() != 4 ||
        bc_shape.size() != 2)
        return ffi::Error::InvalidArgument(
            "Invalid WLS input ranks.");

    const int64_t C = shape[0];
    const int64_t V = shape[1];
    const int64_t S = stencil_shape[1];
    const int64_t B = boundary_shape[1];
    const int64_t O = operator_shape[1];
    const int64_t F = bc_shape[0];

    if (V <= 0 || (O != 1 && O != V) ||
        !validShape(q_ids, {C, S}) ||
        !validShape(q_ai, {C, S, 9}) ||
        !validShape(q_bf, {C, B}) ||
        !validShape(q_h, {C}) ||
        !validShape(q_inverse, {C, O, 9, 9}) ||
        !validShape(q_lifting, {C, O, 9, B}) ||
        !validShape(bc, {F, V}) ||
        !validShape(nbc, {F, V}) ||
        !validShape(dmask, {F, V}) ||
        !validShape(nmask, {F, V}) ||
        !validShape(*coefficients, {C, V, 9}))
        return ffi::Error::InvalidArgument(
            "Invalid WLS buffer shapes.");

    return launchStatus(launch_quadraticWLS(stream, values.typed_data(), q_ids.typed_data(), q_ai.typed_data(), q_bf.typed_data(), q_h.typed_data(), q_inverse.typed_data(),
                                            q_lifting.typed_data(), bc.typed_data(), nbc.typed_data(), dmask.typed_data(), nmask.typed_data(), 
                                            C, int(V), int(S), int(B), int(O), coefficients->typed_data()));
}


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    QuadraticWLS, QuadraticWLSImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // values
        .Arg<ffi::Buffer<ffi::S32>>()   // q_ids
        .Arg<ffi::Buffer<ffi::F64>>()   // q_ai
        .Arg<ffi::Buffer<ffi::S32>>()   // q_bf
        .Arg<ffi::Buffer<ffi::F64>>()   // q_h
        .Arg<ffi::Buffer<ffi::F64>>()   // q_inverse
        .Arg<ffi::Buffer<ffi::F64>>()   // q_lifting
        .Arg<ffi::Buffer<ffi::F64>>()   // bc
        .Arg<ffi::Buffer<ffi::F64>>()   // nbc
        .Arg<ffi::Buffer<ffi::PRED>>()  // dmask
        .Arg<ffi::Buffer<ffi::PRED>>()  // nmask
        .Ret<ffi::Buffer<ffi::F64>>()
);

extern "C" cudaError_t launch_gradientHessian(cudaStream_t, const double*, const double*, int64_t, int, double*, double*);

ffi::Error GradientHessianImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> coefficients,
    ffi::Buffer<ffi::F64> q_h,
    ffi::Result<ffi::Buffer<ffi::F64>> G,
    ffi::Result<ffi::Buffer<ffi::F64>> H)
{
    const auto shape = coefficients.dimensions();

    if (shape.size() != 3 || shape[2] != 9)
        return ffi::Error::InvalidArgument(
            "Expected coefficients with shape (C,V,9).");

    const int64_t C = shape[0];
    const int64_t V = shape[1];

    if (V <= 0 ||
        !validShape(q_h, {C}) ||
        !validShape(*G, {C, V, 3}) ||
        !validShape(*H, {C, V, 3, 3}))
        return ffi::Error::InvalidArgument(
            "Invalid gradient/Hessian shapes.");

    return launchStatus(launch_gradientHessian(stream, coefficients.typed_data(), q_h.typed_data(), C, int(V), G->typed_data(), H->typed_data()));
}


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GradientHessian, GradientHessianImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()  // coefficients
        .Arg<ffi::Buffer<ffi::F64>>()  // q_h
        .Ret<ffi::Buffer<ffi::F64>>()  // G
        .Ret<ffi::Buffer<ffi::F64>>()  // H
);

extern "C" cudaError_t launch_divergenceFlux(cudaStream_t, const double*, const int32_t*, const double*, const double*, int64_t, int, int, double*);

ffi::Error DivergenceFluxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> flux,
    ffi::Buffer<ffi::S32> cell_faces,
    ffi::Buffer<ffi::F64> cell_face_sign,
    ffi::Buffer<ffi::F64> cell_volumes,
    ffi::Result<ffi::Buffer<ffi::F64>> divergence)
{
    const auto flux_shape = flux.dimensions();
    const auto cell_shape = cell_faces.dimensions();

    if (flux_shape.size() != 2 || cell_shape.size() != 2)
        return ffi::Error::InvalidArgument(
            "Invalid divergence input ranks.");

    const int64_t C = cell_shape[0];
    const int64_t K = cell_shape[1];
    const int64_t V = flux_shape[1];

    if (V <= 0 ||
        !validShape(cell_face_sign, {C, K}) ||
        !validShape(cell_volumes, {C}) ||
        !validShape(*divergence, {C, V}))
        return ffi::Error::InvalidArgument(
            "Invalid divergence buffer shapes.");

    return launchStatus(launch_divergenceFlux(stream, flux.typed_data(), cell_faces.typed_data(), cell_face_sign.typed_data(), cell_volumes.typed_data(),
                                              C, int(V), int(K), divergence->typed_data()));
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    DivergenceFlux, DivergenceFluxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()  // flux
        .Arg<ffi::Buffer<ffi::S32>>()  // cell_faces
        .Arg<ffi::Buffer<ffi::F64>>()  // cell_face_sign
        .Arg<ffi::Buffer<ffi::F64>>()  // cell_volumes
        .Ret<ffi::Buffer<ffi::F64>>()
);

extern "C" cudaError_t launch_diffusionFlux(cudaStream_t stream, const double* values, const double* G, const double* H, const double* bulk_G, const double* bulk_H,
                                            const double* bc, const double* nbc, const int32_t* owners, const int32_t* neighbours, const bool* connected, 
                                            const bool* dmask, const bool* nmask, const double* rO, const double* rN, const double* covariance, const double* k,
                                            const double* alpha, const double* interp_weight, const double* face_areas, const double* normals, const bool* symmetry, 
                                            const bool* impermeable, bool coupled_velocity, int64_t face_count, int nvar, double* output);

ffi::Error DiffusionFluxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> values,
    ffi::Buffer<ffi::F64> G,
    ffi::Buffer<ffi::F64> H,
    ffi::Buffer<ffi::F64> bulk_G,
    ffi::Buffer<ffi::F64> bulk_H,
    ffi::Buffer<ffi::F64> bc,
    ffi::Buffer<ffi::F64> nbc,
    ffi::Buffer<ffi::S32> owners,
    ffi::Buffer<ffi::S32> neighbours,
    ffi::Buffer<ffi::PRED> connected,
    ffi::Buffer<ffi::PRED> dmask,
    ffi::Buffer<ffi::PRED> nmask,
    ffi::Buffer<ffi::F64> rO,
    ffi::Buffer<ffi::F64> rN,
    ffi::Buffer<ffi::F64> covariance,
    ffi::Buffer<ffi::F64> k,
    ffi::Buffer<ffi::F64> alpha,
    ffi::Buffer<ffi::F64> interp_weight,
    ffi::Buffer<ffi::F64> face_areas,
    ffi::Buffer<ffi::F64> normals,
    ffi::Buffer<ffi::PRED> symmetry,
    ffi::Buffer<ffi::PRED> impermeable,
    bool coupled_velocity,
    ffi::Result<ffi::Buffer<ffi::F64>> output)
{
    const auto shape = values.dimensions();
    const auto face_shape = owners.dimensions();

    if (shape.size() != 2 || face_shape.size() != 1)
        return ffi::Error::InvalidArgument(
            "Invalid diffusion input ranks.");

    const int64_t C = shape[0];
    const int64_t V = shape[1];
    const int64_t F = face_shape[0];

    // The kernel uses a local flux[9] array.
    if (V <= 0 || V > 9)
        return ffi::Error::InvalidArgument(
            "Diffusion supports 1 to 9 components.");

    // Cell fields
    if (!validShape(G, {C, V, 3}) ||
        !validShape(H, {C, V, 3, 3}) ||
        !validShape(bulk_G, {C, V, 3}) ||
        !validShape(bulk_H, {C, V, 3, 3}))
        return ffi::Error::InvalidArgument(
            "Invalid diffusion cell field shapes.");

    // Boundary fields
    if (!validShape(bc, {F, V}) ||
        !validShape(nbc, {F, V}) ||
        !validShape(dmask, {F, V}) ||
        !validShape(nmask, {F, V}) ||
        !validShape(symmetry, {F}) ||
        !validShape(impermeable, {F}))
        return ffi::Error::InvalidArgument(
            "Invalid diffusion boundary shapes.");

    // Connectivity and geometry
    if (!validShape(neighbours, {F}) ||
        !validShape(connected, {F}) ||
        !validShape(rO, {F, 3}) ||
        !validShape(rN, {F, 3}) ||
        !validShape(covariance, {F, 3, 3}) ||
        !validShape(k, {F, 3}) ||
        !validShape(alpha, {F}) ||
        !validShape(interp_weight, {F}) ||
        !validShape(face_areas, {F}) ||
        !validShape(normals, {F, 3}) ||
        !validShape(*output, {F, V}))
        return ffi::Error::InvalidArgument(
            "Invalid diffusion geometry/output shapes.");

    return launchStatus(launch_diffusionFlux(stream, values.typed_data(), G.typed_data(), H.typed_data(), bulk_G.typed_data(), bulk_H.typed_data(), bc.typed_data(),
                                             nbc.typed_data(), owners.typed_data(), neighbours.typed_data(), connected.typed_data(), dmask.typed_data(),
                                             nmask.typed_data(), rO.typed_data(), rN.typed_data(), covariance.typed_data(), k.typed_data(), alpha.typed_data(),
                                             interp_weight.typed_data(), face_areas.typed_data(), normals.typed_data(), symmetry.typed_data(), impermeable.typed_data(),
                                             coupled_velocity, F, int(V), output->typed_data()));
}


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    DiffusionFlux, DiffusionFluxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()   // values
        .Arg<ffi::Buffer<ffi::F64>>()   // G
        .Arg<ffi::Buffer<ffi::F64>>()   // H
        .Arg<ffi::Buffer<ffi::F64>>()   // bulk_G
        .Arg<ffi::Buffer<ffi::F64>>()   // bulk_H
        .Arg<ffi::Buffer<ffi::F64>>()   // bc
        .Arg<ffi::Buffer<ffi::F64>>()   // nbc
        .Arg<ffi::Buffer<ffi::S32>>()   // owners
        .Arg<ffi::Buffer<ffi::S32>>()   // neighbours
        .Arg<ffi::Buffer<ffi::PRED>>()  // connected
        .Arg<ffi::Buffer<ffi::PRED>>()  // dmask
        .Arg<ffi::Buffer<ffi::PRED>>()  // nmask
        .Arg<ffi::Buffer<ffi::F64>>()   // rO
        .Arg<ffi::Buffer<ffi::F64>>()   // rN
        .Arg<ffi::Buffer<ffi::F64>>()   // covariance
        .Arg<ffi::Buffer<ffi::F64>>()   // k
        .Arg<ffi::Buffer<ffi::F64>>()   // alpha
        .Arg<ffi::Buffer<ffi::F64>>()   // interp_weight
        .Arg<ffi::Buffer<ffi::F64>>()   // face_areas
        .Arg<ffi::Buffer<ffi::F64>>()   // normals
        .Arg<ffi::Buffer<ffi::PRED>>()  // symmetry
        .Arg<ffi::Buffer<ffi::PRED>>()  // impermeable
        .Attr<bool>("coupled_velocity")
        .Ret<ffi::Buffer<ffi::F64>>()
);

extern "C" cudaError_t launch_gaussFaceFlux(cudaStream_t, const double*, const double*, const double*, int64_t, bool, double*);


ffi::Error GaussFaceFluxImpl(
    cudaStream_t stream,
    ffi::Buffer<ffi::F64> Uf,
    ffi::Buffer<ffi::F64> Sf,
    ffi::Buffer<ffi::F64> face_flux,
    bool pseudo_2D,
    ffi::Result<ffi::Buffer<ffi::F64>> output)
{
    const auto shape = Uf.dimensions();

    if (shape.size() != 2 || shape[1] != 3)
        return ffi::Error::InvalidArgument(
            "Expected Uf with shape (F,3).");

    const int64_t F = shape[0];

    if (!validShape(Sf, {F, 3}) ||
        !validShape(face_flux, {F}) ||
        !validShape(*output, {F, 9}))
        return ffi::Error::InvalidArgument(
            "Invalid Gauss gradient shapes.");

    return launchStatus(launch_gaussFaceFlux(stream, Uf.typed_data(), Sf.typed_data(), face_flux.typed_data(), F, pseudo_2D, output->typed_data()));
}


XLA_FFI_DEFINE_HANDLER_SYMBOL(
    GaussFaceFlux, GaussFaceFluxImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()  // Uf
        .Arg<ffi::Buffer<ffi::F64>>()  // Sf
        .Arg<ffi::Buffer<ffi::F64>>()  // face_flux
        .Attr<bool>("pseudo_2D")
        .Ret<ffi::Buffer<ffi::F64>>()
);

// CSR products
extern "C" cudaError_t launch_csr(cudaStream_t,const double*,const int*,const int*,const double*,double*,int64_t,int,bool);
ffi::Error CsrImpl(cudaStream_t s,ffi::Buffer<ffi::F64> a,ffi::Buffer<ffi::S32> col,ffi::Buffer<ffi::S32> ptr,ffi::Buffer<ffi::F64> x,bool warp,ffi::Result<ffi::Buffer<ffi::F64>> y){
 auto p=ptr.dimensions();auto v=x.dimensions();auto out=y->dimensions();
 if(p.size()!=1||p[0]<1||v.size()!=2||out.size()!=2||out[0]!=p[0]-1||out[1]!=v[1]||a.element_count()!=col.element_count())return ffi::Error::InvalidArgument("Invalid CSR shapes");
 auto status=launch_csr(s,a.typed_data(),col.typed_data(),ptr.typed_data(),x.typed_data(),y->typed_data(),out[0],int(v[1]),warp);
 if(status!=cudaSuccess)return ffi::Error::Internal(cudaGetErrorString(status));
 return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(Csr,CsrImpl,ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::Buffer<ffi::F64>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::S32>>().Arg<ffi::Buffer<ffi::F64>>().Attr<bool>("warp").Ret<ffi::Buffer<ffi::F64>>());

// ============================================================================
// Direct reaction Jacobian
// ============================================================================
extern "C" cudaError_t launch_jacobian(cudaStream_t, const double*, const double*,
                                        const double*, double*, int64_t);

ffi::Error ReactionJacobianImpl(cudaStream_t stream,
                               ffi::Buffer<ffi::F64> P,
                               ffi::Buffer<ffi::F64> G,
                               ffi::Buffer<ffi::F64> parameters,
                               ffi::Result<ffi::Buffer<ffi::F64>> J) {
    const auto shape = P.dimensions();
    const auto grad_shape = G.dimensions();
    const auto parameter_shape = parameters.dimensions();
    const auto output_shape = J->dimensions();

    if (shape.size() != 2 || shape[1] != 6) {
        return ffi::Error::InvalidArgument("Expected P with shape (cells, 6).");
    }

    if (grad_shape.size() != 3 || grad_shape[0] != shape[0] ||
        grad_shape[1] != 3 || grad_shape[2] != 3) {
        return ffi::Error::InvalidArgument("Expected G with shape (cells, 3, 3).");
    }

    if (parameter_shape.size() != 1 || parameter_shape[0] != 6) {
        return ffi::Error::InvalidArgument("Expected six solver parameters.");
    }

    if (output_shape.size() != 3 || output_shape[0] != shape[0] ||
        output_shape[1] != 6 || output_shape[2] != 6) {
        return ffi::Error::InvalidArgument("Expected Jacobian with shape (cells, 6, 6).");
    }

    const auto result = launch_jacobian(stream, P.typed_data(), G.typed_data(),
                                       parameters.typed_data(), J->typed_data(), shape[0]);
    return launchStatus(result);
}

XLA_FFI_DEFINE_HANDLER_SYMBOL(
    ReactionJacobian, ReactionJacobianImpl,
    ffi::Ffi::Bind()
        .Ctx<ffi::PlatformStream<cudaStream_t>>()
        .Arg<ffi::Buffer<ffi::F64>>()  // Six log-conformation components
        .Arg<ffi::Buffer<ffi::F64>>()  // Velocity gradient
        .Arg<ffi::Buffer<ffi::F64>>()  // Physical parameters
        .Ret<ffi::Buffer<ffi::F64>>()
);
