"""CUDA forward operations. Analytical differentiation stays in the solver."""
import ctypes
from pathlib import Path
import shutil
import subprocess
import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

folder = Path(__file__).resolve().parent
library_path = folder / 'libsolver_cuda.so'
sources = [folder / name for name in ('kernels.cu', 'ffi_binding.cc')]
# Build once, then rebuild only when a source or the JAX headers change.
header = Path(jax.ffi.include_dir()) / 'xla/ffi/api/ffi.h'
if not library_path.exists() or any(p.stat().st_mtime > library_path.stat().st_mtime for p in sources + [header]):
    nvcc = shutil.which('nvcc')
    if nvcc is None:
        raise RuntimeError('nvcc is missing from PATH. Activate your existing CUDA environment.')
    subprocess.run([nvcc, '-O3', '-std=c++17', '-shared', '-Xcompiler=-fPIC', '-arch=sm_120',
                    '-I' + jax.ffi.include_dir(), str(sources[0]), str(sources[1]),
                    '-o', str(library_path)], check=True)
library = ctypes.CDLL(str(library_path))
for symbol in ('Eigh3', 'Exp3', 'PolymerSource', 'FaceTraction', 'QuadraticWLS', 'GradientHessian', 'DivergenceFlux', 'DiffusionFlux', 'GaussFaceFlux', 'ReactionJacobian'):
    jax.ffi.register_ffi_target('solver_cuda_' + symbol, jax.ffi.pycapsule(getattr(library, symbol)), platform='CUDA', api_version=1)


jax.ffi.register_ffi_target(
    'bench_csr', jax.ffi.pycapsule(library.Csr), platform='CUDA', api_version=1)


@custom_vmap
def cuda_eigh(matrices):
    if matrices.dtype != jnp.float64:
        raise TypeError('CUDA tensor kernels require float64 inputs.')
    prefix = matrices.shape[:-2]
    flat = matrices.reshape(-1, 3, 3)
    count = flat.shape[0]
    outputs = (jax.ShapeDtypeStruct((count, 3), matrices.dtype), jax.ShapeDtypeStruct((count, 3, 3), matrices.dtype))
    values, vectors = jax.ffi.ffi_call('solver_cuda_Eigh3', outputs, input_layouts=[(0,1,2)],
        output_layouts=[(0,1),(0,1,2)], vmap_method='sequential')(flat)
    return values.reshape(prefix + (3,)), vectors.reshape(prefix + (3,3))


@cuda_eigh.def_vmap
def cuda_eigh_batch(axis_size, batched, matrices):
    # Flatten the entire batch into ONE FFI call, including jax.vmap use.
    return cuda_eigh(matrices), (batched[0], batched[0])


@custom_vmap
def cuda_exp(matrices):
    if matrices.dtype != jnp.float64:
        raise TypeError('CUDA tensor kernels require float64 inputs.')
    flat = matrices.reshape(-1, 3, 3)
    outputs = (jax.ShapeDtypeStruct(flat.shape, matrices.dtype),)
    result = jax.ffi.ffi_call('solver_cuda_Exp3', outputs, input_layouts=[(0,1,2)],
        output_layouts=[(0,1,2)], vmap_method='sequential')(flat)[0]
    return result.reshape(matrices.shape)


@cuda_exp.def_vmap
def cuda_exp_batch(axis_size, batched, matrices):
    return cuda_exp(matrices), batched[0]


def cuda_source(P, GradU, Wi, L, include_relaxation):
    outputs = jax.ShapeDtypeStruct(P.shape, P.dtype)
    return jax.ffi.ffi_call('solver_cuda_PolymerSource', outputs,
        input_layouts=[(0,1),(0,1,2),(),()], output_layouts=(0,1), vmap_method='sequential')(
        P, GradU, jnp.asarray(Wi, dtype=P.dtype), jnp.asarray(L, dtype=P.dtype),
        includeRelaxation=include_relaxation)


def cuda_face_traction(B, G, H, Bbc, L, mesh, coupled_boundary, pseudo_2D):
    arrays = (B, G, H, Bbc, mesh['owners'].astype(jnp.int32), mesh['N_safe'].astype(jnp.int32),
              mesh['cell_centroids'], mesh['xN'], mesh['is_connected'], mesh['psi_dirichlet_faces'],
              mesh['interp_weight'], mesh['stress_points'], mesh['stress_weights'], mesh['Sf'],
              mesh['symmetry_faces'], mesh['normals_oriented_unit'], mesh['tensor_symmetry_odd'],
              jnp.asarray(L, dtype=B.dtype))
    layouts = [tuple(range(array.ndim)) for array in arrays]
    output = jax.ShapeDtypeStruct((mesh['owners'].shape[0], 3), B.dtype)
    return jax.ffi.ffi_call('solver_cuda_FaceTraction', output, input_layouts=layouts,
        output_layouts=(0,1), vmap_method='sequential')(*arrays,
        coupled_boundary=coupled_boundary, pseudo_2D=pseudo_2D)


def operator_call(symbol, arrays, shapes, **attributes):
    """Pass device buffers to the operator on XLA's current CUDA stream."""
    outputs = tuple(jax.ShapeDtypeStruct(shape, jnp.float64) for shape in shapes)
    return jax.ffi.ffi_call('solver_cuda_' + symbol, outputs,
        input_layouts=[tuple(range(a.ndim)) for a in arrays],
        output_layouts=[tuple(range(len(shape))) for shape in shapes],
        vmap_method='sequential')(*arrays, **attributes)


def cuda_wls(values, operator, bc, nbc, dmask, nmask, mesh):
    arrays = (values, mesh['q_ids'].astype(jnp.int32), mesh['q_ai'],
              mesh['q_bf'].astype(jnp.int32), mesh['q_h'], *operator, bc, nbc, dmask, nmask)
    return operator_call('QuadraticWLS', arrays, (values.shape + (9,),))[0]


def cuda_gradient_hessian(coefficients, h):
    return operator_call('GradientHessian', (coefficients, h),
                         (coefficients.shape[:-1] + (3,), coefficients.shape[:-1] + (3,3)))


def cuda_face_sum(values, unsigned, mesh):
    flat = values.reshape(values.shape[0], -1)
    signs = mesh['cell_face_sign'].astype(values.dtype)
    signs = jnp.where(unsigned, jnp.abs(signs), signs)
    cells = mesh['cell_faces'].shape[0]
    result = operator_call('DivergenceFlux',
        (flat, mesh['cell_faces'].astype(jnp.int32), signs, jnp.ones(cells, values.dtype)),
        ((cells, flat.shape[1]),))[0]
    return result.reshape((cells,) + values.shape[1:])


def cuda_diffusion(values, G, H, bulk_G, bulk_H, bc, nbc, dm, nm, mesh, coupled):
    arrays = (values, G, H, bulk_G, bulk_H, bc, nbc,
        mesh['owners'].astype(jnp.int32), mesh['N_safe'].astype(jnp.int32), mesh['is_connected'], dm, nm,
        mesh['q_rO'], mesh['q_rN'], mesh['face_covariance'], mesh['k'], mesh['alpha'],
        mesh['interp_weight'], mesh['face_areas'], mesh['normals_oriented_unit'],
        mesh['symmetry_faces'], mesh['impermeable_bc'])
    return operator_call('DiffusionFlux', arrays, (bc.shape,), coupled_velocity=coupled)[0]


def cuda_gauss(Uf, Sf, flux, mesh, pseudo):
    face_values = operator_call('GaussFaceFlux', (Uf, Sf, flux),
                               ((Uf.shape[0],9),), pseudo_2D=pseudo)[0]
    result = cuda_face_sum(face_values, False, mesh) / mesh['cell_volumes'][:,None]
    return result.reshape(-1,3,3)


# ============================================================================
# CSR application and its existing derivative/transpose rules
# ============================================================================
from jax.experimental.sparse import BCSR

def apply(A,x,warp):
    if A.n_batch or A.n_dense or x.ndim not in (1,2):raise ValueError('Requires unbatched scalar CSR and dense vector/matrix')
    scalar=x.ndim==1;v=x[:,None] if scalar else x
    if A.dtype!=jnp.float64 or v.dtype!=jnp.float64:raise TypeError('Benchmark uses FP64')
    if A.shape[1]!=v.shape[0]:raise ValueError('Incompatible matrix shapes')
    # This standalone kernel assumes valid, unpadded CSR entries. SciPy setup below ensures this.
    output=jax.ShapeDtypeStruct((A.shape[0],v.shape[1]),v.dtype)
    result=jax.ffi.ffi_call('bench_csr',output,input_layouts=[(0,),(0,),(0,),(0,1)],output_layouts=(0,1),vmap_method='sequential')(
        A.data,A.indices.astype(jnp.int32),A.indptr.astype(jnp.int32),v,warp=warp)
    return result[:,0] if scalar else result



_library = library
_original_matmul = BCSR.__matmul__

# GMRES custom_linear_solve transposes its primal operator directly. Register
# a primitive transpose as well as a JVP; a function-level custom JVP alone
# does not cover that linear-transposition path.
from jax.extend import core
from jax.interpreters import ad, mlir, batching

_csr = core.Primitive('solver_csr_apply')

def native(data, col, ptr, x, *, shape, warp):
    return _original_matmul(BCSR((data, col, ptr), shape=shape), x)

def forward(data, col, ptr, x, *, shape, warp):
    return apply(BCSR((data, col, ptr), shape=shape), x, warp)

_csr.def_impl(forward)
_csr.def_abstract_eval(lambda data,col,ptr,x,*,shape,warp:
    jax.core.ShapedArray((shape[0],)+x.shape[1:],x.dtype))

def lowering(ctx,*args,shape,warp):
    return mlir.lower_fun(lambda *xs:forward(*xs,shape=shape,warp=warp),
                          multiple_results=False)(ctx,*args)
mlir.register_lowering(_csr,lowering,platform='cuda')

def csr_jvp(inputs,tangents,**params):
    data,col,ptr,x=inputs
    dd,_,_,dx=tangents
    value=_csr.bind(*inputs,**params)
    terms=[]
    if not isinstance(dx,ad.Zero):
        terms.append(_csr.bind(data,col,ptr,dx,**params))
    if not isinstance(dd,ad.Zero):
        terms.append(_csr.bind(dd,col,ptr,x,**params))
    change=ad.Zero.from_primal_value(value) if not terms else terms[0]
    if len(terms)==2:
        change=terms[0]+terms[1]
    return value,change
ad.primitive_jvps[_csr]=csr_jvp

def csr_transpose(ct,data,col,ptr,x,**params):
    if ad.is_undefined_primal(data):
        if ad.is_undefined_primal(x):
            raise TypeError('Cannot transpose CSR multiplication with both factors unknown')
        seed=jnp.zeros(data.aval.shape,data.aval.dtype)
        result=jax.linear_transpose(lambda d:native(d,col,ptr,x,**params),seed)(ct)[0]
        return result,None,None,None
    if ad.is_undefined_primal(x):
        seed=jnp.zeros(x.aval.shape,x.aval.dtype)
        result=jax.linear_transpose(lambda z:native(data,col,ptr,z,**params),seed)(ct)[0]
        return None,None,None,result
    return None,None,None,None
ad.primitive_transposes[_csr]=csr_transpose

def csr_batch(inputs,dims,**params):
    mapped=[i for i,d in enumerate(dims) if d is not batching.not_mapped]
    size=inputs[mapped[0]].shape[dims[mapped[0]]]
    values=[jnp.moveaxis(x,d,0) if d is not batching.not_mapped else
            jnp.broadcast_to(x,(size,)+x.shape) for x,d in zip(inputs,dims)]
    return jax.lax.map(lambda xs:_csr.bind(*xs,**params),tuple(values)),0
batching.primitive_batchers[_csr]=csr_batch

def csr_apply(A,x):
    return _csr.bind(A.data,A.indices.astype(jnp.int32),A.indptr.astype(jnp.int32),x,
                     shape=A.shape,warp=x.ndim==1 or x.shape[1]==1)

@jax.tree_util.register_pytree_node_class
class CudaBCSR(BCSR):
    """Same CSR storage and setup; specialise only dense right multiplication."""
    def __matmul__(self, x):
        if not isinstance(x, BCSR) and hasattr(x, 'ndim'):
            if not self.n_batch and not self.n_dense and x.ndim in (1, 2) and self.dtype == jnp.float64 and x.dtype == jnp.float64:
                return csr_apply(self, x)
        return _original_matmul(self, x)


# ============================================================================
# Direct reaction Jacobian
# ============================================================================
def cuda_jacobian(default_parameters):
    """Use the accepted CUDA Jacobian value; keep the decorated analytical rule."""
    def decorate(original):
        from jax.extend import core
        from jax.interpreters import ad, mlir, batching
        primitive = core.Primitive('solver_reaction_jacobian')

        def forward(P, G, parameters):
            return operator_call('ReactionJacobian', (P, G, parameters), ((P.shape[0], 6, 6),))[0]

        primitive.def_impl(forward)
        primitive.def_abstract_eval(lambda P, G, parameters:
            jax.core.ShapedArray((P.shape[0], 6, 6), jnp.float64))

        def lower(ctx, *args):
            return mlir.lower_fun(forward, multiple_results=False)(ctx, *args)
        mlir.register_lowering(primitive, lower, platform='cuda')

        def jvp(inputs, tangents):
            value = primitive.bind(*inputs)
            _, change = jax.jvp(original, tuple(inputs),
                                tuple(ad.instantiate_zeros(t) for t in tangents))
            return value, change
        ad.primitive_jvps[primitive] = jvp

        def transpose(ct, *inputs):
            unknown = [i for i, x in enumerate(inputs) if ad.is_undefined_primal(x)]
            if not unknown:
                return (None,) * len(inputs)
            if isinstance(ct, ad.Zero):
                return tuple(ad.Zero(x.aval) if i in unknown else None for i, x in enumerate(inputs))
            seeds = tuple(jnp.zeros(inputs[i].aval.shape, inputs[i].aval.dtype) for i in unknown)
            def linear(*values):
                args = list(inputs)
                for i, value in zip(unknown, values):
                    args[i] = value
                return original(*args)
            gradients = jax.linear_transpose(linear, *seeds)(ct)
            result = [None] * len(inputs)
            for i, gradient in zip(unknown, gradients):
                result[i] = gradient
            return tuple(result)
        ad.primitive_transposes[primitive] = transpose

        def batch(inputs, dims):
            mapped = [i for i, d in enumerate(dims) if d is not batching.not_mapped]
            if not mapped:
                return primitive.bind(*inputs), batching.not_mapped
            size = inputs[mapped[0]].shape[dims[mapped[0]]]
            arrays = tuple(jnp.moveaxis(x, d, 0) if d is not batching.not_mapped else
                           jnp.broadcast_to(x, (size,) + x.shape) for x, d in zip(inputs, dims))
            return jax.lax.map(lambda xs: primitive.bind(*xs), arrays), 0
        batching.primitive_batchers[primitive] = batch

        @jax.jit
        def reaction_jacobian(P, G, parameters=None):
            values = default_parameters if parameters is None else parameters
            return primitive.bind(P, G, values)
        return reaction_jacobian

    return decorate
