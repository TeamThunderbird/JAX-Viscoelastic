import os

flags = os.environ.get("XLA_FLAGS", "")
if "xla_disable_hlo_passes" not in flags:
    os.environ["XLA_FLAGS"] = (flags + " --xla_disable_hlo_passes=constant_folding").strip()
import time
import sys
from pathlib import Path
from importlib import import_module

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import meshio
import numpy as np
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
from jax.scipy.sparse.linalg import gmres
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la
import gc

jax.config.update("jax_enable_x64", True)

from src.cuda.cuda_backend import cuda_eigh, cuda_exp, cuda_source, cuda_wls, cuda_gradient_hessian, cuda_face_sum, cuda_diffusion, cuda_gauss

#separate boolean for lid-driven cavity simulations
LID_DRIVEN = True 

# Flow parameters: edit these and the central boundary definitions for your case.
USE_MOMENTUM_CONVECTION = False  # True includes inertia; False gives creeping flow.
STOKES_FLOW = True #True disables both the time derivative as well as momentum convection (if set to True as well). Stokes flow is recovered.
# nondimensional flow parameters
RE_USER = 1.0  # coefficient convention for inertia-free steady state if momentum_convection=False; otherwise Re=1.0 is the reference Reynolds number.
Re = RE_USER if not STOKES_FLOW else 1.0 #nondimensional number used in the momentum equation. If STOKES_FLOW=True, Re is set to 1.0 and the 
                                         #momentum equation is solved without the time derivative and convection terms.

DEFINE_DE = False
De = 1.4  # Wi if length ratio and velocity ratio are both 1.0

# Benchmark scales relative to the solver's reference scales.
DE_LENGTH_RATIO = 1.0  # length_De / length_ref
DE_VELOCITY_RATIO = 1.0  # velocity_De / velocity_ref

Wi = De * DE_LENGTH_RATIO / DE_VELOCITY_RATIO if DEFINE_DE else De

L = 100e7
Sc = 10.0

# nondimensional inlet velocity
# BC SETTINGS: values and mode switches; masks are together after mesh topology.
USE_PARABOLIC_INLET = False  # True uses a parabolic inlet profile; False uses uniform inlet velocity.
Uin = 1.0
Vin = 0.0
Win = 0.0
INLET_RAMP_TIME = 0.0
PRESSURE_DRIVEN = False
dpdx = -1.0  # nondimensional imposed streamwise pressure gradient
dpdy = 0.0
dpdz = 0.0
pressure_drive = jnp.array([-dpdx, -dpdy, -dpdz]) if PRESSURE_DRIVEN else jnp.zeros(3)

USE_PERIODIC_BCS = False
PERIODIC_PATCH_A = "periodic_a"
PERIODIC_PATCH_B = "periodic_b"
R_periodic = np.eye(3)  # translational periodicity
t_periodic = None

MESH_IS_NONDIMENSIONAL = True
REFERENCE_LENGTH = 1.0  # Dimensional characteristic length, in mesh units.
MESH_FILE = "Habla_M3_mesh.msh"
PSEUDO_2D = False  # x-y single-layer validation ie. pseudo-2D; False retains 3-D reconstruction.

USE_OLIVEIRA = True
USE_IMPLICIT_POLYMER = True
ENABLE_BACKPROP = False
DYNAMIC_LOOP = True
FIXED_DT = 1e-3
FIXED_STEPS = 100

POLYMER_RTOL = 1e-10
POLYMER_ATOL = 1e-12
POLYMER_MAX_PICARD = 12
POLYMER_MAX_NEWTON = 12
RESTART_FILE = None
USE_VTU_RESTART = False
VTU_RESTART_FILE = None
VTU_RESTART_TIME = None

USE_STEADY_INITIALISATION = False
STEADY_ONLY = False
STEADY_TOL = 1e-6
STEADY_MAX_ITER = 300
STEADY_REPORT_INTERVAL = 1
STEADY_LINEAR_TOL = 1e-6  # Target for every steady Newton correction.
STEADY_KRYLOV_RESTART = 80
STEADY_OUTPUT_FILE = "Habla_M3.vtu"

USE_CFL_DT = True

ENABLE_ELASTIC_CFL = True  # True includes explicit FENE-P wave speeds in the CFL limit.
USE_ELASTIC_CFL = ENABLE_ELASTIC_CFL = False if STOKES_FLOW else ENABLE_ELASTIC_CFL  

USE_FENE_DT = True
USE_EXTENSIBILITY_DT = True  # dt_L proposal; rejection switch is independent.
USE_LAMBDA_DT = True  # existing eigenvalue-growth rejection limit.
USE_GAP_RATIO_REJECTION = False  # separate A1/A2 gap-consumption retry switch.

# Select exactly one advection scheme for momentum and polymer transport.
USE_CUBISTA = True
USE_SOU = False
USE_MUSCL = False
USE_UPWIND = False

if sum((USE_CUBISTA, USE_SOU, USE_MUSCL, USE_UPWIND)) != 1:
    raise ValueError("Select exactly one advection scheme.")

USE_VENKATAKRISHNAN_LIMITER = False
# Finite values, Tr(A)<L^2, implicit roots and linear success always remain checked.

REPORT_INTERVAL = 20  # Positive integer; 1 prints every accepted timestep.

# viscosity
mus = 0.5  # solvent viscosity
mup = 0.5  # polymer viscosity
beta = mus / (mus + mup)

# diffusion parameters
ENABLE_DIFFUSION = False
Gamma_psi = 0.0
kMAD = beta / (Re * Sc) if ENABLE_DIFFUSION else 0.0
parameters = jnp.asarray([Wi, L, Re, mus, mup, Sc], dtype=jnp.float64)
DEFAULT_PARAMETERS = parameters

# nondimensional time
CORRECTION_RTOL = 1e-8
CORRECTION_MAX_BATCHES = 60


t_end = 80.0
dt = jnp.asarray(5e-4)

dt_max = 5e-1
dt_min = 7.5e-4
dt_pseudo = 1e-1
dt_fene_pseudo = 5e-3

CFL_max = 1.8  # set max CFL number for timestep control
lambda_growth_max = 2.0  # set max eigenvalue growth for timestep control. Serves as reference for timestep rejection
# if max eigenvalue growth is exceeded, the timestep is rejected and the timestep is reduced by a factor of 0.5

eps = 1e-8
gamma = 1.0 - 1.0 / jnp.sqrt(2.0)  # ARS 222 Coefficient

delta = 1.0 - 1.0 / (2.0 * gamma)  # ARS 222 Coefficient

theta = 1.0 / 3.0  # MUSCL blending parameter
coupling_tol = 1e-6
max_inner = 1

# ===========================================================================================================================================================
from src.mesh_processing.mesh_processing import build_mesh
(N_safe, Ncells, Nfaces, Sf, active_faces, cell_centroids, cell_face_sign, cell_faces, cell_records, cell_volumes, cylinder_faces, face_areas,
 face_centroids, face_covariance, face_entries, face_physical_ids, face_second_moment, i, inlet_faces, is_connected, is_internal, lid_faces,
 limiter_volumes, neighbours, normals_oriented_unit, outlet_faces, owners, periodic_R, periodic_faces, periodic_master, periodic_partner,
 periodic_shift, periodic_t, plane_tol, points, pseudo_2d_faces, slip_faces, symmetry_faces, topological_connected, wall_faces,) = build_mesh(
    MESH_FILE, MESH_IS_NONDIMENSIONAL, PERIODIC_PATCH_A, PERIODIC_PATCH_B, PRESSURE_DRIVEN, PSEUDO_2D, REFERENCE_LENGTH, R_periodic,
    USE_PERIODIC_BCS, Win, jnp, meshio, np, t_periodic)

from src.boundary_conditions_setup.boundary_conditions_setup import build_boundaries
(A_bc, coupled_boundary, impermeable_bc, inlet_profile, inlet_velocity, lid_profile, p_bc, pressure_dirichlet_faces, pressure_has_nullspace,
 pressure_neumann_faces, psi_bc, psi_dirichlet_faces, psi_neumann_faces, slip_faces, symmetry_faces, tau_dirichlet_faces, tau_neumann_faces,
 tensor_symmetry_odd, tilted_faces, u_bc, v_bc, velocity_bcs, velocity_dirichlet_faces, velocity_neumann_faces, w_bc,) = build_boundaries(
    INLET_RAMP_TIME, LID_DRIVEN, Nfaces, PRESSURE_DRIVEN, PSEUDO_2D, USE_PARABOLIC_INLET, Uin, Vin, Win, cylinder_faces, face_centroids,
    face_entries, inlet_faces, is_connected, jax, jnp, lid_faces, normals_oriented_unit, np, outlet_faces, periodic_faces, points, slip_faces,
    symmetry_faces, wall_faces)

from src.mesh_processing.mesh_processing import build_face_geometry
(alpha, cell_centroids, d, face_centroids, interp_weight, is_connected, k, neighbours, owners, weight, xN,) = build_face_geometry(
    N_safe, Ncells, Sf, cell_centroids, cell_volumes, dt_pseudo, face_centroids, is_connected, jnp, neighbours, owners, periodic_R,
    periodic_faces, periodic_t, topological_connected)

from src.operators.operators import build_face_sum
(face_to_cell_sum, vector_face_mask,) = build_face_sum(cell_face_sign, cell_faces, cuda_face_sum, jax, jnp)

from src.wls_setup.wls_setup import build_wls
(A_inv_psi, A_inv_velocity, boundary_basis, boundary_normal_basis, cell_boundary_faces, q_ai, q_bf, q_h, q_ids, q_internal, q_polymer,
 q_pressure, q_rN, q_rO, q_velocity, quadratic_factor, w, zero_faces,) = build_wls(
    N_safe, Ncells, PSEUDO_2D, Sf, USE_PERIODIC_BCS, alpha, cell_centroids, cell_volumes, d, face_areas, face_centroids, face_entries,
    face_physical_ids, face_second_moment, is_connected, is_internal, jnp, k, la, neighbours, normals_oriented_unit, np, outlet_faces, owners,
    periodic_shift, periodic_t, pressure_dirichlet_faces, pressure_neumann_faces, pseudo_2d_faces, psi_dirichlet_faces, psi_neumann_faces,
    tau_dirichlet_faces, tau_neumann_faces, velocity_dirichlet_faces, velocity_neumann_faces, weight, xN)

from src.operators.operators import build_operators
(BCSR, coefficient_face_matrices, cuda_jacobian, current_operator, device_csr, divergence_cpu, divergence_transpose, face_divergence,
 initial_U_cpu, interpolation_transpose, mass_face_boundary, mass_face_matrices, mass_face_transpose, neighbour_ids, owner_ids,
 polymer_operator_cpu, polymer_operator_gpu, pressure_boundary, pressure_face_bc_cpu, pressure_face_matrix, pressure_gauge_rows,
 pressure_gradient_bc_cpu, pressure_gradient_boundary, pressure_gradient_cpu, pressure_gradient_matrices, pressure_left_modes, pressure_modes,
 pressure_operator_cpu, pressure_poisson_cpu, pressure_poisson_matrix, pressure_weights, pyamg, same_velocity_operator, setup_t0, topology_np,
 velocity_bc_values, velocity_boundary, velocity_boundary_cpu, velocity_divergence_matrices, velocity_operators_cpu, velocity_operators_gpu,
 volume_matrix,) = build_operators(
    ENABLE_DIFFUSION, INLET_RAMP_TIME, N_safe, Ncells, Nfaces, PSEUDO_2D, Sf, USE_OLIVEIRA, USE_PERIODIC_BCS, active_faces, alpha,
    boundary_basis, boundary_normal_basis, cell_boundary_faces, cell_volumes, coupled_boundary, d, face_areas, face_entries, face_physical_ids,
    face_second_moment, impermeable_bc, interp_weight, is_connected, jnp, k, kMAD, la, normals_oriented_unit, np, owners, periodic_faces,
    periodic_master, periodic_partner, plane_tol, pressure_dirichlet_faces, pressure_has_nullspace, pseudo_2d_faces, psi_dirichlet_faces,
    psi_neumann_faces, q_ai, q_bf, q_h, q_ids, q_internal, q_polymer, q_pressure, q_rN, q_rO, q_velocity, quadratic_factor, slip_faces, sp,
    symmetry_faces, tilted_faces, time, topological_connected, u_bc, v_bc, velocity_dirichlet_faces, velocity_neumann_faces, w_bc, zero_faces)

from src.preconditioners.preconditioners import build_amg_hierarchies
(amg_prolongation, amg_restriction, current_operator, mass_levels, orthogonal_matrix, pressure_coarse_inverse, pressure_level_damping,
 pressure_level_diagonals, pressure_levels_cpu, pressure_levels_gpu, prolongation_cpu, restriction_cpu, same_viscous_hierarchy, stiffness_levels,
 transfer_amg, viscous_hierarchies,) = build_amg_hierarchies(
    Ncells, alpha, beta, coupled_boundary, device_csr, jnp, neighbour_ids, np, owner_ids, pressure_dirichlet_faces, pressure_has_nullspace,
    pressure_poisson_cpu, pyamg, sp, topology_np, velocity_boundary_cpu, velocity_operators_cpu, volume_matrix)

del velocity_boundary_cpu
from src.preconditioners.preconditioners import build_endpoint_pressure_amg
(cell_pressure_amg,) = build_endpoint_pressure_amg(
    USE_OLIVEIRA, cell_volumes, device_csr, jnp, np, pressure_gradient_cpu, pressure_left_modes, pressure_modes, pyamg, velocity_operators_cpu)

del pressure_gradient_cpu, pressure_gradient_bc_cpu

# Drop host assembly matrices after transfer. No fine-grid dense matrix is formed.
print(f"Quadratic sparse operators and {len(amg_prolongation)+1}-level AMG ready: " f"{time.perf_counter()-setup_t0:.2f} s", flush=True)

del (
    velocity_operators_cpu,
    polymer_operator_cpu,
    pressure_operator_cpu,
    current_operator,
    pressure_levels_cpu,
    mass_levels,
    stiffness_levels,
    transfer_amg,
)
del (pressure_poisson_cpu, volume_matrix, divergence_cpu, orthogonal_matrix, prolongation_cpu, restriction_cpu)
for temporary_name in (
    "sample_weights",
    "stencil_cells",
    "boundary_face_ids",
    "cell_lengths",
    "pressure_fit",
    "pressure_lift",
    "cell_neighbours",
    "stencils",
    "stencil_offsets",
):
    globals().pop(temporary_name, None)
gc.collect()

# ===========================================================================================================================================================
# JIT wrapper and shared operator data
# Compile each function once and pass the mesh/operator arrays through mesh_data.
# ===========================================================================================================================================================
from src.operators.operators import build_operator_data
(mesh_jit, operators,) = build_operator_data(
    A_bc, A_inv_psi, A_inv_velocity, N_safe, Re, Sf, active_faces, alpha, amg_prolongation, amg_restriction, cell_centroids, cell_face_sign,
    cell_faces, cell_pressure_amg, cell_volumes, coefficient_face_matrices, device_csr, divergence_transpose, face_areas, face_centroids,
    face_covariance, face_divergence, impermeable_bc, inlet_faces, inlet_profile, interp_weight, interpolation_transpose, is_connected, jax, jnp,
    k, lid_faces, lid_profile, limiter_volumes, mass_face_boundary, mass_face_matrices, mass_face_transpose, normals_oriented_unit, np, owners,
    p_bc, parameters, periodic_faces, polymer_operator_gpu, pressure_boundary, pressure_coarse_inverse, pressure_dirichlet_faces,
    pressure_face_bc_cpu, pressure_face_matrix, pressure_gauge_rows, pressure_gradient_boundary, pressure_gradient_matrices, pressure_left_modes,
    pressure_level_damping, pressure_level_diagonals, pressure_levels_gpu, pressure_modes, pressure_poisson_matrix, pressure_weights,
    pseudo_2d_faces, psi_bc, psi_dirichlet_faces, psi_neumann_faces, q_ai, q_bf, q_h, q_ids, q_internal, q_polymer, q_pressure, q_rN, q_rO,
    q_velocity, slip_faces, symmetry_faces, tensor_symmetry_odd, u_bc, v_bc, velocity_bc_values, velocity_boundary, velocity_dirichlet_faces,
    velocity_divergence_matrices, velocity_neumann_faces, velocity_operators_gpu, viscous_hierarchies, w_bc, xN)

from src.operators.operators import build_runtime_operators
(divergence_velocity_flux, face_drag, face_solve, normalise_pressure, pack_state, pressure_gradient, tensor_boundary, unpack_state,
 velocity_boundary_value, velocity_face_values, velocity_flux_linear,) = build_runtime_operators(
    Ncells, Nfaces, STOKES_FLOW, coupled_boundary, jnp, mesh_jit)

from src.preconditioners.preconditioners import build_preconditioners
(adjoint_pressure_preconditioner, amg_vcycle, pressure_amg_preconditioner, viscous_vcycle,) = build_preconditioners(
    STOKES_FLOW, jax, jnp, mesh_jit, operators)

build_pressure_and_face_reconstruction = import_module('src.momentum and pressure.momentum and pressure').build_pressure_and_face_reconstruction
(cell_pressure_solve, compactPressureNative, faceAverage, faceBoundary, facePressure, faceStageChange, faceStageVelocity, faceWeighted,
 poisson_krylov, poisson_solve, prepareState, pressure_poisson, reconstruct_F, steadyFace, stokesStageFlux,) = build_pressure_and_face_reconstruction(
    CORRECTION_MAX_BATCHES, CORRECTION_RTOL, STOKES_FLOW, USE_OLIVEIRA, amg_vcycle, coupled_boundary, divergence_velocity_flux, face_solve,
    gmres, jax, jnp, mesh_jit, normalise_pressure, operators, pressure_amg_preconditioner, pressure_gradient, velocity_bcs, velocity_flux_linear)

from src.gradient.gradient import build_gradient
(gradient, gradientCUDA, gradientJAX, quadratic_wls_coefficients, quadratic_wls_coefficientsCUDA, quadratic_wls_coefficientsJAX,) = build_gradient(
    Ncells, Nfaces, PSEUDO_2D, coupled_boundary, cuda_gauss, cuda_gradient_hessian, cuda_wls, jax, jnp, mesh_jit, pressure_gradient,
    same_velocity_operator, velocity_boundary_value)

from src.autodiff.autodiff_code.autodiff import build_initial_derivative_rules
(compactPressureAD, compactPressureBackward, compactPressureForward, compactPressureResidual, coupledPressureCorrectionValues, gradientCUDAJVP,
 implicit_backward, quadratic_wls_coefficientsCUDAJVP,) = build_initial_derivative_rules(
    STOKES_FLOW, adjoint_pressure_preconditioner, compactPressureNative, gmres, gradientCUDA, gradientJAX, jax, jnp, mesh_jit,
    normalise_pressure, pressure_gradient, pressure_poisson, quadratic_wls_coefficientsCUDA, quadratic_wls_coefficientsJAX, reconstruct_F,
    unpack_state, velocity_flux_linear)

build_compact_pressure = import_module('src.momentum and pressure.momentum and pressure').build_compact_pressure
(compactPressure,) = build_compact_pressure(ENABLE_BACKPROP, compactPressureAD, compactPressureNative, mesh_jit)

build_divergence = import_module('src.divergence.divergence(advection)').build_divergence
(divergence_SOU, divergence_advection, divergence_cubista, divergence_muscl, divergence_upwind, neighbour_bounds, venkatakrishnan_limiter,) = build_divergence(
    Nfaces, PSEUDO_2D, USE_CUBISTA, USE_MUSCL, USE_SOU, USE_VENKATAKRISHNAN_LIMITER, coupled_boundary, face_to_cell_sum, gradient, jax, jnp,
    mesh_jit, quadratic_wls_coefficients, same_velocity_operator, theta, vector_face_mask, velocity_face_values)

from src.laplacian.laplacian import build_laplacian
(laplacian_A, laplacian_momentum_quadratic, laplacian_quadratic, laplacian_quadraticCUDA, laplacian_quadraticJAX,) = build_laplacian(
    Ncells, Nfaces, coupled_boundary, cuda_diffusion, face_to_cell_sum, jax, jnp, mesh_jit, quadratic_wls_coefficients, same_velocity_operator,
    tensor_boundary, velocity_boundary_value)

build_momentum_operators = import_module('src.momentum and pressure.momentum and pressure').build_momentum_operators
(correction_operator, faceCorrection, faceRhs, lhs_operator_ars, momentum_viscosity, stokesStageMomentum,) = build_momentum_operators(
    ENABLE_DIFFUSION, Ncells, Nfaces, STOKES_FLOW, coupled_boundary, divergence_velocity_flux, faceAverage, facePressure, faceStageChange,
    faceWeighted, face_drag, jnp, laplacian_momentum_quadratic, mesh_jit, pack_state, pressure_gradient, pressure_poisson, unpack_state,
    velocity_boundary_value)

from src.preconditioners.preconditioners import build_stage_preconditioners
(adjoint_correction_preconditioner, adjoint_fluid_preconditioner, correction_batch, correction_preconditioner, faceCorrectionBatch,
 helmholtz_preconditioner,) = build_stage_preconditioners(
    ENABLE_DIFFUSION, STOKES_FLOW, correction_operator, faceCorrection, gmres, jax, jnp, lhs_operator_ars, mesh_jit, pack_state,
    pressure_amg_preconditioner, pressure_gradient, same_viscous_hierarchy, unpack_state, viscous_vcycle)

build_native_momentum_solves = import_module('src.momentum and pressure.momentum and pressure').build_native_momentum_solves
(coupledPressureCorrectionNative, momentum_predictor, predictor_krylov, solveFaceStageNative,) = build_native_momentum_solves(
    BCSR, CORRECTION_MAX_BATCHES, CORRECTION_RTOL, STOKES_FLOW, correction_batch, correction_operator, faceCorrectionBatch, faceStageVelocity,
    gmres, helmholtz_preconditioner, jax, jnp, lhs_operator_ars, mesh_jit, momentum_viscosity, normalise_pressure, operators, pack_state,
    pressure_gradient, reconstruct_F, unpack_state, velocity_flux_linear)

from src.autodiff.autodiff_code.autodiff import build_fluid_derivative_rules
(coupledPressureCorrectionAD, coupledPressureCorrectionBackward, coupledPressureCorrectionForward, coupledPressureCorrectionResidual,
 faceStageResidual, laplacian_quadraticCUDAJVP, solveFaceStageAD, solveFaceStageBackward, solveFaceStageForward,) = build_fluid_derivative_rules(
    STOKES_FLOW, adjoint_correction_preconditioner, adjoint_fluid_preconditioner, correction_operator, coupledPressureCorrectionNative,
    coupledPressureCorrectionValues, faceStageVelocity, implicit_backward, jax, jnp, laplacian_quadraticCUDA, laplacian_quadraticJAX,
    lhs_operator_ars, mesh_jit, momentum_viscosity, normalise_pressure, pack_state, pressure_gradient, reconstruct_F, solveFaceStageNative,
    unpack_state)

build_fluid_stage_dispatch = import_module('src.momentum and pressure.momentum and pressure').build_fluid_stage_dispatch
(coupled_pressure_correction, solveFaceStage, stokesFluidStage,) = build_fluid_stage_dispatch(
    ENABLE_BACKPROP, USE_OLIVEIRA, coupledPressureCorrectionAD, coupledPressureCorrectionNative, faceStageVelocity, jnp, momentum_predictor,
    momentum_viscosity, operators, pressure_gradient, solveFaceStageAD, solveFaceStageNative, unpack_state)

from src.polymer.polymer import build_polymer
(MAD_coefficient, MAD_diffusion, expDerivative, expSecondDerivative, fene_stage1, fene_stage2, implicitPolymerNative, implicit_log_relaxation,
 logDerivative, logRelaxation, logTensor, log_stretch_pair, matrix_exp_3x3, polymerAdvection, polymerJacobian, polymerMatrix, polymerReaction,
 polymerRhs, polymerStretch, polymerValues, polymerVector, tau_stress,) = build_polymer(
    DEFAULT_PARAMETERS, ENABLE_DIFFUSION, Ncells, Nfaces, POLYMER_ATOL, POLYMER_MAX_NEWTON, POLYMER_MAX_PICARD, POLYMER_RTOL, cuda_eigh,
    cuda_exp, cuda_jacobian, cuda_source, delta, divergence_advection, eps, gamma, gmres, gradient, jax, jnp, laplacian_A, laplacian_quadratic,
    mesh_jit, operators, tensor_boundary)

build_stress_divergence = import_module('src.divergence.divergence(advection)').build_stress_divergence
(div_tau,) = build_stress_divergence(Ncells, Nfaces, PSEUDO_2D, coupled_boundary, jnp, mesh_jit, tau_stress, tensor_boundary)

build_momentum_stages = import_module('src.momentum and pressure.momentum and pressure').build_momentum_stages
(endpoint_pressure, explicitMomentum, momentum_stage, recoverFacePressure, recover_pressure,) = build_momentum_stages(
    BCSR, ENABLE_DIFFUSION, INLET_RAMP_TIME, Ncells, Nfaces, PRESSURE_DRIVEN, STOKES_FLOW, USE_MOMENTUM_CONVECTION, Uin, Vin, Win,
    cell_pressure_solve, compactPressure, coupled_pressure_correction, delta, div_tau, divergence_advection, divergence_velocity_flux,
    faceAverage, faceBoundary, facePressure, faceWeighted, face_drag, fene_stage1, fene_stage2, gamma, inlet_velocity, jax, jnp,
    laplacian_momentum_quadratic, mesh_jit, momentum_predictor, momentum_viscosity, normalise_pressure, operators, pressure_drive,
    pressure_gradient, reconstruct_F, tau_stress, velocity_bcs)

from src.timestepper.timestepper import build_adaptive_timestep
(accept_or_reject, adaptive_dt,) = build_adaptive_timestep(
    CFL_max, ENABLE_DIFFUSION, L, Ncells, PSEUDO_2D, USE_CFL_DT, USE_ELASTIC_CFL, USE_EXTENSIBILITY_DT, USE_FENE_DT, USE_GAP_RATIO_REJECTION,
    USE_IMPLICIT_POLYMER, USE_LAMBDA_DT, USE_MOMENTUM_CONVECTION, dt_max, eps, jax, jnp, lambda_growth_max, mesh_jit, operators)

from src.steady_solver.steady_solver import build_steady
(buildSteadyMatrix, steady_csr, steady_operators,) = build_steady(
    L, Ncells, Nfaces, PSEUDO_2D, Re, USE_OLIVEIRA, Wi, beta, coupled_boundary, div_tau, divergence_advection, fene_stage1, gradient, jax, jnp,
    laplacian_momentum_quadratic, log_stretch_pair, matrix_exp_3x3, np, operators, pressure_drive, pressure_gradient, reconstruct_F, sp,
    steadyFace, tau_stress)

from src.preconditioners.preconditioners import build_steady_preconditioners
(steadyPreconditioner, steady_preconditioner,) = build_steady_preconditioners(
    Ncells, Re, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, coupled_boundary, la, np, operators, sp, spla, steady_csr)

build_face_momentum_setup = import_module('src.momentum and pressure.momentum and pressure').build_face_momentum_setup
(buildFaceMomentum,) = build_face_momentum_setup(Ncells, Re, coupled_boundary, jnp, np, sp, steady_csr)

from src.autodiff.autodiff_code.autodiff import build_polymer_derivative_rules
(implicitPolymerAD, implicitPolymerBackward, implicitPolymerForward, logRelaxationJVP, logTensorJVP, matrixExpJVP, polymerReactionJVP,
 polymerStageResidual, polymerStretchJVP, polymerValuesJVP, stokesPolymerStageBackward, stokesPolymerStageResidual,) = build_polymer_derivative_rules(
    DEFAULT_PARAMETERS, Ncells, adjoint_fluid_preconditioner, expDerivative, explicitMomentum, gradient, implicitPolymerNative,
    implicit_backward, jax, jnp, logDerivative, logRelaxation, logTensor, matrix_exp_3x3, mesh_jit, pack_state, polymerJacobian, polymerMatrix,
    polymerReaction, polymerRhs, polymerStretch, polymerValues, polymerVector, stokesStageFlux, stokesStageMomentum, unpack_state)

from src.polymer.polymer import build_implicit_polymer_stages
(implicitPolymer, stokesPolymerStageNative,) = build_implicit_polymer_stages(
    CORRECTION_RTOL, ENABLE_BACKPROP, POLYMER_MAX_PICARD, explicitMomentum, gradient, implicitPolymerAD, implicitPolymerNative, jax, jnp,
    mesh_jit, pack_state, polymerMatrix, polymerRhs, polymerValues, stokesFluidStage, stokesStageMomentum)

from src.autodiff.autodiff_code.autodiff import build_coupled_stage_derivative
(stokesPolymerStageAD, stokesPolymerStageForward,) = build_coupled_stage_derivative(jax, stokesPolymerStageBackward, stokesPolymerStageNative)

from src.polymer.polymer import build_stokes_polymer_stage
(stokesPolymerStage,) = build_stokes_polymer_stage(
    ENABLE_BACKPROP, Ncells, gradient, jnp, polymerRhs, polymerValues, stokesPolymerStageAD, stokesPolymerStageNative, stokesStageFlux,
    unpack_state)

from src.timestepper.timestepper import build_timestepper
(advanceStages, advanceStokesStages, fixed_run, timestep,) = build_timestepper(
    ENABLE_DIFFUSION, Ncells, STOKES_FLOW, USE_IMPLICIT_POLYMER, USE_OLIVEIRA, coupled_pressure_correction, delta, explicitMomentum, faceAverage,
    faceRhs, fene_stage1, fene_stage2, gamma, implicitPolymer, jax, jnp, momentum_predictor, momentum_stage, momentum_viscosity,
    normalise_pressure, operators, polymerMatrix, polymerValues, polymerVector, pressure_gradient, recoverFacePressure, recover_pressure,
    solveFaceStage, stokesFluidStage, stokesPolymerStage, tau_stress, velocity_bcs)

from src.output.output import build_vtu_reader
(readVTUFields,) = build_vtu_reader(L, Ncells, cell_records, jnp, meshio, np, points)

from src.operators.operators import build_steady_flux_operators
(buildSteadyFlux, build_coupled_steady_flux,) = build_steady_flux_operators(coupled_boundary, device_csr, np, sp, steady_csr)

from src.steady_solver.steady_solver import build_steady_initialisation
(initialise_steady,) = build_steady_initialisation(
    L, Ncells, Re, STEADY_KRYLOV_RESTART, STEADY_LINEAR_TOL, STEADY_REPORT_INTERVAL, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    buildSteadyFlux, coupled_boundary, jax, jnp, laplacian_momentum_quadratic, normalise_pressure, np, operators, pressure_drive,
    pressure_gradient, reconstruct_F, sp, spla, steadyFace, steady_csr, steady_operators, steady_preconditioner, time)

if USE_OLIVEIRA:
    operators.update(buildFaceMomentum(operators))

import hashlib

meshSignature = hashlib.sha256(np.asarray(points).tobytes() + np.asarray(cell_centroids).tobytes()).hexdigest()
# Checkpoint compatibility includes physical boundary data and inlet time dependence.
boundaryHash = hashlib.sha256()
for name in (
    "velocity_dirichlet_faces",
    "velocity_neumann_faces",
    "pressure_dirichlet_faces",
    "velocity_bc_values",
    "p_bc",
    "psi_bc",
    "Sf",
    "owners",
    "N_safe",
):
    boundaryHash.update(np.asarray(operators[name]).tobytes())
boundaryHash.update(np.asarray([Uin, Vin, Win, INLET_RAMP_TIME, PRESSURE_DRIVEN, USE_PERIODIC_BCS]).tobytes())
boundaryHash.update(np.asarray(pressure_drive).tobytes())
boundaryHash.update(b"face-centroid velocity flux v1")
boundaryHash.update(b"overdetermined quadratic WLS v1")
legacyBoundarySignature = boundaryHash.hexdigest()
boundaryHash.update(b"quadratic face-average reconstruction v1")
boundarySignature = boundaryHash.hexdigest()
from src.output.output import build_restart
(restartState, restartVTU,) = build_restart(
    Gamma_psi, L, Ncells, Nfaces, PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta, boundarySignature,
    cell_volumes, compactPressureNative, dt, faceAverage, faceBoundary, face_to_cell_sum, jnp, kMAD, legacyBoundarySignature, meshSignature,
    normalise_pressure, np, operators, readVTUFields, tau_stress, velocity_bcs)

restartData = None

u = jnp.zeros(Ncells)
v = jnp.zeros(Ncells)
w = jnp.zeros(Ncells)
p = jnp.zeros(Ncells)

An = jnp.tile(jnp.eye(3)[None, :, :], (Ncells, 1, 1))

u = jnp.zeros(Ncells)
v = jnp.zeros(Ncells)
w = jnp.zeros(Ncells)
p = jnp.zeros(Ncells)

psi11 = jnp.zeros(Ncells)
psi12 = jnp.zeros(Ncells)
psi13 = jnp.zeros(Ncells)

psi21 = jnp.zeros(Ncells)
psi22 = jnp.zeros(Ncells)
psi23 = jnp.zeros(Ncells)

psi31 = jnp.zeros(Ncells)
psi32 = jnp.zeros(Ncells)
psi33 = jnp.zeros(Ncells)

print("mean |Sf| =", np.mean(np.linalg.norm(np.asarray(Sf), axis=1)))
print("max  |Sf| =", np.max(np.linalg.norm(np.asarray(Sf), axis=1)))

print("mean alpha =", np.mean(np.asarray(alpha)))
print("max alpha =", np.max(np.asarray(alpha)))

print("mean |k| =", np.mean(np.linalg.norm(np.asarray(k), axis=1)))

print("mean volume =", np.mean(np.asarray(cell_volumes)))
print("mean area =", np.mean(np.asarray(face_areas)))

Psi = jnp.stack([psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33], axis=1).reshape(Ncells, 3, 3)

An = jnp.broadcast_to(jnp.eye(3), (Ncells, 3, 3))
eigvals_A = jnp.ones((Ncells, 3), dtype=An.dtype)
R_A = An
tau_n = tau_stress(An, L, 0)

# _________INITIALISATION____________
u = jnp.zeros(Ncells, dtype=jnp.float64)
v = jnp.zeros(Ncells, dtype=jnp.float64)
w = jnp.zeros(Ncells, dtype=jnp.float64)
p = jnp.zeros(Ncells, dtype=jnp.float64)

F = reconstruct_F(u, v, w)

if INLET_RAMP_TIME <= 0.0:
    u, v, w = jnp.asarray(initial_U_cpu).T
    F = reconstruct_F(u, v, w)
del initial_U_cpu

state = (
    u,
    v,
    w,
    p,
    F,
    psi11,
    psi12,
    psi13,
    psi21,
    psi22,
    psi23,
    psi31,
    psi32,
    psi33,
    tau_n,
    An,
    eigvals_A,
    R_A,
    jnp.zeros((Ncells, 3)),
    jnp.asarray(0.0),
    p,
    jnp.asarray(0.0),
)
state = prepareState(state)
if USE_VTU_RESTART:
    if RESTART_FILE:
        raise ValueError("Select either NPZ or VTU restart, not both.")
    if not np.isfinite(VTU_RESTART_TIME) or not 0.0 <= VTU_RESTART_TIME < t_end:
        raise ValueError("VTU_RESTART_TIME must be within the simulation interval.")
    state = restartVTU(VTU_RESTART_FILE, VTU_RESTART_TIME)
elif RESTART_FILE:
    state, restartData = restartState(RESTART_FILE, state)
if USE_STEADY_INITIALISATION and not RESTART_FILE and not USE_VTU_RESTART:
    state = initialise_steady(state, tol=STEADY_TOL, maxiter=STEADY_MAX_ITER)
# ___________________________________

cell_types = list(dict.fromkeys(ctype for ctype, _ in cell_records))

output_cells = []
cell_ids = []

for ctype in cell_types:
    ids = np.array([i for i, (ct, _) in enumerate(cell_records) if ct == ctype])
    output_cells.append((ctype, np.asarray([cell_records[i][1] for i in ids])))
    cell_ids.append(ids)

from src.output.output import build_output
(save_snapshot,) = build_output(cell_ids, cell_volumes, endpoint_pressure, face_to_cell_sum, meshio, np, output_cells, points)

t = float(state[19]) if USE_VTU_RESTART else 0.0
i = 0
dt_prev = float(dt)
C_fene = 1.0
retry_cap = jnp.inf
time_hist = []
umax_hist = []
vmax_hist = []
wmax_hist = []
pmax_hist = []
divmax_hist = []
traceA_hist = []
cfl_hist = []
dt_hist = []

run_t0 = time.time()

An_prev = state[15]
dt_prev = float(dt)

snapshot_dir = "Snapshots_Habla_M3"
if USE_VTU_RESTART:
    snapshot_dir = "Snapshots_Habla_M3_restart"
    if os.path.realpath(snapshot_dir) == os.path.dirname(os.path.realpath(VTU_RESTART_FILE)):
        raise ValueError("VTU restart requires a separate output directory.")
os.makedirs(snapshot_dir, exist_ok=True)

save_interval = 0.2
next_save_time = t if USE_VTU_RESTART else 0.0
snapshot_id = 0

cell_types = list(dict.fromkeys(ctype for ctype, _ in cell_records))

output_cells = []
cell_ids = []

for ctype in cell_types:
    ids = np.array([i for i, (ct, _) in enumerate(cell_records) if ct == ctype])
    output_cells.append((ctype, np.asarray([cell_records[i][1] for i in ids])))
    cell_ids.append(ids)

if restartData is not None:
    t = float(restartData["t"])
    i = int(restartData["i"])
    An_prev = jnp.asarray(restartData["An_prev"])
    dt_prev = float(restartData["dt_prev"])
    dt = jnp.asarray(restartData["dt"])
    retry_cap = jnp.asarray(restartData["retry_cap"])
    snapshot_id = int(restartData["snapshot_id"])
    next_save_time = float(restartData["next_save_time"])
    print(f"Resuming at t*={t:.8f}, step {i}", flush=True)

if INLET_RAMP_TIME > 0.0 and restartData is None and not USE_VTU_RESTART:
    save_snapshot(os.path.join(snapshot_dir, f"flow_{snapshot_id:05d}.vtu"), state)
    snapshot_id += 1
    next_save_time = save_interval

SCAN_CHUNK_SIZE = 16

from src.output.output import build_snapshot_callback
(scan_snapshot,) = build_snapshot_callback(
    Gamma_psi, L, PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta, boundarySignature, kMAD,
    meshSignature, np, os, save_snapshot, snapshot_dir)

from src.timeloop.timeloop import build_time_loop
(An, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, state, u, v, w,) = build_time_loop(
    An_prev, DYNAMIC_LOOP, FIXED_DT, FIXED_STEPS, INLET_RAMP_TIME, L, Ncells, REPORT_INTERVAL, SCAN_CHUNK_SIZE, STEADY_ONLY,
    USE_GAP_RATIO_REJECTION, USE_STEADY_INITIALISATION, USE_VTU_RESTART, accept_or_reject, adaptive_dt, cfl_hist, divmax_hist, dt, dt_hist,
    dt_max, dt_prev, eps, face_to_cell_sum, fixed_run, i, jax, jnp, next_save_time, operators, pmax_hist, retry_cap, save_interval,
    scan_snapshot, snapshot_id, state, t, t_end, time, time_hist, timestep, traceA_hist, umax_hist, vmax_hist, wmax_hist)

from src.output.output import build_postprocessing
build_postprocessing(An, F, STEADY_ONLY, STEADY_OUTPUT_FILE, USE_STEADY_INITIALISATION, USE_VTU_RESTART, cell_ids, cell_volumes,
    endpoint_pressure, face_to_cell_sum, jnp, meshio, np, os, output_cells, points, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32,
    psi33, run_t0, snapshot_dir, state, time, u, v, w)

