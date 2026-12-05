import os

flags = os.environ.get("XLA_FLAGS", "")
if "xla_disable_hlo_passes" not in flags:
    os.environ["XLA_FLAGS"] = (flags + " --xla_disable_hlo_passes=constant_folding").strip()
import time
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

#==============================================================================
#Physical parameters
#==============================================================================
Re = 1.0  # coefficient convention for inertia-free steady state if momentum_convection=False; otherwise Re=1.0 is the reference Reynolds number.

#==============================================================================
#Polymer inlet option
#==============================================================================
DEVELOPED_POLYMER_INLET = False  # True uses the developed parabolic-channel inlet tensor.

#==============================================================================
#Elasticity definition
#==============================================================================
DEFINE_DE = False
De = 1.0

DE_LENGTH_RATIO = 1.0    # length_De / length_ref
DE_VELOCITY_RATIO = 1.0  # velocity_De / velocity_ref

Wi = De * DE_LENGTH_RATIO / DE_VELOCITY_RATIO if DEFINE_DE else De

L = 1e8
Sc = 1000.0

#==============================================================================
#Velocity and pressure forcing
#==============================================================================
Uin = 1.0
Vin = 0.0
Win = 0.0
INLET_RAMP_TIME = 0.0
INLET_PROFILE = "parabolic"  # "uniform" or the existing y-parabolic profile.

LID_VELOCITY = (1.0, 0.0, 0.0)
LID_PROFILE = "uniform"  # "uniform" or "smooth".
LID_PROFILE_AXIS = 0     # Coordinate along the wall for the smooth profile.
LID_RAMP_TIME = 0.0
PRESSURE_DRIVEN = False
dpdx = -1.0  # nondimensional imposed streamwise pressure gradient
pressure_drive = jnp.array([-dpdx,0.0,0.0]) if PRESSURE_DRIVEN else jnp.zeros(3)

#==============================================================================
#Mesh and periodicity
#==============================================================================
USE_PERIODIC_BCS = False
PERIODIC_PATCH_A = 'inlet'
PERIODIC_PATCH_B = 'outlet'
R_periodic = np.eye(3)  # translational periodicity
t_periodic = None

MESH_IS_NONDIMENSIONAL = True
REFERENCE_LENGTH = 1.0  # Dimensional characteristic length, in mesh units.
MESH_FILE = 'confined_cylinder_M120.msh'
PSEUDO_2D = True  # x-y single-layer validation ie. pseudo-2D; False retains 3-D reconstruction.

#==============================================================================
#Numerical settings
#==============================================================================
USE_OLIVEIRA = True
USE_IMPLICIT_POLYMER = True
POLYMER_RTOL = 1e-10
POLYMER_ATOL = 1e-12
POLYMER_MAX_PICARD = 12
POLYMER_MAX_NEWTON = 12
RESTART_FILE = '' #if a checkpoint file is specified, the simulation will restart from that checkpoint, else it will start over.

USE_STEADY_INITIALISATION = False
STEADY_ONLY = False
STEADY_TOL = 1e-6
STEADY_MAX_ITER = 300
STEADY_REPORT_INTERVAL = 1
STEADY_LINEAR_TOL = 1e-6  # Target for every steady Newton correction.
STEADY_KRYLOV_RESTART = 80
STEADY_OUTPUT_FILE = 'Oliveira_ConfinedCylinder_viscoelastic.vtu'
USE_MOMENTUM_CONVECTION = False  # True includes inertia; False gives creeping flow.

#==============================================================================
#Backpropagation and fixed-step trajectories
#==============================================================================
ENABLE_BACKPROP = True
DYNAMIC_LOOP = True
FIXED_DT = 1e-3
FIXED_STEPS = 10

#==============================================================================
#Timestep controls
#==============================================================================
USE_CFL_DT = True
USE_ELASTIC_CFL = True  # Include polymer elastic speeds in the CFL limit.
USE_FENE_DT = True
USE_EXTENSIBILITY_DT = True  # dt_L proposal; rejection switch is independent.
USE_LAMBDA_DT = True  # existing eigenvalue-growth rejection limit.
USE_GAP_RATIO_REJECTION = False  # separate A1/A2 gap-consumption retry switch.

#==============================================================================
#Advection scheme
#==============================================================================
USE_CUBISTA = True
USE_SOU = False
USE_MUSCL = False
USE_UPWIND = False

if sum((USE_CUBISTA, USE_SOU, USE_MUSCL, USE_UPWIND)) != 1:
    raise ValueError("Select exactly one advection scheme.")

USE_VENKATAKRISHNAN_LIMITER = False

#==============================================================================
#Diagnostics
#==============================================================================
REPORT_INTERVAL = 20  # Positive integer; 1 prints every accepted timestep.

#==============================================================================
#Viscosity and optional diffusion
#==============================================================================
mus = 0.23 #solvent viscosity
mup = 0.07 #polymer viscosity
beta = mus/(mus + mup) 

ENABLE_DIFFUSION = False
Gamma_psi = 0.0
kMAD = beta / (Re * Sc) if ENABLE_DIFFUSION else 0.0
parameters = jnp.asarray([Wi, L, Re, mus, mup, Sc], dtype=jnp.float64)
DEFAULT_PARAMETERS = parameters


#==============================================================================
#Linear solve controls
#==============================================================================
CORRECTION_RTOL = 1e-8
CORRECTION_MAX_BATCHES = 60

USE_DIRECT_PRESSURE_RECOVERY = True

#==============================================================================
#Run time
#==============================================================================
t_end = 30.0
dt = jnp.asarray(5e-4)

dt_max = 5e-1
dt_min = 7.5e-4
dt_pseudo = 1e-1
dt_fene_pseudo = 5e-3

CFL_max = 1.2 #set max CFL number for timestep control
lambda_growth_max = 2.0 #set max eigenvalue growth for timestep control. Serves as reference for timestep rejection

eps = 1e-8
gamma = 1.0 - 1.0/jnp.sqrt(2.0) #ARS 222 Coefficient

delta = 1.0 - 1.0/(2.0*gamma) #ARS 222 Coefficient

theta = 1.0/3.0 #MUSCL blending parameter
coupling_tol = 1e-6
max_inner = 1

#==============================================================================
#Mesh processing
#==============================================================================
from mesh import build_mesh

(
    mesh, field_data, points, CELL_FACES, cell_records,
    mesh_face_parts, polygon_geometry, poly_cell_geometry, Ncells, cell_centroids,
    cell_volumes, face_entries, owners, neighbours, face_centroids,
    face_areas, face_covariance, Sf, face_second_moment, Nfaces,
    inlet_faces, outlet_faces, wall_faces, cylinder_faces, slip_faces,
    lid_faces, symmetry_faces, face_physical_ids, normals_oriented_unit, build_periodic_connectivity,
    periodic_faces, periodic_partner, periodic_R, periodic_t, periodic_shift,
    N_safe, is_internal, is_connected, periodic_master, active_faces,
    topological_connected, cell_faces, cell_face_sign, cell_face_count, plane_tol,
    pseudo_2d_faces, limiter_volumes,
) = build_mesh(
    MESH_FILE, MESH_IS_NONDIMENSIONAL, PERIODIC_PATCH_A, PERIODIC_PATCH_B,
    PRESSURE_DRIVEN, PSEUDO_2D, REFERENCE_LENGTH, R_periodic,
    USE_PERIODIC_BCS, Win, t_periodic,
)

#==============================================================================
#Boundary definitions
#==============================================================================
from boundary import build_boundaries

(
    slip_faces, symmetry_faces, noslip_faces, inlet_open,
    outlet_open, slip_bc, symmetry_bc, velocity_inlet,
    pressure_openings, impermeable_bc, tilted_faces, coupled_boundary,
    slip_normal_components, symmetry_normal_components, velocity_dirichlet_faces, velocity_neumann_faces,
    pressure_dirichlet_faces, pressure_neumann_faces, pressure_has_nullspace, p_bc,
    psi_dirichlet_faces, psi_neumann_faces, tau_dirichlet_faces, tau_neumann_faces,
    boundary_faces, centre_y, H1, inlet_profile,
    tensor_symmetry_odd, inlet_velocity, lid_profile, velocity_bcs,
    u_bc, v_bc, w_bc, shear_inlet,
    A_bc, psi_bc,
) = build_boundaries(
    INLET_RAMP_TIME, Nfaces, PRESSURE_DRIVEN, Uin,
    Vin, Wi, Win, cylinder_faces,
    face_centroids, face_entries, inlet_faces, is_connected,
    lid_faces, normals_oriented_unit, outlet_faces, periodic_faces,
    points, slip_faces, symmetry_faces, wall_faces,
    DEVELOPED_POLYMER_INLET=DEVELOPED_POLYMER_INLET, INLET_PROFILE=INLET_PROFILE,
    LID_VELOCITY=LID_VELOCITY, LID_PROFILE=LID_PROFILE, LID_PROFILE_AXIS=LID_PROFILE_AXIS,
    LID_RAMP_TIME=LID_RAMP_TIME,
)

#==============================================================================
#Face geometry
#==============================================================================
xN = cell_centroids[N_safe]
xN_periodic = jnp.einsum("fij,fj->fi", periodic_R, xN) + periodic_t
xN = jnp.where(periodic_faces[:,None], xN_periodic, xN)
d_owner = jnp.linalg.norm(face_centroids - cell_centroids[owners], axis=1)
d_neigh = jnp.where(is_connected, jnp.linalg.norm(face_centroids - xN, axis=1), 1.0)
interp_weight = d_neigh/(d_owner + d_neigh)
d = jnp.where(is_connected[:,None], xN - cell_centroids[owners], face_centroids - cell_centroids[owners])
d_dot_Sf = jnp.sum(d*Sf, axis=1)
alpha = jnp.sum(Sf*Sf, axis=1)/(d_dot_Sf + 1e-30)
k = Sf - alpha[:,None]*d
weight = 1.0/(jnp.linalg.norm(d, axis=1) + 1e-12)

d_cell_pseudo = jnp.full_like(cell_volumes, dt_pseudo)
d_face_pseudo = jnp.full_like(alpha, dt_pseudo)
g_pseudo = dt_pseudo*alpha
boundary_cells = jnp.unique(owners[~is_connected])
interior_cells = jnp.ones(Ncells, dtype=bool).at[boundary_cells].set(False)

is_connected = jnp.asarray(is_connected)
owners = jnp.asarray(owners)
neighbours = jnp.asarray(neighbours)
cell_centroids = jnp.asarray(cell_centroids)
face_centroids = jnp.asarray(face_centroids)
cell_degree = jnp.zeros(Ncells, dtype=jnp.float64)
cell_degree = cell_degree.at[owners].add(topological_connected.astype(jnp.float64))
cell_degree = cell_degree.at[N_safe].add(topological_connected.astype(jnp.float64))
cell_degree = jnp.maximum(cell_degree, 1.0)

#==============================================================================
#Shared face operations
#==============================================================================
from runtime import build_face_sum, build_runtime, vector_face_mask

face_to_cell_sum = build_face_sum(cell_face_sign, cell_faces)

face_data = (owners, N_safe, d, weight, is_internal, outlet_faces, normals_oriented_unit)
face_ids = jnp.arange(len(owners))

dummy = jnp.zeros(Ncells)

gradient_face_data = (owners, neighbours, N_safe, d, weight, is_internal)

div_face_data = (owners, neighbours, N_safe, is_internal)

lap_face_data = (owners, neighbours, N_safe, is_internal, alpha, k)

boundary_mask = (~is_connected).astype(jnp.float64)

A_inv_pressure = None
A_inv_velocity = None
zero_faces = jnp.zeros_like(is_internal)
A_inv_internal = None
A_inv_psi = None
A_inv_tau = None

#==============================================================================
#Quadratic reconstruction setup
#==============================================================================
from wls import build_wls

(
    connected_faces, cell_lengths, cell_neighbours, cell_boundary_faces, stencils,
    stencil_offsets, stencil_cells, sample_weights, boundary_face_ids, quadratic_factor,
    boundary_basis, boundary_normal_basis, q_ids, q_ai, q_bf,
    q_h, q_rO, q_rN, q_pressure, q_velocity,
    q_polymer, q_internal, q_tau,
) = build_wls(
    N_safe, PSEUDO_2D, Sf, USE_PERIODIC_BCS,
    cell_centroids, cell_volumes, face_areas, face_centroids,
    face_entries, face_physical_ids, face_second_moment, is_connected,
    owners, periodic_shift, periodic_t, pressure_dirichlet_faces,
    pressure_neumann_faces, pseudo_2d_faces, psi_dirichlet_faces, psi_neumann_faces,
    tau_dirichlet_faces, tau_neumann_faces, velocity_dirichlet_faces, velocity_neumann_faces,
    xN, zero_faces,
)

import pyamg
from jax.experimental.sparse import BCSR

#==============================================================================
#Sparse operator assembly
#==============================================================================
from operators import build_operators

(
    setup_t0, owner_ids, neighbour_ids, topology_np,
    divergence_cpu, volume_matrix, velocity_bc_values, velocity_operators_cpu,
    current_operator, velocity_boundary_cpu, mass_face_cpu, mass_face_bc_cpu,
    coefficient_face_cpu, initial_U_cpu, polymer_operator_cpu, pressure_operator_cpu,
    pressure_gradient_cpu, pressure_gradient_bc_cpu, pressure_face_bc_cpu, pressure_poisson_cpu,
    pressure_fit, pressure_lift, pressure_weights, pressure_boundary,
) = build_operators(
    INLET_RAMP_TIME, N_safe, Ncells, Nfaces,
    PSEUDO_2D, Sf, USE_PERIODIC_BCS, active_faces,
    alpha, boundary_basis, boundary_normal_basis, cell_boundary_faces,
    cell_volumes, coupled_boundary, d, face_areas,
    face_entries, face_physical_ids, face_second_moment, impermeable_bc,
    interp_weight, is_connected, k, normals_oriented_unit,
    owners, periodic_faces, periodic_master, periodic_partner,
    plane_tol, pressure_dirichlet_faces, pressure_has_nullspace, pseudo_2d_faces,
    psi_dirichlet_faces, psi_neumann_faces, q_ai, q_bf,
    q_h, q_ids, q_internal, q_polymer,
    q_pressure, q_rN, q_rO, q_velocity,
    quadratic_factor, slip_faces, symmetry_faces, tilted_faces,
    topological_connected, u_bc, v_bc, velocity_dirichlet_faces,
    velocity_neumann_faces, w_bc, zero_faces,
)

#==============================================================================
#AMG and preconditioner setup
#==============================================================================
from preconditioners import build_preconditioners

(
    device_csr, velocity_operators_gpu, current_operator, same_velocity_operator,
    velocity_boundary, polymer_operator_gpu, mass_face_matrices, coefficient_face_matrices,
    mass_face_transpose, mass_face_boundary, pressure_face_matrix, pressure_poisson_matrix,
    face_divergence, velocity_divergence_matrices, pressure_gradient_matrices, pressure_gradient_boundary,
    pressure_left_modes, pressure_modes, pressure_gauge_rows, divergence_transpose,
    interpolation_transpose, orthogonal_matrix, transfer_amg, prolongation_cpu,
    restriction_cpu, amg_prolongation, amg_restriction, pressure_levels_cpu,
    pressure_levels_gpu, pressure_level_diagonals, pressure_level_damping, pressure_coarse_inverse,
    viscous_hierarchies, mass_levels, stiffness_levels, same_viscous_hierarchy,
    direct_pressure_solve, cell_pressure_amg,
) = build_preconditioners(
    Ncells, USE_DIRECT_PRESSURE_RECOVERY, USE_OLIVEIRA, alpha,
    beta, cell_volumes, coefficient_face_cpu, coupled_boundary,
    divergence_cpu, mass_face_bc_cpu, mass_face_cpu, neighbour_ids,
    owner_ids, polymer_operator_cpu, pressure_dirichlet_faces, pressure_gradient_bc_cpu,
    pressure_gradient_cpu, pressure_has_nullspace, pressure_operator_cpu, pressure_poisson_cpu,
    topology_np, velocity_boundary_cpu, velocity_operators_cpu, volume_matrix,
)

del (coefficient_face_cpu, mass_face_bc_cpu, mass_face_cpu, pressure_gradient_bc_cpu, pressure_gradient_cpu, velocity_boundary_cpu)

print(f'Quadratic sparse operators and {len(amg_prolongation)+1}-level AMG ready: ' f'{time.perf_counter()-setup_t0:.2f} s', flush=True)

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
    'sample_weights',
    'stencil_cells',
    'boundary_face_ids',
    'cell_lengths',
    'pressure_fit',
    'pressure_lift',
    'cell_neighbours',
    'stencils',
    'stencil_offsets',
):
    globals().pop(temporary_name, None)
gc.collect()

from functools import wraps

#==============================================================================
#Shared operator data
#==============================================================================
row_scale = cell_volumes**(-2.0/3.0)
operators = {
    name: globals()[name]
    for name in [
        'N_safe',
        'Sf',
        'pressure_poisson_matrix',
        'velocity_bc_values',
        'velocity_divergence_matrices',
        'face_divergence',
        'pressure_face_matrix',
        'amg_prolongation',
        'amg_restriction',
        'viscous_hierarchies',
        'pressure_coarse_inverse',
        'pressure_level_damping',
        'pressure_level_diagonals',
        'pressure_levels_gpu',
        'polymer_operator_gpu',
        'pressure_boundary',
        'pressure_weights',
        'row_scale',
        'velocity_operators_gpu',
        'alpha',
        'cell_volumes',
        'interp_weight',
        'is_connected',
        'k',
        'owners',
        'pressure_dirichlet_faces',
        'q_ids',
        'q_rN',
        'q_rO',
        'slip_faces',
        'symmetry_faces'
    ]
}
operators.update(
    {
        name: globals()[name]
        for name in [
            'A_inv_velocity',
            'A_inv_psi',
            'velocity_dirichlet_faces',
            'velocity_neumann_faces',
            'psi_dirichlet_faces',
            'psi_neumann_faces',
            'inlet_faces',
            'u_bc',
            'v_bc',
            'w_bc',
            'cell_face_sign',
            'cell_faces'
        ]
    }
)
operators.update(periodic_faces=periodic_faces, active_faces=active_faces)
operators.update(pseudo_2d_faces=pseudo_2d_faces, limiter_volumes=limiter_volumes)
operators.update(pressure_gradient_matrices=pressure_gradient_matrices, pressure_gradient_boundary=pressure_gradient_boundary,
    divergence_transpose=divergence_transpose, interpolation_transpose=interpolation_transpose, cell_pressure_amg=cell_pressure_amg,
    mass_face_matrices=mass_face_matrices, mass_face_transpose=mass_face_transpose, mass_face_boundary=mass_face_boundary,
    coefficient_face_matrices=coefficient_face_matrices)
operators.update(pressure_modes=pressure_modes, pressure_gauge_rows=pressure_gauge_rows)
operators.update(psi_bc=psi_bc, A_bc=A_bc, velocity_boundary=velocity_boundary, normals_oriented_unit=normals_oriented_unit,
    symmetry_rows=jnp.asarray(np.flatnonzero(np.asarray(symmetry_faces))), symmetry_normals=normals_oriented_unit[symmetry_faces])
operators.update(inlet_profile=inlet_profile, tensor_symmetry_odd=tensor_symmetry_odd)

operators.update(pressure_left_modes=pressure_left_modes)
operators.update(face_covariance=jnp.asarray(face_covariance), q_internal=q_internal, q_velocity=q_velocity, q_polymer=q_polymer,
    cell_centroids=cell_centroids, face_centroids=face_centroids, xN=xN, normals_oriented_unit=normals_oriented_unit,
    face_areas=face_areas, impermeable_bc=impermeable_bc)
operators.update(p_bc=p_bc, pressure_face_boundary=device_csr(pressure_face_bc_cpu), q_pressure=q_pressure, q_ai=q_ai, q_ids=q_ids,
    q_bf=q_bf, q_h=q_h)
operators.update(lid_faces=lid_faces, lid_profile=lid_profile)
operators.update(parameters=parameters, reference_Re=Re)

(
    mesh_jit, velocity_boundary_value, velocity_face_values,
    tensor_boundary, normalise_pressure, pressure_gradient,
) = build_runtime(Nfaces, coupled_boundary, operators)

#==============================================================================
#Runtime reconstruction
#==============================================================================
from gradients import build_gradients

quadratic_wls_coefficients, gradient = build_gradients(
    Ncells, Nfaces, PSEUDO_2D, coupled_boundary,
    mesh_jit, pressure_gradient, same_velocity_operator, velocity_boundary_value,
)

#==============================================================================
#Advection
#==============================================================================
from advection import build_advection

(
    neighbour_bounds, venkatakrishnan_limiter, divergence_SOU,
    divergence_muscl, divergence_cubista, divergence_upwind,
    divergence_advection,
) = build_advection(
    Nfaces, PSEUDO_2D, USE_CUBISTA, USE_MUSCL,
    USE_SOU, USE_UPWIND, USE_VENKATAKRISHNAN_LIMITER, coupled_boundary,
    face_to_cell_sum, gradient, mesh_jit, quadratic_wls_coefficients,
    same_velocity_operator, theta, vector_face_mask, velocity_face_values,
)

#==============================================================================
#Diffusion
#==============================================================================
from laplacian import build_laplacian

(
    laplacian_momentum_quadratic, laplacian_quadratic, laplacian_A,
) = build_laplacian(
    A_bc, Ncells, Nfaces, coupled_boundary,
    face_to_cell_sum, mesh_jit, psi_dirichlet_faces, psi_neumann_faces,
    q_polymer, quadratic_wls_coefficients, same_velocity_operator, tensor_boundary,
    velocity_boundary_value,
)

#==============================================================================
#Polymer equations
#==============================================================================
from polymer import build_polymer

(
    matrix_exp_3x3, MAD_diffusion, implicit_log_relaxation,
    log_stretch_pair, fene_stage1, fene_stage2,
    tau_stress, div_tau, polymerMatrix,
    polymerVector, polymerValues, polymerStretch,
    polymerReaction, polymerJacobian, polymerAdvection,
    polymerRhs, implicitPolymer,
) = build_polymer(
    A_bc, A_inv_psi, L, Ncells,
    Nfaces, POLYMER_ATOL, POLYMER_MAX_NEWTON, POLYMER_MAX_PICARD,
    POLYMER_RTOL, PSEUDO_2D, Wi, coupled_boundary,
    delta, divergence_advection, eps, gamma,
    gradient, kMAD, laplacian_A, mesh_jit,
    operators, psi_dirichlet_faces, psi_neumann_faces, tensor_boundary,
    ENABLE_BACKPROP=ENABLE_BACKPROP, ENABLE_DIFFUSION=ENABLE_DIFFUSION, DEFAULT_PARAMETERS=DEFAULT_PARAMETERS, laplacian_quadratic=laplacian_quadratic,
)

from output import build_restart, build_output

from steady import steady_csr, build_steady

#==============================================================================
#Momentum and pressure
#==============================================================================
from momentum import build_momentum

(
    face_solve, face_drag, pack_state,
    unpack_state, velocity_flux_linear, divergence_velocity_flux,
    viscous_vcycle, helmholtz_preconditioner, poisson_krylov,
    predictor_krylov, correction_operator, correction_preconditioner,
    correction_batch, cell_pressure_solve, recover_pressure,
    endpoint_pressure, lhs_operator_ars, momentum_predictor,
    momentum_stage, amg_vcycle, pressure_amg_preconditioner,
    pressure_poisson, poisson_solve, reconstruct_F,
    coupled_pressure_correction, buildFaceMomentum, faceAverage,
    faceBoundary, facePressure, faceWeighted,
    steadyFace, prepareState, faceStageVelocity,
    faceStageChange, faceCorrection, faceCorrectionBatch,
    solveFaceStage, momentum_viscosity, explicitMomentum,
    faceRhs, compactPressure, recoverFacePressure,
) = build_momentum(
    CORRECTION_MAX_BATCHES, CORRECTION_RTOL, INLET_RAMP_TIME, L,
    Ncells, Nfaces, PRESSURE_DRIVEN, Re,
    USE_DIRECT_PRESSURE_RECOVERY, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Uin,
    Vin, Wi, Win, beta,
    coupled_boundary, delta, direct_pressure_solve, div_tau,
    divergence_advection, fene_stage1, fene_stage2, gamma,
    inlet_velocity, laplacian_momentum_quadratic, mesh_jit, normalise_pressure,
    operators, pressure_drive, pressure_gradient, same_viscous_hierarchy,
    steady_csr, tau_stress, velocity_bcs, velocity_boundary_value,
    ENABLE_BACKPROP=ENABLE_BACKPROP, ENABLE_DIFFUSION=ENABLE_DIFFUSION,
)

#==============================================================================
#ARS222 and adaptive stepping
#==============================================================================
from timestepper import build_timestepper

(
    timestep, adaptive_dt, accept_or_reject,
    advanceStages, fixed_run,
) = build_timestepper(
    CFL_max, L, Ncells, PSEUDO_2D,
    Re, USE_CFL_DT, USE_ELASTIC_CFL, USE_EXTENSIBILITY_DT,
    USE_FENE_DT, USE_GAP_RATIO_REJECTION, USE_IMPLICIT_POLYMER, USE_LAMBDA_DT,
    USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    coupled_pressure_correction, delta, dt_max, eps,
    explicitMomentum, faceAverage, faceRhs, fene_stage1,
    fene_stage2, gamma, implicitPolymer, lambda_growth_max,
    mesh_jit, momentum_predictor, momentum_stage, momentum_viscosity,
    normalise_pressure, operators, polymerMatrix, polymerValues,
    polymerVector, pressure_gradient, recoverFacePressure, recover_pressure,
    solveFaceStage, tau_stress, velocity_bcs,
    ENABLE_DIFFUSION=ENABLE_DIFFUSION,
)

(
    steady_operators, steadyPreconditioner, steady_preconditioner,
    buildSteadyMatrix, initialise_steady, build_coupled_steady_flux,
    buildSteadyFlux,
) = build_steady(
    L, Ncells, Nfaces, PSEUDO_2D,
    Re, STEADY_KRYLOV_RESTART, STEADY_LINEAR_TOL, STEADY_REPORT_INTERVAL,
    USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    coupled_boundary, device_csr, div_tau, divergence_advection,
    fene_stage1, gradient, laplacian_momentum_quadratic, log_stretch_pair,
    matrix_exp_3x3, normalise_pressure, operators, pressure_drive,
    pressure_gradient, reconstruct_F, steadyFace, tau_stress,
)

if USE_OLIVEIRA:
    operators.update(buildFaceMomentum(operators))

#==============================================================================
#Checkpoint signatures
#==============================================================================
import hashlib

meshSignature = hashlib.sha256(np.asarray(points).tobytes() + np.asarray(cell_centroids).tobytes()).hexdigest()
boundaryHash = hashlib.sha256()
for name in (
    'velocity_dirichlet_faces',
    'velocity_neumann_faces',
    'pressure_dirichlet_faces',
    'velocity_bc_values',
    'p_bc',
    'psi_bc',
    'Sf',
    'owners',
    'N_safe',
):
    boundaryHash.update(np.asarray(operators[name]).tobytes())
boundaryHash.update(np.asarray([Uin,Vin,Win,INLET_RAMP_TIME,PRESSURE_DRIVEN,USE_PERIODIC_BCS]).tobytes())
boundaryHash.update(np.asarray(pressure_drive).tobytes())
if bool(jnp.any(lid_faces)):
    boundaryHash.update(np.asarray([*LID_VELOCITY, LID_RAMP_TIME, LID_PROFILE_AXIS]).tobytes())
    boundaryHash.update(LID_PROFILE.encode())
if bool(jnp.any(inlet_open)) and INLET_PROFILE != "parabolic":
    boundaryHash.update(INLET_PROFILE.encode())
boundaryHash.update(b"face-centroid velocity flux v1")
boundaryHash.update(b"overdetermined quadratic WLS v1")
legacyBoundarySignature = boundaryHash.hexdigest()
boundaryHash.update(b"quadratic face-average reconstruction v1")
boundarySignature = boundaryHash.hexdigest()
#==============================================================================
#Restart compatibility
#==============================================================================
restartState = build_restart(
    Gamma_psi, L, Ncells, Nfaces,
    PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER,
    USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    boundarySignature, kMAD, legacyBoundarySignature, meshSignature,
)

restartData = None

#==============================================================================
#Initial state
#==============================================================================
u = jnp.zeros(Ncells)
v = jnp.zeros(Ncells)
w = jnp.zeros(Ncells)
p = jnp.zeros(Ncells)

An = jnp.tile(jnp.eye(3)[None,:,:], (Ncells, 1, 1))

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

Psi = jnp.stack([psi11,psi12,psi13,psi21,psi22,psi23,psi31,psi32,psi33], axis=1).reshape(Ncells, 3, 3)

An = jax.vmap(matrix_exp_3x3)(Psi)

eigvals_A, R_A = jnp.linalg.eigh(An)
tau_n = tau_stress(An, L, 0)

u = jnp.zeros(Ncells, dtype=jnp.float64)
v = jnp.zeros(Ncells, dtype=jnp.float64)
w = jnp.zeros(Ncells, dtype=jnp.float64)
p = jnp.zeros(Ncells, dtype=jnp.float64)

F = reconstruct_F(u, v, w)

if INLET_RAMP_TIME <= 0.0:
    u, v, w = jnp.asarray(initial_U_cpu).T
    F = reconstruct_F(u, v, w)
del initial_U_cpu

#==============================================================================
#State storage
#==============================================================================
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
#==============================================================================
#Initialisation or restart
#==============================================================================
state = prepareState(state)
if RESTART_FILE:
    state, restartData = restartState(RESTART_FILE, state)
if USE_STEADY_INITIALISATION and not RESTART_FILE:
    state = initialise_steady(state, tol=STEADY_TOL, maxiter=STEADY_MAX_ITER)

#==============================================================================
#Output cell blocks
#==============================================================================
cell_types = list(dict.fromkeys(ctype for ctype, _ in cell_records))

output_cells = []
cell_ids = []

for ctype in cell_types:
    ids = np.array([i for i,(ct, _) in enumerate(cell_records) if ct == ctype])
    output_cells.append((ctype, np.asarray([cell_records[i][1] for i in ids])))
    cell_ids.append(ids)

#==============================================================================
#Time-loop histories
#==============================================================================
t = 0.0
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

#==============================================================================
#Snapshot scheduling
#==============================================================================
snapshot_dir = "Snapshots_Validation5_Oliveira_De1"
os.makedirs(snapshot_dir, exist_ok=True)

save_interval = 0.5
next_save_time = 0.0
snapshot_id = 0

cell_types = list(dict.fromkeys(ctype for ctype, _ in cell_records))

output_cells = []
cell_ids = []

for ctype in cell_types:
    ids = np.array([i for i,(ct, _) in enumerate(cell_records) if ct == ctype])
    output_cells.append((ctype, np.asarray([cell_records[i][1] for i in ids])))
    cell_ids.append(ids)

if restartData is not None:
    t = float(restartData['t'])
    i = int(restartData['i'])
    An_prev = jnp.asarray(restartData['An_prev'])
    dt_prev = float(restartData['dt_prev'])
    dt = jnp.asarray(restartData['dt'])
    retry_cap = jnp.asarray(restartData['retry_cap'])
    snapshot_id = int(restartData['snapshot_id'])
    next_save_time = float(restartData['next_save_time'])

#==============================================================================
#Output callbacks
#==============================================================================
save_snapshot, scan_snapshot = build_output(
    Gamma_psi, L, PSEUDO_2D, Re,
    Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA,
    Wi, beta, boundarySignature, cell_ids,
    cell_volumes, endpoint_pressure, face_to_cell_sum, kMAD,
    meshSignature, output_cells, points, snapshot_dir,
)

if INLET_RAMP_TIME > 0.0 and restartData is None:
    save_snapshot(os.path.join(snapshot_dir, f"flow_{snapshot_id:05d}.vtu"), state)
    snapshot_id += 1
    next_save_time = save_interval

SCAN_CHUNK_SIZE = 16

#==============================================================================
#Time loop
#==============================================================================
from time_loop import build_time_loop

#==============================================================================
#Run the simulation
#==============================================================================
scan_carry = (
    state,
    jnp.asarray(t, dtype=jnp.float64),
    jnp.asarray(i, dtype=jnp.int32),
    An_prev,
    jnp.asarray(dt_prev, dtype=jnp.float64),
    jnp.asarray(dt, dtype=jnp.float64),
    jnp.asarray(retry_cap, dtype=jnp.float64),
    jnp.asarray(next_save_time, dtype=jnp.float64),
    jnp.asarray(snapshot_id, dtype=jnp.int32),
    jnp.asarray(False),
)
if not (USE_STEADY_INITIALISATION and STEADY_ONLY):
    report_time = time.perf_counter()
    report_step = int(i) - 1
    (scan_record_history, scan_active, scan_attempt, scan_run) = build_time_loop(
        INLET_RAMP_TIME, L, Ncells, REPORT_INTERVAL,
        SCAN_CHUNK_SIZE, USE_GAP_RATIO_REJECTION, accept_or_reject, adaptive_dt,
        cfl_hist, divmax_hist, dt_hist, dt_max,
        eps, face_to_cell_sum, pmax_hist, report_step,
        report_time, save_interval, scan_snapshot, t_end,
        time_hist, timestep, traceA_hist, umax_hist,
        vmax_hist, wmax_hist,
    )
    if DYNAMIC_LOOP:
        scan_carry = scan_run(scan_carry, operators)
    else:
        state, fixed_diagnostics = fixed_run(state, jnp.asarray(FIXED_DT), FIXED_STEPS, mesh_data=operators)
        scan_carry = (state, scan_carry[1] + FIXED_STEPS*FIXED_DT, scan_carry[2] + FIXED_STEPS,
            scan_carry[3], jnp.asarray(FIXED_DT), jnp.asarray(FIXED_DT), scan_carry[6], scan_carry[7], scan_carry[8], scan_carry[9])
jax.block_until_ready(scan_carry)
jax.effects_barrier()  # Finish snapshots, logs and history before final output.
state, t, i, An_prev, dt_prev, dt, retry_cap, next_save_time, snapshot_id, scan_stopped = scan_carry
u, v, w, p, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A = state[:18]

print(f"Total runtime = {time.time()-run_t0:.1f}s")

#==============================================================================
#Final output
#==============================================================================
p = endpoint_pressure(state)
u = np.asarray(u)
v = np.asarray(v)
w = np.asarray(w)
p = np.asarray(p)

psi11 = np.asarray(psi11)
psi12 = np.asarray(psi12)
psi13 = np.asarray(psi13)
psi21 = np.asarray(psi21)
psi22 = np.asarray(psi22)
psi23 = np.asarray(psi23)
psi31 = np.asarray(psi31)
psi32 = np.asarray(psi32)
psi33 = np.asarray(psi33)

div = np.asarray(face_to_cell_sum(F)/cell_volumes)

traceA = np.asarray(jnp.trace(An, axis1=1, axis2=2))

velocity = np.column_stack((u, v, w))
velocity_mag = np.linalg.norm(velocity, axis=1)

fields = {
    "velocity": np.asarray(velocity),
    "velocity_magnitude": np.asarray(velocity_mag),
    "pressure": np.asarray(p),
    "divergence": np.asarray(div),
    "A11": np.asarray(An[:,0,0]),
    "A12": np.asarray(An[:,0,1]),
    "A13": np.asarray(An[:,0,2]),
    "A21": np.asarray(An[:,1,0]),
    "A22": np.asarray(An[:,1,1]),
    "A23": np.asarray(An[:,1,2]),
    "A31": np.asarray(An[:,2,0]),
    "A32": np.asarray(An[:,2,1]),
    "A33": np.asarray(An[:,2,2]),
    "A": np.asarray(An),
    "traceA": np.asarray(traceA),
    "psi11": np.asarray(psi11),
    "psi12": np.asarray(psi12),
    "psi13": np.asarray(psi13),
    "psi21": np.asarray(psi21),
    "psi22": np.asarray(psi22),
    "psi23": np.asarray(psi23),
    "psi31": np.asarray(psi31),
    "psi32": np.asarray(psi32),
    "psi33": np.asarray(psi33)
}

output_cell_data = {name: [data[ids] for ids in cell_ids] for name, data in fields.items()}

output_mesh = meshio.Mesh(points=np.asarray(points), cells=output_cells, cell_data=output_cell_data)

output_file = STEADY_OUTPUT_FILE if USE_STEADY_INITIALISATION and STEADY_ONLY else 'Oliveira_ConfinedCylinder_De_1.vtu'
meshio.write(output_file, output_mesh)

print(f'Saved {output_file}')
