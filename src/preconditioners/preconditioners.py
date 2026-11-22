"""Sparse device transfer and pressure/velocity preconditioner setup."""
import numpy as np
import jax.numpy as jnp
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pyamg
from jax.experimental.sparse import BCSR

def build_preconditioners(
    Ncells, USE_DIRECT_PRESSURE_RECOVERY, USE_OLIVEIRA, alpha,
    beta, cell_volumes, coefficient_face_cpu, coupled_boundary,
    divergence_cpu, mass_face_bc_cpu, mass_face_cpu, neighbour_ids,
    owner_ids, polymer_operator_cpu, pressure_dirichlet_faces, pressure_gradient_bc_cpu,
    pressure_gradient_cpu, pressure_has_nullspace, pressure_operator_cpu, pressure_poisson_cpu,
    topology_np, velocity_boundary_cpu, velocity_operators_cpu, volume_matrix,
):
    def device_csr(a):
        a = a.tocsr()
        a.sum_duplicates()
        a.sort_indices()
        a.eliminate_zeros()
        return BCSR.from_scipy_sparse(a)

    def transfer_operator(op):
        return {key: (tuple(device_csr(a) for a in value) if isinstance(value,list)
                       else device_csr(value)) for key,value in op.items() if key not in ('J','JB') and not key.startswith('C')}

    #===========================================================================================================================================================
    #Device copies of velocity, polymer and pressure operators
    #Reuse the same matrix object when velocity components have identical boundary conditions.
    #===========================================================================================================================================================
    velocity_operators_gpu = []
    for component_id, current_operator in enumerate(velocity_operators_cpu):
        matching_operator = next((i for i in range(component_id) if current_operator is velocity_operators_cpu[i]), None)
        velocity_operators_gpu.append(
            velocity_operators_gpu[matching_operator] if matching_operator is not None else transfer_operator(current_operator)
        )
    same_velocity_operator = all(op is velocity_operators_gpu[0] for op in velocity_operators_gpu)
    velocity_boundary = {name: device_csr(value) if sp.issparse(value) else value for name, value in velocity_boundary_cpu.items()}
    polymer_operator_gpu = transfer_operator(
        {key: value for key, value in polymer_operator_cpu.items() if key in ('G', 'GB', 'GN', 'E', 'EB', 'EN')}
    )
    mass_face_matrices = tuple(device_csr(a) for a in mass_face_cpu)
    coefficient_face_matrices = tuple(device_csr(a) for a in coefficient_face_cpu)
    mass_face_transpose = tuple(device_csr(a.T) for a in mass_face_cpu)
    mass_face_boundary = tuple(device_csr(a) for a in mass_face_bc_cpu)
    del mass_face_cpu, mass_face_bc_cpu, coefficient_face_cpu
    pressure_face_matrix = device_csr(pressure_operator_cpu['J'])
    pressure_poisson_matrix = device_csr(pressure_poisson_cpu)
    face_divergence = device_csr(divergence_cpu)
    velocity_divergence_matrices = tuple(device_csr(velocity_operators_cpu[j]['C' + str(j)]) for j in range(3))
    pressure_gradient_matrices = tuple(device_csr(g) for g in pressure_gradient_cpu)
    pressure_gradient_boundary = tuple(device_csr(g) for g in pressure_gradient_bc_cpu)
    from scipy.sparse.linalg import lsmr, splu, LinearOperator, onenormest

    #===========================================================================================================================================================
    #Pressure nullspace checks
    #Find pressure components that the gradient cannot determine.
    #Closed domains include an arbitrary constant pressure; the reference removes this freedom.
    #===========================================================================================================================================================
    #Find pressure components that the discrete gradient cannot determine.
    def pressure_nullspace(gradients,volumes,closed):
        ncells = gradients[0].shape[1]
        precision = np.finfo(float).eps
        rank_precision = precision*3*ncells

        if not closed:
            # An invertible row combination proves full column rank. This cheap
            # test avoids a slow smallest-singular-value search on large open meshes.
            # Random directions are used ONLY for the algebraic rank test; they
            # never enter a physical operator or the timestep calculation.
            directions = np.random.default_rng(107).normal(size=(ncells, 3))
            directions /= np.linalg.norm(directions, axis=1)[:,None]
            rank_test = sum(sp.diags(directions[:,j]*np.sqrt(volumes)) @ gradients[j] for j in range(3)).tocsc()
            factor = None
            inverse = None
            try:
                factor = splu(rank_test)
                inverse = LinearOperator((ncells, ncells), matvec=factor.solve, rmatvec=lambda q: factor.solve(q, 'T'), dtype=float)
                condition = sp.linalg.norm(rank_test, 1)*onenormest(inverse)
                if 1.0/condition > rank_precision:
                    return np.zeros((ncells, 0))
            except RuntimeError:
                pass
            del factor, inverse, rank_test, directions

        gradient = sp.vstack(gradients, format='csr')
        gradient_bound = np.sqrt(np.max(np.asarray(abs(gradient).sum(axis=0)))*np.max(np.asarray(abs(gradient).sum(axis=1))))
        rank_tolerance = rank_precision*gradient_bound

        # A zero-start minimum-norm least-squares solve gives G^+ G times each
        # trial vector. Subtracting it leaves only the pressure nullspace.
        # Several independent trials recover repeated modes reliably; no geometric
        # checkerboard shape is assumed. All iterations happen once at setup.
        count = min(6, ncells)
        rng = np.random.default_rng(107)
        while True:
            vectors = []
            for _ in range(count):
                vector = rng.normal(size=ncells)
                for _ in range(2):
                    correction = lsmr(gradient, gradient @ vector, atol=rank_precision, btol=rank_precision, conlim=1.0/rank_precision,
                        maxiter=10000)[0]
                    vector = vector - correction
                vectors.append(vector)
            modes, singular_values, _ = np.linalg.svd(np.column_stack(vectors), full_matrices=False)
            keep = singular_values > np.sqrt(rank_precision)*max(1.0, singular_values[0])
            modes = modes[:,keep]
            if modes.shape[1] < count:
                break
            if count == ncells:
                raise ValueError('Pressure gradient is rank deficient across the mesh.')
            count = min(2*count, ncells)
        if modes.shape[1] == 0:
            if closed:
                raise RuntimeError('Pressure rank calculation missed the constant-pressure nullspace.')
            return np.zeros((ncells, 0))
        if np.max(np.linalg.norm(gradient @ modes, axis=0)) > rank_tolerance:
            raise RuntimeError('Pressure nullspace calculation did not reach numerical-rank precision.')
        return modes

    #===========================================================================================================================================================
    #Pressure reference and continuity compatibility
    #Build the reference rows and the left nullspace used to check solvability.
    #===========================================================================================================================================================
    #Build compatible pressure reference and solvability constraints.
    def build_pressure_reference(gradients,poisson,volumes,closed,divergence=None,return_left=False):
        modes = pressure_nullspace(gradients, volumes, closed)
        left = modes if divergence is None else pressure_nullspace([-sp.diags(1/volumes) @ c.T for c in divergence], volumes, closed)
        if modes.shape[1] != left.shape[1]:
            raise ValueError('Pressure gradient and continuity have incompatible nullity.')
        rows = (poisson.T @ left).T
        rows = np.linalg.solve(rows @ modes, rows) if modes.shape[1] else rows
        result = (modes, rows)
        return result + (left,) if return_left else result

    if USE_OLIVEIRA:
        pressure_modes_cpu = np.ones((Ncells, 1))/np.sqrt(Ncells) if pressure_has_nullspace else np.zeros((Ncells, 0))
        pressure_rows_cpu = pressure_modes_cpu.T
        pressure_left_cpu = pressure_modes_cpu.copy()
    else:
        pressure_modes_cpu, pressure_rows_cpu, pressure_left_cpu = build_pressure_reference(
            pressure_gradient_cpu,
            pressure_poisson_cpu,
            np.asarray(cell_volumes),
            pressure_has_nullspace,
            divergence=[velocity_operators_cpu[j]['C' + str(j)] for j in range(3)],
            return_left=True
        )
    pressure_left_modes = jnp.asarray(pressure_left_cpu)
    pressure_modes = jnp.asarray(pressure_modes_cpu)
    pressure_gauge_rows = jnp.asarray(pressure_rows_cpu)
    print('Pressure nullspace constraints:', pressure_modes_cpu.shape[1], flush=True)
    del pressure_modes_cpu, pressure_rows_cpu, pressure_left_cpu
    # The existing prescribed pressure and correction boundary values are zero.

    divergence_transpose = device_csr(divergence_cpu.T)
    interpolation_transposes = []
    for component_id in range(3):
        matching_operator = next((i for i in range(component_id) if velocity_operators_cpu[component_id] is velocity_operators_cpu[i]), None)
        interpolation_transposes.append(
            interpolation_transposes[matching_operator]
            if matching_operator is not None
            else device_csr(velocity_operators_cpu[component_id]['I'].T)
        )
    interpolation_transpose = tuple(interpolation_transposes)
    del interpolation_transposes

    #===========================================================================================================================================================
    #Pressure AMG setup
    #Build a simple orthogonal matrix to obtain the coarse-grid transfers.
    #Use those transfers with the actual pressure matrix on every level.
    #===========================================================================================================================================================
    orthogonal_coefficients = np.asarray(alpha)
    pressure_dirichlet_mask = np.asarray(pressure_dirichlet_faces)
    interior_owners, interior_neighbours, sample_weights = (
        owner_ids[topology_np],
        neighbour_ids[topology_np],
        orthogonal_coefficients[topology_np],
    )
    boundary_owners, boundary_coefficients = owner_ids[pressure_dirichlet_mask], orthogonal_coefficients[pressure_dirichlet_mask]
    orthogonal_matrix = sp.coo_matrix(
        (
            np.r_[sample_weights,sample_weights,-sample_weights,-sample_weights,boundary_coefficients],
            (
                np.r_[interior_owners,interior_neighbours,interior_owners,interior_neighbours,boundary_owners],
                np.r_[interior_owners,interior_neighbours,interior_neighbours,interior_owners,boundary_owners],
            ),
        ),
        shape=(Ncells, Ncells)
    ).tocsr()
    if pressure_has_nullspace:
        orthogonal_matrix = orthogonal_matrix + sp.coo_matrix(([1.0], ([0], [0])), shape=orthogonal_matrix.shape).tocsr()
    #P transfers coarse corrections to the fine grid; R transfers residuals to the coarse grid.
    transfer_amg = pyamg.ruge_stuben_solver(orthogonal_matrix)
    prolongation_cpu = [lev.P.tocsr() for lev in transfer_amg.levels[:-1]]
    restriction_cpu = [lev.R.tocsr() for lev in transfer_amg.levels[:-1]]
    amg_prolongation = tuple(device_csr(a) for a in prolongation_cpu)
    amg_restriction = tuple(device_csr(a) for a in restriction_cpu)
    pressure_levels_cpu = [pressure_poisson_cpu]
    for prolongation_level, restriction_level in zip(prolongation_cpu, restriction_cpu):
        pressure_levels_cpu.append((restriction_level @ pressure_levels_cpu[-1] @ prolongation_level).tocsr())
    pressure_levels_gpu = tuple(device_csr(a) for a in pressure_levels_cpu)
    pressure_level_diagonals = tuple(jnp.asarray(a.diagonal()) for a in pressure_levels_cpu)
    pressure_level_damping = tuple(
        jnp.asarray(.9/max(float(np.max(np.asarray(abs(a).sum(axis=1)).ravel()/a.diagonal())), 1.)) for a in pressure_levels_cpu
    )
    #Only the small coarsest matrix is inverted densely.
    pressure_coarse_inverse = jnp.asarray(np.linalg.inv(pressure_levels_cpu[-1].toarray()))

    #===========================================================================================================================================================
    #Velocity preconditioner setup
    #Build coarse mass and stiffness matrices for the stage momentum solve.
    #The stiffness includes the existing polymer-viscosity coupling.
    #===========================================================================================================================================================
    viscous_hierarchies = []
    for component_id, current_operator in enumerate(velocity_operators_cpu):
        matching_operator = next((i for i in range(component_id) if current_operator is velocity_operators_cpu[i]), None)
        if matching_operator is not None and not coupled_boundary:
            viscous_hierarchies.append(viscous_hierarchies[matching_operator])
            continue
        mass_levels = [volume_matrix]
        laplacian = current_operator['L'] - (1.0 - beta)*current_operator['K']
        if coupled_boundary:
            laplacian = laplacian + (velocity_boundary_cpu['L'] - (1.0 - beta)*velocity_boundary_cpu['K'])[component_id::3,component_id::3]
        stiffness_levels = [(-volume_matrix @ laplacian).tocsr()]
        for prolongation_level, restriction_level in zip(prolongation_cpu, restriction_cpu):
            mass_levels.append((restriction_level @ mass_levels[-1] @ prolongation_level).tocsr())
            stiffness_levels.append((restriction_level @ stiffness_levels[-1] @ prolongation_level).tocsr())
        viscous_hierarchies.append(
            (
                tuple(device_csr(a) for a in mass_levels),
                tuple(device_csr(a) for a in stiffness_levels),
                tuple(jnp.asarray(a.diagonal()) for a in mass_levels),
                tuple(jnp.asarray(a.diagonal()) for a in stiffness_levels),
                tuple(jnp.asarray(np.asarray(abs(a).sum(axis=1)).ravel()) for a in mass_levels),
                tuple(jnp.asarray(np.asarray(abs(a).sum(axis=1)).ravel()) for a in stiffness_levels),
                jnp.asarray(mass_levels[-1].toarray()),
                jnp.asarray(stiffness_levels[-1].toarray()),
            )
        )
    same_viscous_hierarchy = all(a is viscous_hierarchies[0] for a in viscous_hierarchies)
    del velocity_boundary_cpu

    #===========================================================================================================================================================
    #Optional direct endpoint-pressure solver
    #Cache the sparse LU factorization on first use.
    #The lock prevents simultaneous callbacks from rebuilding or using it at the same time.
    #===========================================================================================================================================================
    import threading

    pressure_lock = threading.Lock()
    pressure_matrix = None
    pressure_factor = None

    #Reuse the sparse pressure factorization for endpoint recovery.
    def direct_pressure_solve(rhs, transpose=False):
        nonlocal pressure_matrix, pressure_factor
        values = np.asarray(rhs)
        with pressure_lock:
            if pressure_factor is None:
                pressure_factor = spla.splu(pressure_matrix)
                pressure_matrix = None
            # Closed/periodic cases retain the same pressure-nullspace constraints.
            count = pressure_factor.shape[0] - values.size
            known = np.pad(values, (0, count)) if count else values
            return pressure_factor.solve(known, trans='T' if transpose else 'N')[:values.size]

    #===========================================================================================================================================================
    #Cell-pressure recovery setup
    #Build the pressure system from the actual divergence and gradient operators.
    #Keep the pressure reference in the coarse or direct solve for closed domains.
    #===========================================================================================================================================================
    #Build the cell-pressure recovery hierarchy and its pressure reference.
    def build_cell_pressure_amg(divergence,volumes,modes,gradients,left_modes):
        matrix = (-sum(c @ g for c, g in zip(divergence, gradients))).tocsr()
        nonlocal pressure_matrix
        if USE_DIRECT_PRESSURE_RECOVERY:
            if modes.shape[1]:
                pressure_matrix = sp.bmat([[matrix,sp.csr_matrix(left_modes)],[sp.csr_matrix(modes.T),None]], format='csc')
            else:
                pressure_matrix = matrix.tocsc()
        near_null = modes if modes.shape[1] else np.ones((len(volumes), 1))
        left_null = left_modes if left_modes.shape[1] else np.ones((len(volumes), 1))
        random_state = np.random.get_state()
        try:
            # Reproducible algebraic setup only; no random perturbation enters flow.
            np.random.seed(107)
            hierarchy = pyamg.smoothed_aggregation_solver(matrix, B=near_null, BH=left_null, symmetry='nonsymmetric', max_coarse=32)
        finally:
            np.random.set_state(random_state)
        levels = hierarchy.levels
        matrices = [level.A.tocsr() for level in levels]
        diagonals = [np.where(a.diagonal() != 0., a.diagonal(), 1.) for a in matrices[:-1]]
        damping = [.9/max(float(np.max(np.asarray(abs(a).sum(axis=1)).ravel()/abs(d))), 1.) for a,d in zip(matrices[:-1], diagonals)]
        coarse = matrices[-1].toarray()
        if modes.shape[1]:
            # Exact known pressure gauges belong in the coarse solve too. A generic
            # pseudoinverse can mistake their roundoff-sized singular values for
            # physical modes and amplify them. Solve the constrained system instead.
            right_coarse = np.linalg.qr(np.asarray(levels[-1].B), mode='reduced')[0]
            left_coarse = np.linalg.qr(np.asarray(levels[-1].BH), mode='reduced')[0]
            count = modes.shape[1]
            augmented = np.block([[coarse,left_coarse],[right_coarse.T,np.zeros((count, count))]])
            coarse_inverse = np.linalg.inv(augmented)[:len(coarse),:len(coarse)]
        else:
            coarse_inverse = np.linalg.inv(coarse)
        result = {
            'amg_prolongation': tuple(device_csr(level.P) for level in levels[:-1]),
            'amg_restriction': tuple(device_csr(level.R) for level in levels[:-1]),
            'pressure_levels_gpu': (None,) + tuple(device_csr(a) for a in matrices[1:]),
            'pressure_level_diagonals': tuple(jnp.asarray(a) for a in diagonals),
            'pressure_level_damping': tuple(jnp.asarray(a) for a in damping),
            'pressure_coarse_inverse': jnp.asarray(coarse_inverse)
        }
        if USE_DIRECT_PRESSURE_RECOVERY:
            print('Endpoint pressure recovery: cached CPU sparse LU (factor on first use).', flush=True)
        else:
            print(f'Endpoint pressure recovery: {len(levels)}-level AMG ready.', flush=True)
        return result

    if USE_OLIVEIRA:
        cell_pressure_amg = {}
    else:
        cell_pressure_amg = build_cell_pressure_amg(
            [velocity_operators_cpu[j]['C' + str(j)] for j in range(3)],
            np.asarray(cell_volumes),
            np.asarray(pressure_modes),
            pressure_gradient_cpu,
            np.asarray(pressure_left_modes)
        )
    del pressure_gradient_cpu, pressure_gradient_bc_cpu

    return (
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
    )
