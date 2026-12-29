# Numerical functions and setup moved from the supplied solver.

def build_amg_hierarchies(Ncells, alpha, beta, coupled_boundary, device_csr, jnp, neighbour_ids, np, owner_ids, pressure_dirichlet_faces,
    pressure_has_nullspace, pressure_poisson_cpu, pyamg, sp, topology_np, velocity_boundary_cpu, velocity_operators_cpu, volume_matrix):
    # ===========================================================================================================================================================
    # Pressure AMG setup
    # Build a simple orthogonal matrix to obtain the coarse-grid transfers.
    # Use those transfers with the actual pressure matrix on every level.
    # ===========================================================================================================================================================
    orthogonal_coefficients = np.asarray(alpha)
    pressure_dirichlet_mask = np.asarray(pressure_dirichlet_faces)
    interior_owners, interior_neighbours, sample_weights = (
        owner_ids[topology_np],
        neighbour_ids[topology_np],
        orthogonal_coefficients[topology_np],
    )
    boundary_owners, boundary_coefficients = (owner_ids[pressure_dirichlet_mask], orthogonal_coefficients[pressure_dirichlet_mask])
    orthogonal_matrix = sp.coo_matrix(
        (
            np.r_[sample_weights, sample_weights, -sample_weights, -sample_weights, boundary_coefficients],
            (
                np.r_[interior_owners, interior_neighbours, interior_owners, interior_neighbours, boundary_owners],
                np.r_[interior_owners, interior_neighbours, interior_neighbours, interior_owners, boundary_owners],
            ),
        ),
        shape=(Ncells, Ncells),
    ).tocsr()
    if pressure_has_nullspace:
        orthogonal_matrix = orthogonal_matrix + sp.coo_matrix(([1.0], ([0], [0])), shape=orthogonal_matrix.shape).tocsr()
    # P transfers coarse corrections to the fine grid; R transfers residuals to the coarse grid.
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
        jnp.asarray(0.9 / max(float(np.max(np.asarray(abs(a).sum(axis=1)).ravel() / a.diagonal())), 1.0)) for a in pressure_levels_cpu
    )
    # Only the small coarsest matrix is inverted densely.
    pressure_coarse_inverse = jnp.asarray(np.linalg.inv(pressure_levels_cpu[-1].toarray()))

    # ===========================================================================================================================================================
    # Velocity preconditioner setup
    # Build coarse mass and stiffness matrices for the stage momentum solve.
    # The stiffness includes the existing polymer-viscosity coupling.
    # ===========================================================================================================================================================
    viscous_hierarchies = []
    for component_id, current_operator in enumerate(velocity_operators_cpu):
        matching_operator = next((i for i in range(component_id) if current_operator is velocity_operators_cpu[i]), None)
        if matching_operator is not None and not coupled_boundary:
            viscous_hierarchies.append(viscous_hierarchies[matching_operator])
            continue
        mass_levels = [volume_matrix]
        laplacian = current_operator["L"] - (1.0 - beta) * current_operator["K"]
        if coupled_boundary:
            laplacian = laplacian + (velocity_boundary_cpu["L"] - (1.0 - beta) * velocity_boundary_cpu["K"])[component_id::3, component_id::3]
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
    return (amg_prolongation, amg_restriction, current_operator, mass_levels, orthogonal_matrix, pressure_coarse_inverse, pressure_level_damping,
            pressure_level_diagonals, pressure_levels_cpu, pressure_levels_gpu, prolongation_cpu, restriction_cpu, same_viscous_hierarchy,
            stiffness_levels, transfer_amg, viscous_hierarchies,)


def build_endpoint_pressure_amg(USE_OLIVEIRA, cell_volumes, device_csr, jnp, np, pressure_gradient_cpu, pressure_left_modes, pressure_modes,
    pyamg, velocity_operators_cpu):
    # ===========================================================================================================================================================
    # Cell-pressure recovery setup
    # Build the pressure system from the actual divergence and gradient operators.
    # Keep the pressure reference in the coarse solve for closed domains.
    # ===========================================================================================================================================================
    # Build the cell-pressure recovery hierarchy and its pressure reference.
    def build_cell_pressure_amg(divergence, volumes, modes, gradients, left_modes):
        """Build the cell-pressure recovery hierarchy and its pressure reference."""
        matrix = (-sum(c @ g for c, g in zip(divergence, gradients))).tocsr()
        near_null = modes if modes.shape[1] else np.ones((len(volumes), 1))
        left_null = left_modes if left_modes.shape[1] else np.ones((len(volumes), 1))
        random_state = np.random.get_state()
        try:
            # Reproducible algebraic setup only; no random perturbation enters flow.
            np.random.seed(107)
            hierarchy = pyamg.smoothed_aggregation_solver(matrix, B=near_null, BH=left_null, symmetry="nonsymmetric", max_coarse=32)
        finally:
            np.random.set_state(random_state)
        levels = hierarchy.levels
        matrices = [level.A.tocsr() for level in levels]
        diagonals = [np.where(a.diagonal() != 0.0, a.diagonal(), 1.0) for a in matrices[:-1]]
        damping = [0.9 / max(float(np.max(np.asarray(abs(a).sum(axis=1)).ravel() / abs(d))), 1.0) for a, d in zip(matrices[:-1], diagonals)]
        coarse = matrices[-1].toarray()
        if modes.shape[1]:
            # Exact known pressure gauges belong in the coarse solve too. A generic
            # pseudoinverse can mistake their roundoff-sized singular values for
            # physical modes and amplify them. Solve the constrained system instead.
            right_coarse = np.linalg.qr(np.asarray(levels[-1].B), mode="reduced")[0]
            left_coarse = np.linalg.qr(np.asarray(levels[-1].BH), mode="reduced")[0]
            count = modes.shape[1]
            augmented = np.block([[coarse, left_coarse], [right_coarse.T, np.zeros((count, count))]])
            coarse_inverse = np.linalg.inv(augmented)[: len(coarse), : len(coarse)]
        else:
            coarse_inverse = np.linalg.inv(coarse)
        result = {
            "amg_prolongation": tuple(device_csr(level.P) for level in levels[:-1]),
            "amg_restriction": tuple(device_csr(level.R) for level in levels[:-1]),
            "pressure_levels_gpu": (None,) + tuple(device_csr(a) for a in matrices[1:]),
            "pressure_level_diagonals": tuple(jnp.asarray(a) for a in diagonals),
            "pressure_level_damping": tuple(jnp.asarray(a) for a in damping),
            "pressure_coarse_inverse": jnp.asarray(coarse_inverse),
        }
        print(f"Endpoint pressure recovery: {len(levels)}-level AMG ready.", flush=True)
        return result


    if USE_OLIVEIRA:
        cell_pressure_amg = {}
    else:
        cell_pressure_amg = build_cell_pressure_amg(
            [velocity_operators_cpu[j]["C" + str(j)] for j in range(3)],
            np.asarray(cell_volumes),
            np.asarray(pressure_modes),
            pressure_gradient_cpu,
            np.asarray(pressure_left_modes),
        )
    return (cell_pressure_amg,)


def build_preconditioners(STOKES_FLOW, jax, jnp, mesh_jit, operators):
    # ===========================================================================================================================================================
    # Velocity multigrid cycle
    # Smooth the fine-level residual, solve its coarse correction, then smooth again.
    # ===========================================================================================================================================================
    # Smooth the residual, apply a coarse correction, then smooth again.
    def viscous_vcycle(level, b, hnu, hierarchy, *, mesh_data=None):
        """Smooth the residual, apply a coarse correction, then smooth again."""
        if mesh_data is None:
            mesh_data = operators
        amg_prolongation = mesh_data["amg_prolongation"]
        amg_restriction = mesh_data["amg_restriction"]
        (mass_matrices, viscous_matrices, mass_diagonals, viscous_diagonals, mass_row_bounds, viscous_row_bounds, coarse_mass_matrix, coarse_viscous_matrix,) = hierarchy
        mass_scale = 0.0 if STOKES_FLOW else 1.0
        hnu = 1.0 if STOKES_FLOW else hnu
        if level == len(amg_prolongation):
            return jnp.linalg.solve(mass_scale * coarse_mass_matrix + hnu * coarse_viscous_matrix, b)
        diagonal = mass_scale * mass_diagonals[level] + hnu * viscous_diagonals[level]
        damping = 0.9 / jnp.maximum(jnp.max((mass_scale * mass_row_bounds[level] + hnu * viscous_row_bounds[level]) / diagonal), 1.0)
        diagonal = diagonal.reshape((-1,) + (1,) * (b.ndim - 1))

        def apply(velocity_estimate):
            return mass_scale * (mass_matrices[level] @ velocity_estimate) + hnu * (viscous_matrices[level] @ velocity_estimate)

        velocity_estimate = damping * b / diagonal
        velocity_estimate = velocity_estimate + amg_prolongation[level] @ viscous_vcycle(
            level + 1, amg_restriction[level] @ (b - apply(velocity_estimate)), hnu, hierarchy, mesh_data=mesh_data
        )
        return velocity_estimate + damping * (b - apply(velocity_estimate)) / diagonal

    def amg_vcycle(level, b, *, mesh_data=None):
        """Apply the pressure multigrid V-cycle: smooth, restrict residual, correct and smooth."""
        if mesh_data is None:
            mesh_data = operators
        amg_prolongation = mesh_data["amg_prolongation"]
        amg_restriction = mesh_data["amg_restriction"]
        pressure_level_diagonals = mesh_data["pressure_level_diagonals"]
        pressure_level_damping = mesh_data["pressure_level_damping"]
        pressure_levels_gpu = mesh_data["pressure_levels_gpu"]
        pressure_coarse_inverse = mesh_data["pressure_coarse_inverse"]
        if level == len(amg_prolongation):
            return pressure_coarse_inverse @ b
        d = pressure_level_diagonals[level]
        solution_vector = pressure_level_damping[level] * b / d
        solution_vector = solution_vector + amg_prolongation[level] @ amg_vcycle(
            level + 1, amg_restriction[level] @ (b - pressure_levels_gpu[level] @ solution_vector), mesh_data=mesh_data
        )
        return solution_vector + pressure_level_damping[level] * (b - pressure_levels_gpu[level] @ solution_vector) / d

    @mesh_jit
    def pressure_amg_preconditioner(r, *, mesh_data=None):
        """Apply the pressure hierarchy as an approximate inverse for a pressure residual."""
        return amg_vcycle(0, r, mesh_data=mesh_data)

    # Transpose the existing pressure AMG action, including the pressure reference.
    @mesh_jit
    def adjoint_pressure_preconditioner(r, *, mesh_data=None):
        """Transpose the existing pressure AMG action, including the pressure reference."""
        modes = mesh_data["pressure_modes"]
        rows = mesh_data["pressure_gauge_rows"]
        left = mesh_data["pressure_left_modes"]

        def inverse(rhs):
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
                rhs = rhs - modes @ reference
            p = pressure_amg_preconditioner(rhs, mesh_data=mesh_data)
            p = p - modes @ (rows @ p)
            return p + modes @ reference if modes.shape[1] else p

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]
    return (adjoint_pressure_preconditioner, amg_vcycle, pressure_amg_preconditioner, viscous_vcycle,)


def build_stage_preconditioners(ENABLE_DIFFUSION, STOKES_FLOW, correction_operator, faceCorrection, gmres, jax, jnp, lhs_operator_ars, mesh_jit,
    pack_state, pressure_amg_preconditioner, pressure_gradient, same_viscous_hierarchy, unpack_state, viscous_vcycle):
    # ===========================================================================================================================================================
    # Stage momentum preconditioner
    # Apply the velocity multigrid cycle and correct its remaining momentum residual.
    # ===========================================================================================================================================================
    # Approximate the stage momentum solve with the existing multigrid hierarchy.
    @mesh_jit
    def helmholtz_preconditioner(r, h, *, mesh_data=None):
        """Approximate the stage velocity inverse using two existing viscous V-cycles.

    r is the velocity residual and h is the implicit stage timestep.
    The first cycle estimates the solution. The second cycle corrects the
    remaining residual. This readability version retains both cycles.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        viscous_hierarchies = mesh_data["viscous_hierarchies"]
        cell_volumes = mesh_data["cell_volumes"]
        hnu = 1.0 if STOKES_FLOW else h / reynolds_number

        def one(b):
            if same_viscous_hierarchy:
                return viscous_vcycle(0, cell_volumes[:, None] * b, hnu, viscous_hierarchies[0], mesh_data=mesh_data)
            return jnp.stack([viscous_vcycle(0, cell_volumes * b[:, j], hnu, viscous_hierarchies[j], mesh_data=mesh_data) for j in range(3)], axis=1,)

        solution_vector = one(r)
        return solution_vector + one(r - lhs_operator_ars(solution_vector, h, mesh_data=mesh_data))

    # ===========================================================================================================================================================
    # Coupled correction preconditioner
    # Approximate the pressure correction first, then the velocity correction.
    # This helps GMRES converge; it does not replace the coupled equation being solved.
    # ===========================================================================================================================================================
    # Approximate pressure and velocity increments for the coupled solve.
    @mesh_jit
    def correction_preconditioner(r, h, *, mesh_data=None):
        """Approximate pressure and velocity increments for the coupled solve.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        row_scale = mesh_data["row_scale"]
        rm, rp = unpack_state(r)
        rp = rp / row_scale
        if STOKES_FLOW:
            pressure = solvent_viscosity_ratio * rp / mesh_data["cell_volumes"]
        else:
            pressure = (pressure_amg_preconditioner(rp, mesh_data=mesh_data) + h * (solvent_viscosity_ratio / reynolds_number) * rp / mesh_data["cell_volumes"])
        gp = pressure_gradient(pressure, mesh_data=mesh_data)
        return pack_state(gp + helmholtz_preconditioner(rm - gp, h, mesh_data=mesh_data), pressure)

    # ===========================================================================================================================================================
    # One correction batch
    # Scale the continuity rows and solve for an increment using right-preconditioned GMRES.
    # ===========================================================================================================================================================
    # Perform one right-preconditioned correction batch.
    @mesh_jit
    def correction_batch(residual, h, *, mesh_data=None):
        """Perform one right-preconditioned correction batch."""
        row_scale = mesh_data["row_scale"]
        "One right-preconditioned GMRES residual-correction batch; at most 30 steps."

        def right_operator(y):
            rm, rp = unpack_state(correction_operator(correction_preconditioner(y, h, mesh_data=mesh_data), h, mesh_data=mesh_data))
            return pack_state(rm, row_scale * rp)

        rm, rp = unpack_state(residual)
        right_hand_side = pack_state(rm, row_scale * rp)
        y, _ = gmres(right_operator, right_hand_side, tol=1e-11, atol=0.0, restart=30, maxiter=1, solve_method="incremental")
        return correction_preconditioner(y, h, mesh_data=mesh_data)

    # Transpose the correction-variable inverse, retaining row scaling and the pressure gauge.
    @mesh_jit
    def adjoint_correction_preconditioner(r, h, *, mesh_data=None):
        """Transpose the correction-variable inverse, retaining row scaling and the pressure gauge."""
        modes = mesh_data["pressure_modes"]
        rows = mesh_data["pressure_gauge_rows"]
        left = mesh_data["pressure_left_modes"]

        def inverse(right_hand_side):
            rm, rp = unpack_state(right_hand_side)
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
                rp = rp - modes @ reference
            cached_velocity_correction, pressure_correction = unpack_state(correction_preconditioner(pack_state(rm, mesh_data["row_scale"] * rp), h, mesh_data=mesh_data))
            pressure_correction = pressure_correction - modes @ (rows @ pressure_correction)
            if modes.shape[1]:
                pressure_correction = pressure_correction + modes @ reference
            return pack_state(cached_velocity_correction, pressure_correction)

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]

    # Map the correction inverse into physical velocity/pressure variables, then transpose.
    @mesh_jit
    def adjoint_fluid_preconditioner(r, h, *, mesh_data=None):
        """Map the correction inverse into physical velocity/pressure variables, then transpose."""
        modes = mesh_data["pressure_modes"]
        rows = mesh_data["pressure_gauge_rows"]
        left = mesh_data["pressure_left_modes"]

        def inverse(rhs):
            rm, rp = unpack_state(rhs)
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
                rp = rp - modes @ reference
            value = correction_preconditioner(pack_state(rm, mesh_data["row_scale"] * rp), h, mesh_data=mesh_data)
            v, p = unpack_state(value)
            u = v - pressure_gradient(p, mesh_data=mesh_data)
            p = p if STOKES_FLOW else p / h
            p = p - modes @ (rows @ p)
            if modes.shape[1]:
                p = p + modes @ reference
            return pack_state(u, p)

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]

    # Solve one increment of the face-coupled momentum and continuity system.
    @mesh_jit
    def faceCorrectionBatch(rhs, h, *, mesh_data=None):
        """Solve one increment of the face-coupled momentum and continuity system."""
        scale = mesh_data["row_scale"]

        def action(y):
            value = correction_preconditioner(y, h, mesh_data=mesh_data)
            u, pressure = unpack_state(faceCorrection(value, h, mesh_data=mesh_data))
            return pack_state(u, scale * pressure)

        u, pressure = unpack_state(rhs)
        b = pack_state(u, scale * pressure)
        length = jnp.linalg.norm(b)

        def solve(_):
            y, _ = gmres(action, b / length, tol=1e-11, atol=0.0, restart=80, maxiter=1, solve_method="incremental")
            return length * correction_preconditioner(y, h, mesh_data=mesh_data)

        return jax.lax.cond(length > 0.0, solve, lambda _: jnp.zeros_like(rhs), None)
    return (adjoint_correction_preconditioner, adjoint_fluid_preconditioner, correction_batch, correction_preconditioner, faceCorrectionBatch,
            helmholtz_preconditioner,)


def build_steady_preconditioners(Ncells, Re, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, coupled_boundary, la, np, operators, sp, spla, steady_csr):
    def steadyPreconditioner():
        """Construct the existing steady fluid and polymer preconditioning operations."""
        steady_mesh = operators
        cell_count = Ncells
        cell_volumes = np.asarray(steady_mesh["cell_volumes"])
        diffusion = [-(1 / float(Re)) * steady_csr(op["L"]) for op in steady_mesh["velocity_operators_gpu"]]
        A = diffusion
        coupling = sp.csr_matrix((3 * cell_count, 3 * cell_count))
        if coupled_boundary:
            order = np.arange(3 * cell_count).reshape(cell_count, 3).T.ravel()
            coupling = -(1 / float(Re)) * steady_csr(steady_mesh["velocity_boundary"]["L"])[order, :][:, order]
        G = sp.vstack([steady_csr(a) for a in steady_mesh["pressure_gradient_matrices"]], format="csr")
        C = sp.hstack(
            [steady_csr(a) for a in (steady_mesh["steadyVelocityDivergence"] if USE_OLIVEIRA else steady_mesh["velocity_divergence_matrices"])],
            format="csr",
        )
        Cp = steady_csr(steady_mesh["steadyPressureDivergence"]) if USE_OLIVEIRA else sp.csr_matrix((cell_count, cell_count))
        modes = np.asarray(steady_mesh["pressure_modes"])
        left = np.asarray(steady_mesh["pressure_left_modes"])
        ng = modes.shape[1]
        pins = la.qr(modes.T, pivoting=True, mode="economic")[2][:ng] if ng else np.array([], int)
        gram = left.T @ (cell_volumes[:, None] * left)

        def factorFluid():
            # Keep the exact continuity row of the same steady face-flux closure.
            matrix = sp.bmat([[sp.block_diag(A, format="csr") + coupling, G], [C, Cp]], format="lil")
            for k in pins:
                matrix.rows[3 * cell_count + k] = [3 * cell_count + k]
                matrix.data[3 * cell_count + k] = [1.0]
            matrix = matrix.tocsc()
            row = 1 / np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
            matrix = sp.diags(row) @ matrix
            column = 1 / np.asarray(abs(matrix).max(axis=0).toarray()).ravel()
            factor = spla.splu((matrix @ sp.diags(column)).tocsc())
            return factor, row, column

        factor, row, column = factorFluid()

        def fluid(ru, rc):
            rhs = cell_volumes * np.asarray(rc)
            gauge = np.linalg.solve(gram, left.T @ rhs) if ng else np.zeros(0)
            rhs = rhs - cell_volumes * (left @ gauge)
            b = np.r_[np.asarray(ru).T.reshape(-1), rhs]
            b[3 * cell_count + pins] = 0.0
            answer = column * factor.solve(row * b)
            pressure = answer[3 * cell_count :]
            pressure = pressure - modes @ (modes.T @ pressure) + modes @ gauge
            return answer[: 3 * cell_count].reshape(3, cell_count).T, pressure

        def transport(F, J, shift=0.0):
            nonlocal A, factor, row, column
            F = np.asarray(F)
            o = np.asarray(steady_mesh["owners"])
            nb = np.asarray(steady_mesh["N_safe"])
            inside = np.asarray(steady_mesh["is_connected"])
            active = np.asarray(steady_mesh["active_faces"])

            def advection(dmask):
                use = inside & active
                rows = np.r_[o[use], nb[use]]
                cols = np.r_[np.where(F[use] >= 0, o[use], nb[use]), np.where(F[use] >= 0, o[use], nb[use])]
                values = np.r_[F[use], -F[use]]
                boundary = active & ~inside & ~dmask
                rows = np.r_[rows, o[boundary]]
                cols = np.r_[cols, o[boundary]]
                values = np.r_[values, F[boundary]]
                return sp.diags(1 / cell_volumes) @ sp.coo_matrix((values, (rows, cols)), shape=(cell_count, cell_count)).tocsr()

            if USE_MOMENTUM_CONVECTION or shift != 0.0:
                mask = np.asarray(steady_mesh["velocity_dirichlet_faces"])
                A = [
                    diffusion[j]
                    + shift * sp.eye(cell_count)
                    + (advection(mask[:, j]) if USE_MOMENTUM_CONVECTION else sp.csr_matrix((cell_count, cell_count)))
                    for j in range(3)
                ]
                factor = None
                factor, row, column = factorFluid()
            T = advection(np.asarray(steady_mesh["psi_dirichlet_faces"]))
            local = sp.bsr_matrix((-np.asarray(J), np.arange(cell_count), np.arange(cell_count + 1)), shape=(6 * cell_count, 6 * cell_count))
            block = sp.kron(T, sp.eye(6), format="csc") + local.tocsc() + shift * sp.eye(6 * cell_count)
            block.eliminate_zeros()
            return spla.splu(block)

        return fluid, transport

    def steady_preconditioner():
        """Prepare the existing steady preconditioner for the selected coupling formulation."""
        if USE_OLIVEIRA or coupled_boundary:
            return steadyPreconditioner()
        steady_mesh = operators
        cell_count = Ncells
        cell_volumes = np.asarray(steady_mesh["cell_volumes"])
        nu = 1 / float(Re)
        A = [-nu * steady_csr(op["L"]) for op in steady_mesh["velocity_operators_gpu"]]
        diffusion = A
        G = [steady_csr(packed_unknowns) for packed_unknowns in steady_mesh["pressure_gradient_matrices"]]
        C = [
            steady_csr(packed_unknowns)
            for packed_unknowns in (steady_mesh["steadyVelocityDivergence"] if USE_OLIVEIRA else steady_mesh["velocity_divergence_matrices"])
        ]
        factors = []
        for j, a in enumerate(A):
            same = next((k for k in range(j) if (a != A[k]).nnz == 0), None)
            factors.append(factors[same] if same is not None else spla.splu(a.tocsc()))
        modes = np.asarray(steady_mesh["pressure_modes"])
        left = np.asarray(steady_mesh["pressure_left_modes"])
        if USE_OLIVEIRA:
            Q = steady_csr(steady_mesh["steadyPressureDivergence"]) - sum(C[j] @ sp.diags(1.0 / A[j].diagonal()) @ G[j] for j in range(3))
        else:
            Q = -sum(c @ g for c, g in zip(C, G))
        pins = la.qr(modes.T, pivoting=True, mode="economic")[2][: modes.shape[1]] if modes.shape[1] else np.array([], int)
        Q = Q.tolil()
        for k in pins:
            Q.rows[k] = [k]
            Q.data[k] = [1.0]
        qfactor = spla.splu(Q.tocsc())

        def qsolve(b):
            b = b - left @ (left.T @ b)
            b[pins] = 0.0
            pressure = qfactor.solve(b)
            return pressure - modes @ (modes.T @ pressure)

        def fluid(ru, rc):
            rhs = cell_volumes * rc
            gauge = np.linalg.solve(left.T @ (cell_volumes[:, None] * left), left.T @ rhs) if modes.shape[1] else np.zeros(0)
            rhs = rhs - cell_volumes * (left @ gauge)
            u = [factors[j].solve(ru[:, j]) for j in range(3)]
            if USE_OLIVEIRA:
                pressure = qsolve(rhs - sum(c @ v for c, v in zip(C, u)))
            else:
                packed_solution = qsolve(sum(c @ v for c, v in zip(C, u)) - rhs)
                pressure = qsolve(sum(C[j] @ (A[j] @ (G[j] @ packed_solution)) for j in range(3)))
            u = np.column_stack([u[j] - factors[j].solve(G[j] @ pressure) for j in range(3)])
            return u, pressure + modes @ gauge

        def transport(F, J, shift=0.0):
            nonlocal A, factors
            F = np.asarray(F)
            o = np.asarray(steady_mesh["owners"])
            nb = np.asarray(steady_mesh["N_safe"])
            inside = np.asarray(steady_mesh["is_connected"])
            active = np.asarray(steady_mesh["active_faces"])

            def advection(dmask):
                use = inside & active
                row = np.r_[o[use], nb[use]]
                col = np.r_[np.where(F[use] >= 0, o[use], nb[use]), np.where(F[use] >= 0, o[use], nb[use])]
                val = np.r_[F[use], -F[use]]
                b = active & ~inside & ~dmask
                row = np.r_[row, o[b]]
                col = np.r_[col, o[b]]
                val = np.r_[val, F[b]]
                return sp.diags(1 / cell_volumes) @ sp.coo_matrix((val, (row, col)), shape=(cell_count, cell_count)).tocsr()

            if USE_MOMENTUM_CONVECTION or shift != 0.0:
                mask = np.asarray(steady_mesh["velocity_dirichlet_faces"])
                A = [
                    diffusion[j]
                    + shift * sp.eye(cell_count)
                    + (advection(mask[:, j]) if USE_MOMENTUM_CONVECTION else sp.csr_matrix((cell_count, cell_count)))
                    for j in range(3)
                ]
                factors = []
                for j, a in enumerate(A):
                    same = next((k for k in range(j) if (a != A[k]).nnz == 0), None)
                    factors.append(factors[same] if same is not None else spla.splu(a.tocsc()))
            T = advection(np.asarray(steady_mesh["psi_dirichlet_faces"]))
            local = sp.bsr_matrix((-np.asarray(J), np.arange(cell_count), np.arange(cell_count + 1)), shape=(6 * cell_count, 6 * cell_count))
            block = sp.kron(T, sp.eye(6), format="csc") + local.tocsc() + shift * sp.eye(6 * cell_count)
            block.eliminate_zeros()
            return spla.splu(block)

        return fluid, transport
    return (steadyPreconditioner, steady_preconditioner,)
