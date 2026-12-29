# Numerical functions and setup moved from the supplied solver.

def build_pressure_and_face_reconstruction(CORRECTION_MAX_BATCHES, CORRECTION_RTOL, STOKES_FLOW, USE_OLIVEIRA, amg_vcycle, coupled_boundary,
    divergence_velocity_flux, face_solve, gmres, jax, jnp, mesh_jit, normalise_pressure, operators, pressure_amg_preconditioner,
    pressure_gradient, velocity_bcs, velocity_flux_linear):
    # ===========================================================================================================================================================
    # Pressure and momentum Krylov solves
    # GMRES uses the existing AMG preconditioners to solve the assembled stage equations.
    # ===========================================================================================================================================================
    # Solve the pressure equation using AMG-preconditioned GMRES.
    @mesh_jit
    def poisson_krylov(rhs, guess, *, mesh_data=None):
        """Solve the pressure equation using AMG-preconditioned GMRES."""
        return gmres(lambda pressure: pressure_poisson(pressure, mesh_data=mesh_data), rhs, x0=guess, 
                     M=lambda residual_vector: pressure_amg_preconditioner(residual_vector, mesh_data=mesh_data), 
                     tol=1e-11, atol=0.0, restart=40, maxiter=30, solve_method="incremental",)[0]

    # ===========================================================================================================================================================
    # Cell-pressure solve and residual check
    # Remove pressure-nullspace components, solve the remaining system and check its true residual.
    # ===========================================================================================================================================================
    # Solve on the pressure reference space and check the true equation residual.
    @mesh_jit
    def cell_pressure_solve(rhs, guess, *, mesh_data=None):
        """Solve on the pressure reference space and check the true equation residual."""
        modes = mesh_data["pressure_modes"]
        left = mesh_data["pressure_left_modes"]

        def project(q):
            return q - modes @ (modes.T @ q)

        def apply(q):
            # Solve on the pressure quotient space on BOTH sides. In exact
            # arithmetic these projections are identities on -C G; retaining them
            # prevents numerical-nullspace roundoff setting a false residual floor.
            value = -divergence_velocity_flux(pressure_gradient(project(q), mesh_data=mesh_data), mesh_data=mesh_data)
            return value - left @ (left.T @ value)

        def precondition(q):
            hierarchy = mesh_data["cell_pressure_amg"]
            if len(hierarchy["amg_prolongation"]) == 0:
                return project(hierarchy["pressure_coarse_inverse"] @ q)
            diagonal = hierarchy["pressure_level_diagonals"][0]
            damping = hierarchy["pressure_level_damping"][0]
            solution_vector = damping * q / diagonal
            solution_vector = solution_vector + hierarchy["amg_prolongation"][0] @ amg_vcycle(
                1, hierarchy["amg_restriction"][0] @ (q - apply(solution_vector)), mesh_data=hierarchy
            )
            return project(solution_vector + damping * (q - apply(solution_vector)) / diagonal)

        rhs = rhs - left @ (left.T @ rhs)
        # Right preconditioning makes GMRES minimize the actual equation residual.
        # Left-preconditioned stopping can report success at a much larger true
        # residual when the pressure hierarchy is strongly conditioned.
        rhs_norm = jnp.linalg.norm(rhs)

        def solve(_):
            base = project(guess)
            # JAX 0.6.2's GMRES normalizer treats norms below absolute machine
            # epsilon as zero. Scale the equation so tiny, valid correction RHSs
            # still receive the requested RELATIVE accuracy. This changes no math.
            residual = (rhs - apply(base)) / rhs_norm
            y, _ = gmres(lambda y: apply(precondition(y)), residual, tol=0.0, atol=1e-11, restart=40, maxiter=30, solve_method="incremental")
            return base + rhs_norm * precondition(y)

        solution_vector = jax.lax.cond(rhs_norm > 0.0, solve, lambda _: jnp.zeros_like(rhs), None)
        # Existing retry status only; no run-aborting residual assertion.
        residual = jnp.linalg.norm(rhs - apply(solution_vector))
        converged = jnp.isfinite(residual) & (residual <= 1e-8 * jnp.maximum(rhs_norm, 1e-30))

        def report_failure(_):
            jax.debug.print(
                "CELL_PRESSURE_FAIL: true_relative={r:.6e} residual={a:.6e} rhs={b:.6e}",
                r=residual / jnp.maximum(rhs_norm, 1e-30),
                a=residual,
                b=rhs_norm,
                ordered=True,
            )

        jax.lax.cond(~converged, report_failure, lambda _: None, None)
        return project(solution_vector), converged, jnp.where(converged, 0, 1)

    @mesh_jit
    def pressure_poisson(phi, *, mesh_data=None):
        """Multiply a cell pressure vector by the assembled pressure Poisson matrix."""
        pressure_poisson_matrix = mesh_data["pressure_poisson_matrix"]
        return pressure_poisson_matrix @ phi

    def poisson_solve(rhs, guess=None):
        """Solve the pressure Poisson equation with the existing initial guess and preconditioner."""
        if guess is None:
            guess = jnp.zeros_like(rhs)
        pressure = poisson_krylov(rhs, guess)
        return pressure

    @mesh_jit
    def reconstruct_F(u, v, w, phi=None, h=None, Gphi=None, Hphi=None, F_pred=None, face_flux=None, U_bc=None, *, mesh_data=None):
        """Construct oriented face volume fluxes from velocity and optional pressure corrections."""
        if phi is None:
            velocity_bc_values = mesh_data["velocity_bc_values"] if U_bc is None else U_bc
            velocity_operators_gpu = mesh_data["velocity_operators_gpu"]
            Sf = mesh_data["Sf"]
            slip_faces = mesh_data["slip_faces"]
            symmetry_faces = mesh_data["symmetry_faces"]
            cell_velocity = jnp.stack((u, v, w), axis=1)
            ub = jnp.stack([mesh_data["mass_face_boundary"][j] @ velocity_bc_values[:, j] for j in range(3)], axis=1)
            raw = velocity_flux_linear(cell_velocity, mesh_data=mesh_data) + jnp.sum(ub * Sf, axis=1)
            return jnp.where(slip_faces | symmetry_faces, 0.0, raw if face_flux is None else face_flux)
        return F_pred - h * (mesh_data["pressure_face_matrix"] @ phi)

    # Interpolate cell vectors and their prescribed boundary values to faces.
    @mesh_jit
    def faceAverage(U, Ubc=None, *, mesh_data=None):
        """Interpolate cell vectors and their prescribed boundary values to faces."""
        value = jnp.stack([mesh_data["mass_face_matrices"][j] @ U[:, j] for j in range(3)], axis=1)
        if Ubc is not None:
            value = value + jnp.stack([mesh_data["mass_face_boundary"][j] @ Ubc[:, j] for j in range(3)], axis=1)
        return value

    # Apply the prescribed velocity values and impermeability at faces.
    @mesh_jit
    def faceBoundary(W, Ubc, *, mesh_data=None):
        """Apply the prescribed velocity values and impermeability at faces."""
        W = jnp.where(mesh_data["velocity_dirichlet_faces"], Ubc, W)
        face_area_vectors = mesh_data["Sf"]
        fixed = mesh_data["slip_faces"] | mesh_data["symmetry_faces"]
        W = (W - jnp.where(fixed, jnp.sum(W * face_area_vectors, axis=1) / jnp.sum(face_area_vectors * face_area_vectors, axis=1), 0.0)[:, None] * face_area_vectors)
        return W

    # Combine the cell pressure gradient with the normal pressure face flux.
    @mesh_jit
    def facePressure(p, pbc=None, *, mesh_data=None):
        """Combine the cell pressure gradient with the normal pressure face flux."""
        pressure_gradient_value = pressure_gradient(p, p_face_bc=pbc, mesh_data=mesh_data)
        owner = mesh_data["owners"]
        neighbour = mesh_data["N_safe"]
        inside = mesh_data["is_connected"]
        average = jnp.where(inside[:, None], 0.5 * (pressure_gradient_value[owner] + pressure_gradient_value[neighbour]), pressure_gradient_value[owner])
        normal = mesh_data["pressure_face_matrix"] @ p
        if pbc is not None:
            normal = normal + mesh_data["pressure_face_boundary"] @ pbc
        face_area_vectors = mesh_data["Sf"]
        d = jnp.where(inside[:, None], mesh_data["q_rO"] - mesh_data["q_rN"], mesh_data["q_rO"])
        return average + d * ((normal - jnp.sum(average * face_area_vectors, axis=1)) / jnp.sum(face_area_vectors * d, axis=1))[:, None]

    # Interpolate the coefficient-weighted cell momentum.
    @mesh_jit
    def faceWeighted(U, *, mesh_data=None):
        """Interpolate the coefficient-weighted cell momentum."""
        scale = mesh_data["reference_Re"] / mesh_data["parameters"][2]
        value = faceAverage(U, mesh_data=mesh_data)
        if coupled_boundary:
            return jnp.einsum("fij,fj->fi", (scale * mesh_data["faceBlock"]), value)
        return (scale * mesh_data["faceDiagonal"]) * value

    # Evaluate the steady Oliveira face velocity.
    @mesh_jit
    def steadyFace(U, p, Ubc=None, *, mesh_data=None):
        """Evaluate the steady Oliveira face velocity."""
        scale = mesh_data["reference_Re"] / mesh_data["parameters"][2]
        Ubc = mesh_data["velocity_bc_values"] if Ubc is None else Ubc
        pressure_gradient_value = pressure_gradient(p, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        value = faceWeighted(U, mesh_data=mesh_data) + faceAverage(pressure_gradient_value, mesh_data=mesh_data)
        value = value - facePressure(p, mesh_data["p_bc"], mesh_data=mesh_data)
        if coupled_boundary:
            return faceBoundary(face_solve(value, 1.0, 0.0, mesh_data=mesh_data), Ubc, mesh_data=mesh_data)
        denominator = scale * mesh_data["faceDiagonal"]
        free = ~mesh_data["velocity_dirichlet_faces"]
        value = value / jnp.where(free & (denominator != 0.0), denominator, 1.0)
        return faceBoundary(value, Ubc, mesh_data=mesh_data)

    # Add independent face velocity history when an older state needs it.
    def prepareState(state, *, mesh_data=None):
        """Add independent face velocity history when an older state needs it.
    State entries follow the state layout documented at the top of this file.
    """
        mesh = operators if mesh_data is None else mesh_data
        if USE_OLIVEIRA and len(state) == 22:
            cell_velocity = jnp.stack(state[:3], axis=1)
            boundary_velocity = jnp.stack(velocity_bcs(state[19], mesh_data=mesh), axis=1)
            face_velocity = faceAverage(cell_velocity, boundary_velocity, mesh_data=mesh)
            face_area_vectors = mesh["Sf"]
            face_velocity = (
                face_velocity
                + ((state[4] - jnp.sum(face_velocity * face_area_vectors, axis=1)) / jnp.sum(face_area_vectors * face_area_vectors, axis=1))[:, None] * face_area_vectors)
            state = tuple(state) + (faceBoundary(face_velocity, boundary_velocity, mesh_data=mesh),)
        return state

    # Evaluate the stage face velocity using the known face history and current pressure.
    @mesh_jit
    def faceStageVelocity(U, p, knownU, knownW, h, Ubc, *, mesh_data=None):
        """Evaluate the stage face velocity using the known face history and current pressure."""
        if STOKES_FLOW:
            return steadyFace(U, p, Ubc, mesh_data=mesh_data)
        value = knownW - faceAverage(knownU, mesh_data=mesh_data)
        value = value + faceAverage(U, mesh_data=mesh_data) + h * faceWeighted(U, mesh_data=mesh_data)
        pressure_gradient_value = pressure_gradient(p, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        value = value - h * (facePressure(p, mesh_data["p_bc"], mesh_data=mesh_data) - faceAverage(pressure_gradient_value, mesh_data=mesh_data))
        return faceBoundary(face_solve(value, h, 1.0, mesh_data=mesh_data), Ubc, mesh_data=mesh_data)

    @mesh_jit
    def faceStageChange(U, p, h, *, mesh_data=None):
        """Evaluate the homogeneous change in face velocity from a stage velocity/pressure change."""
        pressure_gradient_value = pressure_gradient(p, mesh_data=mesh_data)
        if STOKES_FLOW:
            value = faceWeighted(U, mesh_data=mesh_data)
        else:
            value = faceAverage(U, mesh_data=mesh_data) + h * faceWeighted(U, mesh_data=mesh_data)
        value = value - (facePressure(p, mesh_data=mesh_data) - faceAverage(pressure_gradient_value, mesh_data=mesh_data))
        zero = jnp.zeros_like(value)
        return faceBoundary(face_solve(value, 1.0 if STOKES_FLOW else h, 0.0 if STOKES_FLOW else 1.0, mesh_data=mesh_data), zero, mesh_data=mesh_data)

    # Solve the face pressure equation and check its true residual.
    @mesh_jit
    def compactPressureNative(rhs, guess, *, mesh_data=None):
        """Solve the face pressure equation and check its true residual."""
        guess = normalise_pressure(guess, mesh_data=mesh_data)
        closed = mesh_data["pressure_modes"].shape[1] != 0
        if closed:
            guess = guess - guess[0]

        def action(pressure):
            return pressure_poisson(pressure, mesh_data=mesh_data)

        target = CORRECTION_RTOL * jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

        def residual(pressure):
            residual_vector = rhs - action(pressure)
            return residual_vector, jnp.linalg.norm(residual_vector)

        # A large pressure guess can make the initial correction RHS much larger
        # than the physical RHS. Refine against the TRUE equation residual, rather
        # than accepting GMRES's tolerance relative to that initial correction.
        guess = jnp.where(jnp.linalg.norm(rhs) == 0.0, jnp.zeros_like(guess), guess)
        residual_vector, length = residual(guess)

        def condition(c):
            count, pressure, residual_vector, length = c
            return (count < CORRECTION_MAX_BATCHES) & jnp.isfinite(length) & (length > target)

        def iterate(c):
            count, pressure, residual_vector, length = c

            def right(y):
                return action(pressure_amg_preconditioner(y, mesh_data=mesh_data))

            y, _ = gmres(right, residual_vector / length, tol=1e-11, atol=0.0, restart=40, maxiter=30, solve_method="incremental")
            pressure = pressure + length * pressure_amg_preconditioner(y, mesh_data=mesh_data)
            residual_vector, length = residual(pressure)
            return count + 1, pressure, residual_vector, length

        count, pressure, residual_vector, error = jax.lax.while_loop(condition, iterate, (jnp.asarray(0), guess, residual_vector, length))
        ok = jnp.isfinite(error) & (error <= target)
        return normalise_pressure(pressure, mesh_data=mesh_data), ok

    def stokesStageFlux(U, p, Ubc, *, mesh_data=None):
        """Recover the face quantities from a converged Stokes stage."""
        if USE_OLIVEIRA:
            W = steadyFace(U, p, Ubc, mesh_data=mesh_data)
            return jnp.sum(W * mesh_data["Sf"], axis=1), W

        F = reconstruct_F(*U.T, U_bc=Ubc, mesh_data=mesh_data)
        Gp = pressure_gradient(p, mesh_data=mesh_data)
        F = reconstruct_F(*U.T, phi=p, h=1.0, F_pred=F + velocity_flux_linear(Gp, mesh_data=mesh_data), mesh_data=mesh_data)
        return F, None
    return (cell_pressure_solve, compactPressureNative, faceAverage, faceBoundary, facePressure, faceStageChange, faceStageVelocity,
            faceWeighted, poisson_krylov, poisson_solve, prepareState, pressure_poisson, reconstruct_F, steadyFace, stokesStageFlux,)


def build_compact_pressure(ENABLE_BACKPROP, compactPressureAD, compactPressureNative, mesh_jit):
    @mesh_jit
    def compactPressure(rhs, guess, *, mesh_data=None):
        """Choose the compact pressure forward solve or its explicitly defined custom VJP."""
        if ENABLE_BACKPROP:
            return compactPressureAD(rhs, guess, mesh_data)
        return compactPressureNative(rhs, guess, mesh_data=mesh_data)
    return (compactPressure,)


def build_momentum_operators(ENABLE_DIFFUSION, Ncells, Nfaces, STOKES_FLOW, coupled_boundary, divergence_velocity_flux, faceAverage,
    facePressure, faceStageChange, faceWeighted, face_drag, jnp, laplacian_momentum_quadratic, mesh_jit, pack_state, pressure_gradient,
    pressure_poisson, unpack_state, velocity_boundary_value):
    # ===========================================================================================================================================================
    # Coupled momentum and continuity correction
    # Apply the stage momentum equation and continuity equation to a velocity-pressure increment.
    # ===========================================================================================================================================================
    # Apply the coupled momentum and continuity correction equations.
    @mesh_jit
    def correction_operator(x, h, *, mesh_data=None):
        """Apply the coupled momentum and continuity correction equations."""
        cached_velocity_correction, pressure = unpack_state(x)
        gp = pressure_gradient(pressure, mesh_data=mesh_data)
        return pack_state(lhs_operator_ars(cached_velocity_correction - gp, h, mesh_data=mesh_data) + gp,
                          divergence_velocity_flux(cached_velocity_correction, mesh_data=mesh_data) + pressure_poisson(pressure, mesh_data=mesh_data),)

    @mesh_jit
    def lhs_operator_ars(U_stage, dt_stage, *, mesh_data=None):
        """Apply the implicit momentum stage operator U - dt_stage * viscous(U).
    Boundary lifts enter the right-hand side separately.
    """
        packed_solution = jnp.zeros((Nfaces, 3), dtype=U_stage.dtype)
        viscosity = momentum_viscosity(U_stage, packed_solution, mesh_data=mesh_data)
        return -viscosity if STOKES_FLOW else U_stage - dt_stage * viscosity

    # Apply the coupled stage correction to cell momentum and face continuity.
    @mesh_jit
    def faceCorrection(x, h, *, mesh_data=None):
        """Apply the coupled stage correction to cell momentum and face continuity."""
        cached_velocity_correction, pressure = unpack_state(x)
        pressure_gradient_value = pressure_gradient(pressure, mesh_data=mesh_data)
        first = lhs_operator_ars(cached_velocity_correction - pressure_gradient_value, h, mesh_data=mesh_data) + pressure_gradient_value
        change = faceStageChange(cached_velocity_correction - pressure_gradient_value, pressure, h, mesh_data=mesh_data)
        second = mesh_data["face_divergence"] @ jnp.sum(change * mesh_data["Sf"], axis=1)
        return pack_state(first, second)

    # Apply the complete implicit linear viscosity operator.
    @mesh_jit
    def momentum_viscosity(U, Ubc, *, mesh_data=None):
        """Unchanged linear block (L-(1-beta)K)/Re, evaluated at one ARS stage."""
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = (solvent_viscosity / (solvent_viscosity + polymer_viscosity))
        diffusion_strength = (solvent_viscosity_ratio / (reynolds_number * schmidt_number)) if ENABLE_DIFFUSION else 0.0
        K = jnp.stack([mesh_data["velocity_operators_gpu"][j]["K"] @ U[:, j] + mesh_data["velocity_operators_gpu"][j]["KB"] @ Ubc[:, j] for j in range(3)], axis=1,)
        if coupled_boundary:
            K = K + velocity_boundary_value(U, Ubc, "K", mesh_data=mesh_data).reshape(Ncells, 3)
        viscosity = laplacian_momentum_quadratic(U, Ubc, mesh_data=mesh_data) - (1.0 - solvent_viscosity_ratio) * K
        if not STOKES_FLOW:
            viscosity = viscosity / reynolds_number
        return viscosity

    # Evaluate the independent face momentum right-hand side.
    @mesh_jit
    def faceRhs(U, W, p, Ubc, *, mesh_data=None):
        """Evaluate the independent face momentum right-hand side."""
        viscous = momentum_viscosity(U, Ubc, mesh_data=mesh_data)
        value = faceAverage(viscous, mesh_data=mesh_data) + faceWeighted(U, mesh_data=mesh_data)
        value = value - face_drag(W, mesh_data=mesh_data) - facePressure(p, mesh_data["p_bc"], mesh_data=mesh_data)
        return value

    def stokesStageMomentum(U, p, forcing, Ubc, h, *, mesh_data=None):
        known = forcing + momentum_viscosity(jnp.zeros_like(U), Ubc, mesh_data=mesh_data)
        momentum = lhs_operator_ars(U, h, mesh_data=mesh_data) - known
        momentum = momentum + pressure_gradient(p, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        return momentum, known
    return (correction_operator, faceCorrection, faceRhs, lhs_operator_ars, momentum_viscosity, stokesStageMomentum,)


def build_native_momentum_solves(BCSR, CORRECTION_MAX_BATCHES, CORRECTION_RTOL, STOKES_FLOW, correction_batch, correction_operator,
    faceCorrectionBatch, faceStageVelocity, gmres, helmholtz_preconditioner, jax, jnp, lhs_operator_ars, mesh_jit, momentum_viscosity,
    normalise_pressure, operators, pack_state, pressure_gradient, reconstruct_F, unpack_state, velocity_flux_linear):
    # Solve the stage momentum predictor using the velocity preconditioner.
    @mesh_jit
    def predictor_krylov(rhs, guess, h, *, mesh_data=None):
        """Solve the stage momentum predictor using the velocity preconditioner."""
        return gmres(lambda cell_velocity: lhs_operator_ars(cell_velocity, h, mesh_data=mesh_data), rhs, x0=guess,
                      M=lambda residual_vector: helmholtz_preconditioner(residual_vector, h, mesh_data=mesh_data),
                      tol=1e-11, atol=0.0, restart=30, maxiter=20, solve_method="incremental",)[0]

    def momentum_predictor(rhs, U_guess, h, *, mesh_data=None):
        """Solve the implicit cell momentum predictor using the existing Krylov method."""
        if mesh_data is None:
            mesh_data = operators
        cell_velocity = predictor_krylov(rhs, U_guess, h, mesh_data=mesh_data)
        return (cell_velocity, None)

    def coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref, U_bc_pred=None, U_bc_ref=None, pressure_step=None, return_status=False,
                                        *, mesh_data=None, return_solution=False,):
        """Iteratively correct cell momentum and face continuity using their actual residuals."""
        if mesh_data is None:
            mesh_data = operators
        p_guess = normalise_pressure(p_guess, mesh_data=mesh_data)
        face_divergence = mesh_data["face_divergence"]
        pressure_dt = h if pressure_step is None else pressure_step
        stage_scale = 1.0 if STOKES_FLOW else h
        pressure_scale = 1.0 if STOKES_FLOW else h / pressure_dt
        F_pred = reconstruct_F(U_pred[:, 0], U_pred[:, 1], U_pred[:, 2], U_bc=U_bc_pred, mesh_data=mesh_data)
        right_hand_side = pack_state(jnp.zeros_like(U_pred), -(face_divergence @ F_pred) / stage_scale)
        solution = pack_state(v_guess, jnp.zeros_like(p_guess))
        rhs_norm = jnp.linalg.norm(right_hand_side)
        target = CORRECTION_RTOL * jnp.maximum(rhs_norm, 1e-30)

        def evaluate(batch, solution, best_solution, best_residual):
            residual = right_hand_side - correction_operator(solution, h, mesh_data=mesh_data)
            res_norm = jnp.linalg.norm(residual)
            improve = jnp.isfinite(res_norm) & (res_norm < best_residual)
            best_solution = jnp.where(improve, solution, best_solution)
            best_residual = jnp.where(improve, res_norm, best_residual)
            return batch, solution, best_solution, best_residual, residual, res_norm

        def continue_batch(solver_state):
            batch, _, _, _, _, res_norm = solver_state
            return jnp.isfinite(res_norm) & (res_norm > target) & (batch < CORRECTION_MAX_BATCHES)

        def next_batch(solver_state):
            batch, solution, best_solution, best_residual, residual, _ = solver_state
            solution = solution + correction_batch(residual, h, mesh_data=mesh_data)
            return evaluate(batch + 1, solution, best_solution, best_residual)

        solver_state = evaluate(jnp.asarray(0, dtype=jnp.int32), solution, solution, jnp.asarray(jnp.inf, dtype=solution.dtype))
        batches_used, _, best_solution, best_residual, _, _ = jax.lax.while_loop(continue_batch, next_batch, solver_state)
        dU_viscous, pressure_correction = unpack_state(best_solution)
        grad_phi = pressure_gradient(pressure_correction, mesh_data=mesh_data)
        U_new = U_pred + stage_scale * (dU_viscous - grad_phi)
        F_new = reconstruct_F(U_pred[:, 0], U_pred[:, 1], U_pred[:, 2], phi=pressure_correction, h=stage_scale,
                                            F_pred=F_pred + stage_scale * velocity_flux_linear(dU_viscous, mesh_data=mesh_data), mesh_data=mesh_data,)
        p_new = normalise_pressure(p_guess + pressure_scale * pressure_correction, mesh_data=mesh_data)
        Gp_new = pressure_gradient(p_new, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        # Exactly: F_new-R(U_new,t_stage)=sigma*(R0 G-J)*(p_new-p_guess).
        # No old F-R(U) term appears in this identity.
        result = (U_new, p_new, F_new, Gp_new, dU_viscous)
        converged = jnp.isfinite(best_residual) & (best_residual <= CORRECTION_RTOL * jnp.maximum(rhs_norm, 1e-30))

        def report_failure(_):
            jax.debug.print(
                "ARS_CORRECTION_FAIL h={h:.8e} pressure_interval={s:.8e} batches={n}: "
                "true_relative={r:.6e} residual={a:.6e} target={t:.6e} rhs={b:.6e}",
                h=h,
                s=pressure_dt,
                n=batches_used,
                r=best_residual / jnp.maximum(rhs_norm, 1e-30),
                a=best_residual,
                t=target,
                b=rhs_norm,
                ordered=True,
            )

        jax.lax.cond(~converged, report_failure, lambda _: None, None)
        if return_solution:
            return result + (jnp.asarray(converged),), best_solution
        return result + (jnp.asarray(converged),) if return_status else result

    # Solve the stage momentum and conservative face continuity equations.
    def solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, *, mesh_data=None):
        """Solve the Oliveira stage momentum and continuity equations together.

    knownU/knownW are known cell/face momentum contributions; h is stage dt.
    guess, Uguess and vguess initialise pressure, velocity and correction.
    Predict velocity, form the actual momentum/continuity residual, solve
    coupled corrections until its existing tolerance is met, and return
    cell velocity, pressure, face flux, face velocity, correction and status.
    """
        if mesh_data is None:
            mesh_data = operators
        guess = normalise_pressure(guess, mesh_data=mesh_data)
        boundary = momentum_viscosity(jnp.zeros_like(Uguess), Ubc, mesh_data=mesh_data)
        stage_scale = 1.0 if STOKES_FLOW else h
        known = knownU + stage_scale * boundary
        right_hand_side = known - stage_scale * pressure_gradient(guess, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        predicted_velocity = momentum_predictor(right_hand_side, Uguess, h, mesh_data=mesh_data)[0]
        face_divergence = mesh_data["face_divergence"]
        absoluteD = BCSR((jnp.abs(face_divergence.data), face_divergence.indices, face_divergence.indptr), shape=face_divergence.shape)
        momentumScale = jnp.maximum(jnp.linalg.norm(known), 1e-30)

        def residual(cell_velocity, pressure):
            face_velocity = faceStageVelocity(cell_velocity, pressure, knownU, knownW, h, Ubc, mesh_data=mesh_data)
            face_volume_flux = jnp.sum(face_velocity * mesh_data["Sf"], axis=1)
            momentum = (lhs_operator_ars(cell_velocity, h, mesh_data=mesh_data) - known + 
                        stage_scale * pressure_gradient(pressure, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data))
            mass = face_divergence @ face_volume_flux
            massScale = jnp.maximum(jnp.linalg.norm(absoluteD @ jnp.abs(face_volume_flux)), 1e-30)
            # Continuity retains the existing pressure Krylov accuracy (1e-11);
            # a small corrector must not bypass this check.
            massTolerance = jnp.minimum(CORRECTION_RTOL, 1e-11)
            error = jnp.maximum(jnp.linalg.norm(momentum) / momentumScale, (CORRECTION_RTOL / massTolerance) * jnp.linalg.norm(mass) / massScale)
            # Solve increments against the actual ARS and continuity residuals.
            # This retains predictor error and avoids cancellation against a large
            # pressure guess or an almost-zero correction RHS.
            return pack_state(-momentum / stage_scale, -mass / stage_scale), error, face_velocity, face_volume_flux

        cell_velocity = predicted_velocity + stage_scale * vguess
        residual_vector, error, face_velocity, face_volume_flux = residual(cell_velocity, guess)

        def condition(c):
            count, cell_velocity, pressure, cached_velocity_correction, residual_vector, error, face_velocity, face_volume_flux = c
            return (count < CORRECTION_MAX_BATCHES) & jnp.isfinite(error) & (error > CORRECTION_RTOL)

        def iterate(c):
            count, cell_velocity, pressure, cached_velocity_correction, residual_vector, error, face_velocity, face_volume_flux = c
            change = faceCorrectionBatch(residual_vector, h, mesh_data=mesh_data)
            velocity_correction, pressure_correction = unpack_state(change)
            cell_velocity = cell_velocity + stage_scale * (velocity_correction - pressure_gradient(pressure_correction, mesh_data=mesh_data))
            pressure = normalise_pressure(pressure + pressure_correction, mesh_data=mesh_data)
            residual_vector, error, face_velocity, face_volume_flux = residual(cell_velocity, pressure)
            return (count + 1, cell_velocity, pressure, cached_velocity_correction + velocity_correction, residual_vector, error, face_velocity, face_volume_flux,)

        count, cell_velocity, pressure, cached_velocity_correction, residual_vector, error, face_velocity, face_volume_flux = (
            jax.lax.while_loop(condition, iterate, (jnp.asarray(0), cell_velocity, guess, vguess, residual_vector, error, face_velocity, face_volume_flux)))
        ok = jnp.isfinite(error) & (error <= CORRECTION_RTOL)
        return cell_velocity, pressure, face_volume_flux, face_velocity, cached_velocity_correction, ok
    return (coupledPressureCorrectionNative, momentum_predictor, predictor_krylov, solveFaceStageNative,)


def build_fluid_stage_dispatch(ENABLE_BACKPROP, USE_OLIVEIRA, coupledPressureCorrectionAD, coupledPressureCorrectionNative, faceStageVelocity,
    jnp, momentum_predictor, momentum_viscosity, operators, pressure_gradient, solveFaceStageAD, solveFaceStageNative, unpack_state):
    def coupled_pressure_correction(U_pred, h, p_guess, v_guess, U_ref, F_ref, U_bc_pred=None, U_bc_ref=None, pressure_step=None, return_status=False, *, mesh_data=None):
        """Choose the existing forward solve or its custom backward-compatible entry point."""
        if mesh_data is None:
            mesh_data = operators
        if not ENABLE_BACKPROP:
            return coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref, U_bc_pred, U_bc_ref, pressure_step, return_status, mesh_data=mesh_data)

        pressure_dt = h if pressure_step is None else pressure_step
        solution_vector = (U_pred, h, p_guess, U_bc_pred, pressure_dt, mesh_data["parameters"])
        result = coupledPressureCorrectionAD(solution_vector, v_guess, (U_ref, F_ref, U_bc_ref), mesh_data)
        return result if return_status else result[:5]

    def solveFaceStage(knownU, knownW, h, guess, Uguess, vguess, Ubc, *, mesh_data=None):
        """Choose the Oliveira forward solve or its explicitly defined custom VJP."""
        if mesh_data is None:
            mesh_data = operators
        if not ENABLE_BACKPROP:
            return solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, mesh_data=mesh_data)

        solution_vector = (knownU, knownW, Ubc, mesh_data["parameters"])
        guesses = (guess, Uguess, vguess)
        packed_solution, cached_velocity_correction, ok = solveFaceStageAD(solution_vector, h, guesses, mesh_data)
        cell_velocity, pressure = unpack_state(packed_solution)
        face_velocity = faceStageVelocity(cell_velocity, pressure, knownU, knownW, h, Ubc, mesh_data=mesh_data)
        face_volume_flux = jnp.sum(face_velocity * mesh_data["Sf"], axis=1)
        return cell_velocity, pressure, face_volume_flux, face_velocity, cached_velocity_correction, ok

    def stokesFluidStage(forcing, h, Ubc, guesses, *, mesh_data=None, native=False):
        """Solve the existing Stokes momentum and continuity equations."""
        Uguess, pguess, vguess = guesses
        if USE_OLIVEIRA:
            solve = solveFaceStageNative if native else solveFaceStage
            return solve(forcing, None, h, pguess, Uguess, vguess, Ubc, mesh_data=mesh_data)

        # The ordinary face equation contains the pressure increment itself.
        # Use the gauge origin at every RK node to keep its algebraic constraint fixed.
        p_reference = jnp.zeros_like(pguess)
        boundary = momentum_viscosity(jnp.zeros_like(Uguess), Ubc, mesh_data=mesh_data)
        rhs = forcing + boundary - pressure_gradient(p_reference, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        U_pred, _ = momentum_predictor(rhs, Uguess, h, mesh_data=mesh_data)
        solve = coupledPressureCorrectionNative if native else coupled_pressure_correction
        U, p, F, _, vguess, ok = solve(U_pred, h, p_reference, vguess, Uguess, None, U_bc_pred=Ubc,
                                        return_status=True, mesh_data=mesh_data)
        return U, p, F, None, vguess, ok
    return (coupled_pressure_correction, solveFaceStage, stokesFluidStage,)


def build_momentum_stages(BCSR, ENABLE_DIFFUSION, INLET_RAMP_TIME, Ncells, Nfaces, PRESSURE_DRIVEN, STOKES_FLOW, USE_MOMENTUM_CONVECTION, Uin,
    Vin, Win, cell_pressure_solve, compactPressure, coupled_pressure_correction, delta, div_tau, divergence_advection, divergence_velocity_flux,
    faceAverage, faceBoundary, facePressure, faceWeighted, face_drag, fene_stage1, fene_stage2, gamma, inlet_velocity, jax, jnp,
    laplacian_momentum_quadratic, mesh_jit, momentum_predictor, momentum_viscosity, normalise_pressure, operators, pressure_drive,
    pressure_gradient, reconstruct_F, tau_stress, velocity_bcs):
    # ===========================================================================================================================================================
    # Endpoint pressure recovery
    # Recover pressure from the current momentum forces and continuity constraint.
    # ===========================================================================================================================================================
    # Recover endpoint pressure from the current forces and continuity constraint.
    @mesh_jit
    def recover_pressure(U, F, Psi, A, time_n, guess, *, mesh_data=None):
        """Recover endpoint pressure from the current forces and continuity constraint.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        U_bc = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        zero = jnp.zeros(Ncells)
        boundary_flux = reconstruct_F(zero, zero, zero, U_bc=U_bc, mesh_data=mesh_data)
        residual = divergence_velocity_flux(U, mesh_data=mesh_data) + mesh_data["face_divergence"] @ boundary_flux
        machine_eps = jnp.finfo(U.dtype).eps
        roundoff = jnp.asarray(0.0, dtype=U.dtype)
        for j in range(3):
            C = mesh_data["velocity_divergence_matrices"][j]
            absolute_C = BCSR((jnp.abs(C.data), C.indices, C.indptr), shape=C.shape)
            count = jnp.max(jnp.diff(C.indptr)) + 4  # Three components and the BC addition.
            gamma_n = count * machine_eps / (1.0 - count * machine_eps)
            norm_C = jnp.max(absolute_C @ jnp.ones(Ncells, dtype=U.dtype))
            roundoff = roundoff + gamma_n * norm_C * jnp.max(jnp.abs(U[:, j]))
        face_divergence = mesh_data["face_divergence"]
        absolute_D = BCSR((jnp.abs(face_divergence.data), face_divergence.indices, face_divergence.indptr), shape=face_divergence.shape)
        count = jnp.max(jnp.diff(face_divergence.indptr)) + 1
        gamma_n = count * machine_eps / (1.0 - count * machine_eps)
        norm_D = jnp.max(absolute_D @ jnp.ones(Nfaces, dtype=U.dtype))
        roundoff = jnp.sqrt(jnp.asarray(Ncells, dtype=U.dtype)) * (roundoff + gamma_n * norm_D * jnp.max(jnp.abs(boundary_flux)))

        def project_velocity(_):
            potential, ok, _ = cell_pressure_solve(residual, jnp.zeros_like(guess), mesh_data=mesh_data)
            return U + pressure_gradient(potential, mesh_data=mesh_data), ok

        U, ok_velocity = jax.lax.cond(jnp.linalg.norm(residual) <= roundoff, lambda _: (U, jnp.asarray(True)), project_velocity, None)
        force = (
            (
                -divergence_advection(
                    F,
                    mesh_data["A_inv_velocity"],
                    U,
                    U_bc,
                    mesh_data["velocity_dirichlet_faces"],
                    mesh_data["velocity_neumann_faces"],
                    mesh_data=mesh_data,
                )
                if USE_MOMENTUM_CONVECTION
                else jnp.zeros_like(U)
            )
            + (solvent_viscosity_ratio / reynolds_number) * laplacian_momentum_quadratic(U, U_bc, mesh_data=mesh_data)
            + ((1 - solvent_viscosity_ratio) / (reynolds_number * weissenberg_number)) * jnp.stack(div_tau(Psi, A, mesh_data=mesh_data), axis=1)
            + pressure_drive
        )
        speed_dt = jnp.zeros(3) if PRESSURE_DRIVEN else jnp.stack([inlet_velocity(time_n, a)[1] for a in (Uin, Vin, Win)])
        bc_dot = jnp.where((mesh_data["inlet_faces"] & ~mesh_data["periodic_faces"])[:, None], speed_dt[None, :], 0.0)
        bc_dot = bc_dot.at[:, 0].multiply(mesh_data["inlet_profile"])
        zero = jnp.zeros(Ncells)
        lift_dot = reconstruct_F(zero, zero, zero, U_bc=bc_dot, mesh_data=mesh_data)
        boundary_gradient = pressure_gradient(jnp.zeros_like(guess), p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        right_hand_side = (
            -divergence_velocity_flux(force, mesh_data=mesh_data)
            - mesh_data["face_divergence"] @ lift_dot
            + divergence_velocity_flux(boundary_gradient, mesh_data=mesh_data)
        )
        pressure, ok_pressure, _ = cell_pressure_solve(right_hand_side, guess, mesh_data=mesh_data)

        def report_failure(_):
            jax.debug.print(
                "PRESSURE_RECOVERY_FAIL t={t:.8e}: velocity_projection={u} endpoint_pressure={p}",
                t=time_n,
                u=ok_velocity,
                p=ok_pressure,
                ordered=True,
            )

        jax.lax.cond(~(ok_velocity & ok_pressure), report_failure, lambda _: None, None)
        return normalise_pressure(pressure, mesh_data=mesh_data), ok_velocity & ok_pressure

    # ===========================================================================================================================================================
    # Read the endpoint pressure
    # Use the stored pressure when available; otherwise recover it from the state.
    # ===========================================================================================================================================================
    # Use stored endpoint pressure, or recover it for an older state layout.
    def endpoint_pressure(state):
        """Use stored endpoint pressure, or recover it for an older state layout.
    State entries follow the state layout documented at the top of this file.
    """
        if len(state) > 21:
            return state[3]
        time_n = state[19] if len(state) > 19 else jnp.asarray(0.0)
        pressure, _ = recover_pressure(
            jnp.stack(state[:3], axis=1), state[4],
            jnp.stack(state[5:14], axis=1).reshape(Ncells, 3, 3), state[15], time_n, state[3]
        )
        return pressure

    # Advance the retained momentum/polymer stage path.
    def momentum_stage(F, u_base, v_base, w_base, p_old, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, An, eigvals_A, R_A, beta,
                       Re, Wi, dt, i, v_cache, time_n=0.0, *, mesh_data=None,):
        """Advance the retained momentum/polymer stage path.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        if mesh_data is None:
            mesh_data = operators
        _, extensibility_limit, _, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        diffusion_strength = beta / (Re * schmidt_number) if ENABLE_DIFFUSION else 0.0
        A_inv_velocity = mesh_data["A_inv_velocity"]
        velocity_dirichlet_faces = mesh_data["velocity_dirichlet_faces"]
        velocity_neumann_faces = mesh_data["velocity_neumann_faces"]
        U0 = jnp.stack((u_base, v_base, w_base), axis=1)
        U_bc0 = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        U_bc1 = jnp.stack(velocity_bcs(time_n + gamma * dt, mesh_data=mesh_data), axis=1)
        U_bc2 = jnp.stack(velocity_bcs(time_n + dt, mesh_data=mesh_data), axis=1)
        Psi0 = jnp.stack((psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33), axis=1)

        h = gamma * dt
        nu = beta / Re

        # Quadratic viscous boundary contribution
        B = laplacian_momentum_quadratic(jnp.zeros_like(U0), U_bc1, mesh_data=mesh_data)

        B2 = B if INLET_RAMP_TIME <= 0.0 else laplacian_momentum_quadratic(jnp.zeros_like(U0), U_bc2, mesh_data=mesh_data)

        # Explicit momentum RHS at n
        E0 = (
            (-divergence_advection(F, A_inv_velocity, U0, U_bc0, velocity_dirichlet_faces, velocity_neumann_faces, jnp.zeros((Nfaces, 3)), mesh_data=mesh_data)
                if USE_MOMENTUM_CONVECTION else jnp.zeros_like(U0))
            + ((1.0 - beta) / (Re * Wi)) * jnp.stack(div_tau(Psi0.reshape(Ncells, 3, 3), An, mesh_data=mesh_data), axis=1)
            + pressure_drive  # PRESSURE DRIVE: explicit ARS stage n.
        )

        Gp_old = pressure_gradient(p_old, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        # ===================== STAGE 1 =====================

        Psi1, A1, eig1, R1, f1, K1, Tk1, Tf1, gk1, gf1, ok1 = fene_stage1(F, u_base, v_base, w_base, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33,
                                                                          An, eigvals_A, R_A, dt, Wi, extensibility_limit, i, U_bc=U_bc0, mesh_data=mesh_data,)

        rhs1 = U0 + h * (E0 + nu * B - Gp_old)

        U_pred1, _ = momentum_predictor(rhs1, U0, h, mesh_data=mesh_data)
        U1, p1, F1, Gp1, v1, linear_ok1 = coupled_pressure_correction(U_pred1, h, p_old,  # Known pressure reference; the correction is an increment.
                                                                v_cache, U0, F, U_bc_pred=U_bc1, U_bc_ref=U_bc0, pressure_step=h, return_status=True, mesh_data=mesh_data,)

        I1 = nu * laplacian_momentum_quadratic(U1, U_bc1, mesh_data=mesh_data)

        # Explicit momentum RHS at stage 1
        E1 = ((-divergence_advection(F1, A_inv_velocity, U1, U_bc1, velocity_dirichlet_faces, velocity_neumann_faces, jnp.zeros((Nfaces, 3)), mesh_data=mesh_data)
                if USE_MOMENTUM_CONVECTION else jnp.zeros_like(U1))
            + ((1.0 - beta) / (Re * Wi)) * jnp.stack(div_tau(Psi1, A1, mesh_data=mesh_data), axis=1)
            + pressure_drive  # PRESSURE DRIVE: explicit ARS stage 1.
        )

        # ===================== STAGE 2 =====================

        Psi2, A2, eig2, R2, f2, K2, Tk2, Tf2, gk2, gf2, ok2 = fene_stage2(F1, U1[:, 0], U1[:, 1], U1[:, 2], Psi0, Psi1, A1, eig1, R1, f1, K1, 
                                                                          dt, Wi, extensibility_limit, i, U_bc=U_bc1, mesh_data=mesh_data)

        rhs2 = U0 + dt * (delta * E0 + (1.0 - delta) * E1 + (1.0 - gamma) * I1 - Gp_old) + h * nu * B2

        U_pred2, _ = momentum_predictor(rhs2, U1, h, mesh_data=mesh_data)

        U2, p_weighted, F2, Gp_weighted, v2, linear_ok2 = coupled_pressure_correction(U_pred2, h, p_old, v1, U0, F, U_bc_pred=U_bc2, U_bc_ref=U_bc0, 
                                                                                      pressure_step=dt, return_status=True, mesh_data=mesh_data)
        # Exact individual ARS stage pressure, if needed for stage diagnostics:
        p2 = (p_weighted - (1.0 - gamma) * p1) / gamma
        Gp2 = (Gp_weighted - (1.0 - gamma) * Gp1) / gamma
        # Return Q2 for the existing cache; timestep recovers physical endpoint
        # pressure separately. Internal stage/Butcher pressures are unchanged.

        diagnostics = (Tk1, Tf1, gk1, gf1, ok1, Tk2, Tf2, gk2, gf2, ok2, linear_ok1, linear_ok2)

        return (U2[:, 0], U2[:, 1], U2[:, 2], p_weighted, F2, Psi2, A2, eig2, R2, tau_stress(A2, extensibility_limit, i), diagnostics, v2)

    # Evaluate polymer force, optional momentum advection and imposed forcing.
    @mesh_jit
    def explicitMomentum(U, F, Psi, A, Ubc, *, mesh_data=None):
        """Evaluate polymer force, optional momentum advection and imposed forcing. Both polymer stress and advection are explicit in the momentum solve.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = (solvent_viscosity / (solvent_viscosity + polymer_viscosity))
        diffusion_strength = (solvent_viscosity_ratio / (reynolds_number * schmidt_number)) if ENABLE_DIFFUSION else 0.0
        if not STOKES_FLOW:
            value = ((1.0 - solvent_viscosity_ratio) / (reynolds_number * weissenberg_number)) * jnp.stack(div_tau(Psi, A, mesh_data=mesh_data), axis=1) 
        else:
            value = ((1.0 - solvent_viscosity_ratio) / (weissenberg_number)) * jnp.stack(div_tau(Psi, A, mesh_data=mesh_data), axis=1) 
        if USE_MOMENTUM_CONVECTION and not STOKES_FLOW:
            value = value - divergence_advection(F, mesh_data["A_inv_velocity"], U, Ubc, mesh_data["velocity_dirichlet_faces"], 
                                                 mesh_data["velocity_neumann_faces"], mesh_data=mesh_data,)
        return value + (reynolds_number * pressure_drive if STOKES_FLOW else pressure_drive)

    # Recover endpoint pressure from the independent face momentum balance.
    @mesh_jit
    def recoverFacePressure(U, F, W, Psi, A, time_n, guess, *, mesh_data=None):
        """Recover endpoint pressure from the independent face momentum balance."""
        boundary_velocity = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        H = explicitMomentum(U, F, Psi, A, boundary_velocity, mesh_data=mesh_data)
        H = H + momentum_viscosity(U, boundary_velocity, mesh_data=mesh_data)
        value = faceAverage(H, mesh_data=mesh_data) + faceWeighted(U, mesh_data=mesh_data) - face_drag(W, mesh_data=mesh_data)
        # Fixed velocity faces use their physical prescribed derivative.
        bcDot = jax.jvp(lambda t: jnp.stack(velocity_bcs(t, mesh_data=mesh_data), axis=1), (time_n,), (jnp.ones_like(time_n),))[1]
        value = faceBoundary(value, bcDot, mesh_data=mesh_data)
        face_area_vectors = mesh_data["Sf"]
        lift = facePressure(jnp.zeros_like(guess), mesh_data["p_bc"], mesh_data=mesh_data)
        right_hand_side = -(mesh_data["face_divergence"] @ jnp.sum((value - lift) * face_area_vectors, axis=1))
        return compactPressure(right_hand_side, guess, mesh_data=mesh_data)
    return (endpoint_pressure, explicitMomentum, momentum_stage, recoverFacePressure, recover_pressure,)


def build_face_momentum_setup(Ncells, Re, coupled_boundary, jnp, np, sp, steady_csr):
    # Build the face momentum coefficients from the velocity matrices.
    def buildFaceMomentum(mesh):
        """Build the face momentum coefficients from the velocity matrices."""
        diagonal = []
        for op in mesh["velocity_operators_gpu"]:
            a = op["L"]
            matrix = sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)
            diagonal.append(-(1.0 / Re) * matrix.diagonal())
        diagonal = jnp.asarray(np.column_stack(diagonal))
        faceDiagonal = jnp.stack([mesh["coefficient_face_matrices"][j] @ diagonal[:, j] for j in range(3)], axis=1)
        result = dict(momentumDiagonal=diagonal, faceDiagonal=faceDiagonal)
        if coupled_boundary:
            patch = steady_csr(mesh["velocity_boundary"]["L"])
            rows = np.arange(Ncells)
            block = np.zeros((Ncells, 3, 3))
            for i in range(3):
                for j in range(3):
                    block[:, i, j] = -(1.0 / Re) * np.asarray(patch[3 * rows + i, 3 * rows + j]).ravel()
            for j in range(3):
                block[:, j, j] += np.asarray(diagonal[:, j])
            faceBlock = jnp.stack([jnp.stack([mesh["coefficient_face_matrices"][i] @ jnp.asarray(block[:, i, j]) for j in range(3)], axis=1) for i in range(3)], axis=1,)
            off_diagonal = np.asarray(faceBlock).copy()
            off_diagonal[:, np.arange(3), np.arange(3)] = 0.0
            normal = np.asarray(mesh["normals_oriented_unit"])
            fixed = np.asarray(mesh["slip_faces"] | mesh["symmetry_faces"])
            tilted = fixed & (np.sort(np.abs(normal), axis=1)[:, -2] > 1e-12)
            blockFaces = np.flatnonzero(np.any(off_diagonal != 0.0, axis=(1, 2)) | tilted)
            result.update(
                blockFaces=jnp.asarray(blockFaces),
                momentumBlock=jnp.asarray(block),
                faceBlock=faceBlock,
                momentumDiagonal=jnp.diagonal(jnp.asarray(block), axis1=1, axis2=2),
                faceDiagonal=jnp.diagonal(faceBlock, axis1=1, axis2=2),
            )
        return result
    return (buildFaceMomentum,)
