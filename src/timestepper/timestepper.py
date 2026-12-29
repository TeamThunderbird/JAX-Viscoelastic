# Numerical functions and setup moved from the supplied solver.

def build_adaptive_timestep(CFL_max, ENABLE_DIFFUSION, L, Ncells, PSEUDO_2D, USE_CFL_DT, USE_ELASTIC_CFL, USE_EXTENSIBILITY_DT, USE_FENE_DT,
    USE_GAP_RATIO_REJECTION, USE_IMPLICIT_POLYMER, USE_LAMBDA_DT, USE_MOMENTUM_CONVECTION, dt_max, eps, jax, jnp, lambda_growth_max, mesh_jit,
    operators):
    # Propose a timestep from the enabled transport and polymer limits.
    @mesh_jit
    def adaptive_dt(state, An_prev, dt_prev, dt, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        N_safe = mesh_data["N_safe"]
        cell_volumes = mesh_data["cell_volumes"]
        is_connected = mesh_data["is_connected"]
        owners = mesh_data["owners"]
        F = state[4]
        An = state[15]

        # ---------- CFL ----------
        absF = jnp.abs(F) * mesh_data["active_faces"]

        flux_sum = jax.ops.segment_sum(absF, owners, num_segments=Ncells) + jax.ops.segment_sum(absF * is_connected, N_safe, num_segments=Ncells)

        advection_rate_max = jnp.max(0.5 * flux_sum / cell_volumes)

        if USE_ELASTIC_CFL:
            trace_cfl = jnp.trace(An, axis1=1, axis2=2)
            gap_cfl = jnp.maximum(extensibility_limit**2 - trace_cfl, eps)
            f_cfl = (extensibility_limit**2 - 3.0) / gap_cfl
            lam = state[16]
            speed2 = (
                ((1.0 - solvent_viscosity_ratio) / (reynolds_number * weissenberg_number))
                * f_cfl
                * (lam[:, -1] + 0.5 * (lam[:, -1] - lam[:, 0]) ** 2 / gap_cfl)
            )
            # The implicit solvent Laplacian damps the shortest elastic modes.
            # For this ARS split, dt*c^2/nu <= 2 is stable in the Maxwell control.
            dt_elastic_damped = CFL_max * (solvent_viscosity_ratio / reynolds_number) / jnp.maximum(jnp.max(speed2), 1e-30)
            speed = jnp.sqrt(jnp.maximum(speed2, 0.0))
            face_speed = jnp.where(is_connected, jnp.maximum(speed[owners], speed[N_safe]), speed[owners])
            wave_flux = face_speed * jnp.linalg.norm(mesh_data["Sf"], axis=1) * mesh_data["active_faces"]
            if PSEUDO_2D:
                wave_flux = jnp.where(mesh_data["pseudo_2d_faces"], 0.0, wave_flux)
            flux_sum = (
                flux_sum
                + jax.ops.segment_sum(wave_flux, owners, num_segments=Ncells)
                + jax.ops.segment_sum(wave_flux * is_connected, N_safe, num_segments=Ncells)
            )
        cfl_rate_max = jnp.max(0.5 * flux_sum / cell_volumes)

        dt_cfl = CFL_max / jnp.maximum(cfl_rate_max, 1e-12)
        if USE_ELASTIC_CFL and USE_IMPLICIT_POLYMER and not USE_MOMENTUM_CONVECTION:
            dt_advection = CFL_max / jnp.maximum(advection_rate_max, 1e-12)
            dt_cfl = jnp.minimum(dt_advection, jnp.maximum(dt_cfl, dt_elastic_damped))

        # ---------- FENE ----------
        trace = jnp.trace(An, axis1=1, axis2=2)
        trace_prev = jnp.trace(An_prev, axis1=1, axis2=2)

        approach_rate = jnp.maximum((trace - trace_prev) / dt_prev, 0.0)

        dt_fene = 0.50 * jnp.min(jnp.maximum(trace, 3.0) / jnp.maximum(approach_rate, 1e-12))

        gap = jnp.maximum(extensibility_limit**2 - trace, 1e-12)

        dt_L = 0.50 * jnp.min(gap / jnp.maximum(approach_rate, 1e-12))

        dt_candidate = jnp.minimum(
            jnp.where(USE_CFL_DT, dt_cfl, jnp.inf),
            jnp.minimum(jnp.where(USE_FENE_DT, dt_fene, jnp.inf), jnp.where(USE_EXTENSIBILITY_DT, dt_L, jnp.inf)),
        )
        if USE_CFL_DT or USE_FENE_DT or USE_EXTENSIBILITY_DT:
            dt_new = jnp.minimum(dt_max, jnp.minimum(dt_candidate, 2.0 * dt_prev))
        else:
            dt_new = jnp.minimum(dt_max, dt)

        return dt_new, dt_cfl, dt_fene, dt_L

    # Check the trial state and return the next retry timestep if needed.
    @jax.jit
    def accept_or_reject(state_old, state_new, dt_step):
        """Check the trial state and return the next retry timestep if needed."""
        lambda_old = jnp.max(state_old[16])
        lambda_new = jnp.max(state_new[16])

        lambda_growth = lambda_new / jnp.maximum(lambda_old, 1e-12)

        trace_old_max = jnp.max(jnp.trace(state_old[15], axis1=1, axis2=2))

        trace_new_max = jnp.max(jnp.trace(state_new[15], axis1=1, axis2=2))

        gap_old = L**2 - trace_old_max
        gap_new = L**2 - trace_new_max

        gap_ratio = gap_new / jnp.maximum(gap_old, 1e-12)

        finite = jnp.isfinite(lambda_growth) & jnp.isfinite(gap_ratio)

        accept = (
            finite
            & ((not USE_LAMBDA_DT) | (lambda_growth <= lambda_growth_max))
            & (gap_new > 0.0)
            & ((not USE_GAP_RATIO_REJECTION) | (gap_ratio >= 0.25))
        )

        lambda_reduction = 0.8 * lambda_growth_max / jnp.maximum(lambda_growth, 1e-12)

        gap_reduction = jnp.where(gap_ratio > 0.0, 0.8 * gap_ratio / 0.25, 0.25)

        reduction = jnp.minimum(jnp.where(USE_LAMBDA_DT, lambda_reduction, jnp.inf), jnp.where(USE_GAP_RATIO_REJECTION, gap_reduction, jnp.inf))
        reduction = jnp.clip(reduction, 0.1, 0.5)
        reduction = jnp.where(finite, reduction, 0.25)

        dt_retry = jnp.maximum(dt_step * reduction, 1e-12)

        return (accept, dt_retry, lambda_growth, gap_ratio)
    return (accept_or_reject, adaptive_dt,)


def build_timestepper(ENABLE_DIFFUSION, Ncells, STOKES_FLOW, USE_IMPLICIT_POLYMER, USE_OLIVEIRA, coupled_pressure_correction, delta,
    explicitMomentum, faceAverage, faceRhs, fene_stage1, fene_stage2, gamma, implicitPolymer, jax, jnp, momentum_predictor, momentum_stage,
    momentum_viscosity, normalise_pressure, operators, polymerMatrix, polymerValues, polymerVector, pressure_gradient, recoverFacePressure,
    recover_pressure, solveFaceStage, stokesFluidStage, stokesPolymerStage, tau_stress, velocity_bcs):
    # ===========================================================================================================================================================


    def timestep(state, i, dt, *, mesh_data=None, parameters=None):
        """Advance one timestep using the selected momentum/polymer formulation.
    Oliveira or implicit-polymer configurations use advanceStages; the existing
    explicit alternative remains below. Return the new state and stage diagnostics.
    """
        if mesh_data is None:
            mesh_data = operators
        if parameters is not None:
            mesh_data = dict(mesh_data, parameters=parameters)
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        if USE_OLIVEIRA or USE_IMPLICIT_POLYMER or STOKES_FLOW:
            return advanceStages(state, i, dt, mesh_data=mesh_data)
        (u, cached_velocity_correction, w, pressure, face_volume_flux, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A,) = state[:18]

        v_cache = state[18] if len(state) > 18 else jnp.zeros((Ncells, 3))
        time_n = state[19] if len(state) > 19 else jnp.asarray(0.0)
        pressure = normalise_pressure(pressure, mesh_data=mesh_data)
        p_avg_old = normalise_pressure(state[20] if len(state) > 20 else pressure, mesh_data=mesh_data)
        dt_old = state[21] if len(state) > 21 else jnp.asarray(0.0)

        u_new, v_new, w_new, p_new, F_new, Psi_new, A_new, eigvals_new, R_new, tau_new, diagnostics, v_cache_new = momentum_stage(face_volume_flux, u, 
                                                                                                                   cached_velocity_correction, w, p_avg_old, psi11, psi12,
                                                                                                                   psi13, psi21, psi22, psi23, psi31, psi32, psi33, An,
                                                                                                                   eigvals_A, R_A, solvent_viscosity_ratio, reynolds_number, 
                                                                                                                   weissenberg_number, dt, i, v_cache, time_n, 
                                                                                                                   mesh_data=mesh_data,)

        psi11_new = Psi_new[:, 0, 0]
        psi12_new = Psi_new[:, 0, 1]
        psi13_new = Psi_new[:, 0, 2]
        psi21_new = Psi_new[:, 1, 0]
        psi22_new = Psi_new[:, 1, 1]
        psi23_new = Psi_new[:, 1, 2]
        psi31_new = Psi_new[:, 2, 0]
        psi32_new = Psi_new[:, 2, 1]
        psi33_new = Psi_new[:, 2, 2]

        p_avg_new = p_new
        p_new, pressure_ok = recover_pressure(jnp.stack((u_new, v_new, w_new), axis=1), F_new, Psi_new, A_new, time_n + dt, pressure, mesh_data=mesh_data)

        def report_failure(_):
            jax.debug.print(
                "LINEAR_STATUS t={t:.8e}: stage1={s1} stage2={s2} pressure_recovery={p}",
                t=time_n + dt,
                s1=diagnostics[-2],
                s2=diagnostics[-1],
                p=pressure_ok,
                ordered=True,
            )

        jax.lax.cond(~(diagnostics[-2] & diagnostics[-1] & pressure_ok), report_failure, lambda _: None, None)
        diagnostics = diagnostics[:-1] + (diagnostics[-1] & pressure_ok,)
        state_new = (u_new, v_new, w_new, p_new, F_new, psi11_new, psi12_new, psi13_new, psi21_new, psi22_new, psi23_new, psi31_new, psi32_new, psi33_new,
                     tau_new, A_new, eigvals_new, R_new, v_cache_new, time_n + dt, p_avg_new, dt,)

        return state_new, diagnostics

    def advanceStokesStages(state, i, dt, *, mesh_data=None):
        """Advance the polymer RK stages with the Stokes constraint at each RK node."""
        Wi, L, _, _, _, _ = mesh_data["parameters"]
        U = jnp.stack(state[:3], axis=1)
        Psi = jnp.stack(state[5:14], axis=1).reshape(Ncells, 3, 3)
        A, eigenvalues, R = state[15:18]
        guesses = (U, state[3], state[18])
        t = state[19]
        h = gamma * dt
        bc1 = jnp.stack(velocity_bcs(t + h, mesh_data=mesh_data), axis=1)
        bc2 = jnp.stack(velocity_bcs(t + dt, mesh_data=mesh_data), axis=1)
        if USE_IMPLICIT_POLYMER:
            P = polymerVector(Psi)
            fluid1, P1, _, _, _, rhs1, diag1 = stokesPolymerStage(P, P, h, bc1, guesses, mesh_data=mesh_data)
            U1, p1, F1, _, v1, ok1 = fluid1
            known2 = P + dt * (1.0 - gamma) * rhs1
            fluid2, P2, A2, eigenvalues2, R2, _, diag2 = stokesPolymerStage(known2, P1, h, bc2, (U1, p1, v1), mesh_data=mesh_data)
            Psi1, Psi2 = polymerMatrix(P1), polymerMatrix(P2)
        else:
            bc0 = jnp.stack(velocity_bcs(t, mesh_data=mesh_data), axis=1)
            force0 = explicitMomentum(U, state[4], Psi, A, bc0, mesh_data=mesh_data)
            U0, p0, F0, _, v0, ok0 = stokesFluidStage(force0, h, bc0, guesses, mesh_data=mesh_data)
            Psi1, A1, eigenvalues1, R1, f1, K1, *diag1 = fene_stage1(
                F0, *U0.T, *Psi.reshape(Ncells, 9).T, A, eigenvalues, R, dt, Wi, L, i, U_bc=bc0, mesh_data=mesh_data)
            force1 = explicitMomentum(U0, F0, Psi1, A1, bc1, mesh_data=mesh_data)
            U1, p1, F1, _, v1, ok1 = stokesFluidStage(force1, h, bc1, (U0, p0, v0), mesh_data=mesh_data)
            ok1 = ok0 & ok1
            Psi2, A2, eigenvalues2, R2, _, _, *diag2 = fene_stage2(
                F1, *U1.T, Psi.reshape(Ncells, 9), Psi1, A1, eigenvalues1, R1, f1, K1, dt, Wi, L, i, U_bc=bc1, mesh_data=mesh_data)
            force2 = explicitMomentum(U1, F1, Psi2, A2, bc2, mesh_data=mesh_data)
            fluid2 = stokesFluidStage(force2, h, bc2, (U1, p1, v1), mesh_data=mesh_data)

        U2, p2, F2, W2, v2, ok2 = fluid2
        result = (*U2.T, p2, F2, *Psi2.reshape(Ncells, 9).T, tau_stress(A2, L, i),
                  A2, eigenvalues2, R2, v2, t + dt, p2, dt)
        if USE_OLIVEIRA:
            result = (*result, W2)
        return result, tuple(diag1) + tuple(diag2) + (ok1, ok2)

    # Advance both ARS222 stages and recover endpoint pressure.
    def advanceStages(state, i, dt, *, mesh_data=None):
        """Advance one full ARS222 timestep, explicitly following its two stages.

    Read the old solution and boundary values. Solve stage-one momentum,
    then stage-one polymer transport/relaxation. Evaluate its stress and
    assemble stage two from the ARS coefficients. Solve stage-two momentum
    and polymer equations, recover endpoint pressure, and store the state.
    Both Oliveira and ordinary pressure-correction branches remain present.
    The explicit-polymer branches and their original checks remain present.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    State entries follow the state layout documented at the top of this file.
    """
        if mesh_data is None:
            mesh_data = operators
        if STOKES_FLOW:
            return advanceStokesStages(state, i, dt, mesh_data=mesh_data)
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        cell_count = Ncells
        # Read the saved state explicitly; the tuple layout remains unchanged.
        endpoint_pressure_initial = state[3]
        conformation_initial = state[15]
        eigenvalues_initial = state[16]
        eigenvectors_initial = state[17]
        velocity_correction_initial = state[18]
        velocity_initial = jnp.stack(state[:3], axis=1)
        volume_flux_initial = state[4]
        log_conformation_initial = jnp.stack(state[5:14], axis=1).reshape(cell_count, 3, 3)
        time_at_start = state[19]
        previous_stage_average_pressure = normalise_pressure(state[20], mesh_data=mesh_data)
        implicit_stage_dt = gamma * dt
        boundary_velocity_initial = jnp.stack(velocity_bcs(time_at_start, mesh_data=mesh_data), axis=1)
        boundary_velocity_stage_1 = jnp.stack(velocity_bcs(time_at_start + implicit_stage_dt, mesh_data=mesh_data), axis=1)
        boundary_velocity_stage_2 = jnp.stack(velocity_bcs(time_at_start + dt, mesh_data=mesh_data), axis=1)
        explicit_momentum_initial = explicitMomentum(velocity_initial, volume_flux_initial, log_conformation_initial, conformation_initial, boundary_velocity_initial, mesh_data=mesh_data)
        if not USE_IMPLICIT_POLYMER:
            explicit_polymer_stage_1 = fene_stage1(volume_flux_initial, *velocity_initial.T, *log_conformation_initial.reshape(cell_count, 9).T,
                                                   conformation_initial, eigenvalues_initial, eigenvectors_initial, dt, weissenberg_number,
                                                   extensibility_limit, i, U_bc=boundary_velocity_initial, mesh_data=mesh_data,)
        # STAGE 1: solve momentum and continuity using the old polymer stress.
        known_velocity_stage_1 = velocity_initial + implicit_stage_dt * explicit_momentum_initial
        if USE_OLIVEIRA:
            face_velocity_initial = state[22]
            known_face_velocity_stage_1 = face_velocity_initial + implicit_stage_dt * faceAverage(explicit_momentum_initial, mesh_data=mesh_data)
            velocity_stage_1, pressure_stage_1, volume_flux_stage_1, face_velocity_stage_1, velocity_correction_stage_1, fluid_stage_1_ok = (
                solveFaceStage(known_velocity_stage_1, known_face_velocity_stage_1, implicit_stage_dt, previous_stage_average_pressure,
                               velocity_initial, velocity_correction_initial, boundary_velocity_stage_1, mesh_data=mesh_data,))
        else:
            viscous_boundary_stage_1 = momentum_viscosity(jnp.zeros_like(velocity_initial), boundary_velocity_stage_1, mesh_data=mesh_data)
            stage_scale = implicit_stage_dt

            momentum_rhs_stage_1 = known_velocity_stage_1 + stage_scale * (viscous_boundary_stage_1
                                   - pressure_gradient(previous_stage_average_pressure, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data))
            predicted_velocity_stage_1 = momentum_predictor(momentum_rhs_stage_1, velocity_initial, implicit_stage_dt, mesh_data=mesh_data)[0]

            (velocity_stage_1, pressure_stage_1, volume_flux_stage_1, pressure_gradient_stage_1, velocity_correction_stage_1, fluid_stage_1_ok,
            ) = coupled_pressure_correction(predicted_velocity_stage_1, implicit_stage_dt, previous_stage_average_pressure, velocity_correction_initial,
                                            velocity_initial, volume_flux_initial, U_bc_pred=boundary_velocity_stage_1, U_bc_ref=boundary_velocity_initial,
                                            pressure_step=implicit_stage_dt, return_status=True, mesh_data=mesh_data,)
        # STAGE 1: solve polymer transport, stretching and relaxation.
        if USE_IMPLICIT_POLYMER:
            log_components_initial = polymerVector(log_conformation_initial)
            (log_components_stage_1, conformation_stage_1, eigenvalues_stage_1, eigenvectors_stage_1, polymer_rhs_stage_1, polymer_stage_1_ok, polymer_stage_1_error,
            ) = implicitPolymer(log_components_initial, log_components_initial, velocity_stage_1, volume_flux_stage_1, boundary_velocity_stage_1, implicit_stage_dt,
                                mesh_data=mesh_data,)
            log_conformation_stage_1 = polymerMatrix(log_components_stage_1)
            maximum_trace_stage_1 = jnp.max(jnp.sum(eigenvalues_stage_1, axis=1))
            maximum_initial_trace = jnp.max(jnp.trace(conformation_initial, axis1=1, axis2=2))

            polymer_diagnostics_stage_1 = (maximum_initial_trace, maximum_trace_stage_1, extensibility_limit * extensibility_limit - maximum_initial_trace,
                                           extensibility_limit * extensibility_limit - maximum_trace_stage_1, polymer_stage_1_ok,)
        else:
            (log_conformation_stage_1, conformation_stage_1, eigenvalues_stage_1, eigenvectors_stage_1, f1, K1, *polymer_diagnostics_stage_1,) = explicit_polymer_stage_1
        # Evaluate stage-one momentum directly from log-conformation and conformation.
        explicit_momentum_stage_1 = explicitMomentum(
            velocity_stage_1, volume_flux_stage_1, log_conformation_stage_1, conformation_stage_1, boundary_velocity_stage_1, mesh_data=mesh_data
        )
        viscous_momentum_stage_1 = momentum_viscosity(velocity_stage_1, boundary_velocity_stage_1, mesh_data=mesh_data)
        pressure_gradient_stage_1 = pressure_gradient(pressure_stage_1, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        if not USE_IMPLICIT_POLYMER:
            explicit_polymer_stage_2 = fene_stage2(volume_flux_stage_1, *velocity_stage_1.T, log_conformation_initial.reshape(cell_count, 9),
                                                   log_conformation_stage_1, conformation_stage_1, eigenvalues_stage_1, eigenvectors_stage_1, f1, K1, dt, weissenberg_number,
                                                   extensibility_limit, i, U_bc=boundary_velocity_stage_1, mesh_data=mesh_data,)
        # STAGE 2: form ARS222 combinations, then solve momentum and continuity.
        if USE_OLIVEIRA:
            known_velocity_stage_2 = (
                velocity_initial + dt * (
                    delta * explicit_momentum_initial
                    + (1.0 - delta) * explicit_momentum_stage_1
                    + (1.0 - gamma) * (viscous_momentum_stage_1 - pressure_gradient_stage_1)
                )
            )
            known_face_velocity_stage_2 = face_velocity_initial + dt * (
                delta * faceAverage(explicit_momentum_initial, mesh_data=mesh_data)
                + (1.0 - delta) * faceAverage(explicit_momentum_stage_1, mesh_data=mesh_data)
                + (1.0 - gamma)
                * faceRhs(velocity_stage_1, face_velocity_stage_1, pressure_stage_1, boundary_velocity_stage_1, mesh_data=mesh_data)
            )
            velocity_stage_2, pressure_stage_2, volume_flux_stage_2, face_velocity_stage_2, velocity_correction_stage_2, fluid_stage_2_ok = (
                solveFaceStage(known_velocity_stage_2, known_face_velocity_stage_2, implicit_stage_dt, previous_stage_average_pressure,
                    velocity_stage_1, velocity_correction_stage_1, boundary_velocity_stage_2, mesh_data=mesh_data,))
            stage_average_pressure = (1.0 - gamma) * pressure_stage_1 + gamma * pressure_stage_2
        else:
            viscous_boundary_stage_2 = momentum_viscosity(jnp.zeros_like(velocity_initial), boundary_velocity_stage_2, mesh_data=mesh_data)
            momentum_rhs_stage_2 = (
                velocity_initial
                + dt * (
                    delta * explicit_momentum_initial
                    + (1.0 - delta) * explicit_momentum_stage_1
                    + (1.0 - gamma) * viscous_momentum_stage_1
                    - pressure_gradient(previous_stage_average_pressure, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data))
                + implicit_stage_dt * viscous_boundary_stage_2
            )
            predicted_velocity_stage_2 = momentum_predictor(momentum_rhs_stage_2, velocity_stage_1, implicit_stage_dt, mesh_data=mesh_data)[0]

            (velocity_stage_2, stage_average_pressure, volume_flux_stage_2, pressure_gradient_stage_2, velocity_correction_stage_2, fluid_stage_2_ok,
            ) = coupled_pressure_correction(predicted_velocity_stage_2, implicit_stage_dt, previous_stage_average_pressure, velocity_correction_stage_1,
                velocity_initial, volume_flux_initial, U_bc_pred=boundary_velocity_stage_2, U_bc_ref=boundary_velocity_initial,
                pressure_step=dt, return_status=True, mesh_data=mesh_data,)
        # STAGE 2: solve the polymer equation with the stage-two velocity and flux.
        if USE_IMPLICIT_POLYMER:
            known_log_components_stage_2 = log_components_initial + dt * (1.0 - gamma) * polymer_rhs_stage_1
            (log_components_stage_2, conformation_stage_2, eigenvalues_stage_2, eigenvectors_stage_2, polymer_rhs_stage_2, polymer_stage_2_ok, 
             polymer_stage_2_error,) = implicitPolymer(known_log_components_stage_2, log_components_stage_1, velocity_stage_2, volume_flux_stage_2, 
                                                       boundary_velocity_stage_2, implicit_stage_dt, mesh_data=mesh_data,)
            log_conformation_stage_2 = polymerMatrix(log_components_stage_2)
            known_conformation_stage_2, known_eigenvalues_stage_2, known_eigenvectors_stage_2 = polymerValues(known_log_components_stage_2)
            maximum_known_trace_stage_2 = jnp.max(jnp.sum(known_eigenvalues_stage_2, axis=1))
            maximum_trace_stage_2 = jnp.max(jnp.sum(eigenvalues_stage_2, axis=1))
            polymer_diagnostics_stage_2 = (maximum_known_trace_stage_2, maximum_trace_stage_2, extensibility_limit * extensibility_limit - maximum_known_trace_stage_2,
                extensibility_limit * extensibility_limit - maximum_trace_stage_2, polymer_stage_2_ok,)
        else:
            (log_conformation_stage_2, conformation_stage_2, eigenvalues_stage_2, eigenvectors_stage_2, f2, K2, *polymer_diagnostics_stage_2,) = explicit_polymer_stage_2
        # ENDPOINT: recover physical pressure.
        polymer_stress_stage_2 = tau_stress(conformation_stage_2, extensibility_limit, i)

        if USE_OLIVEIRA:
            pressure_stage_2, pressure_recovery_ok = recoverFacePressure(velocity_stage_2, volume_flux_stage_2, face_velocity_stage_2, log_conformation_stage_2, 
                                                                         conformation_stage_2, time_at_start + dt, endpoint_pressure_initial, mesh_data=mesh_data)
        else:
            pressure_stage_2, pressure_recovery_ok = recover_pressure(velocity_stage_2, volume_flux_stage_2, log_conformation_stage_2, conformation_stage_2,
                                                                      time_at_start + dt, endpoint_pressure_initial, mesh_data=mesh_data)
        result = (*velocity_stage_2.T, pressure_stage_2, volume_flux_stage_2, *log_conformation_stage_2.reshape(cell_count, 9).T, polymer_stress_stage_2,
                  conformation_stage_2, eigenvalues_stage_2, eigenvectors_stage_2, velocity_correction_stage_2, time_at_start + dt, stage_average_pressure, dt,)
        if USE_OLIVEIRA:
            result = result + (face_velocity_stage_2,)
        return result, tuple(polymer_diagnostics_stage_1) + tuple(polymer_diagnostics_stage_2) + (fluid_stage_1_ok, fluid_stage_2_ok & pressure_recovery_ok,)

    # Fixed-step trajectory for differentiation; the adaptive driver remains unchanged.
    def fixed_run(state, dt, steps, *, mesh_data=None, parameters=None):
        """Run a fixed number of constant-dt steps with lax.scan for backpropagation.

    Optional parameters replace the physical parameter array. Refresh the
    initial stress with those parameters before advancing. This function
    leaves the separate adaptive production driver intact.
    State entries follow the state layout documented at the top of this file.
    """
        if mesh_data is None:
            mesh_data = operators
        if parameters is not None:
            mesh_data = dict(mesh_data, parameters=parameters)

        state = (*state[:14], tau_stress(state[15], mesh_data["parameters"][1], 0), *state[15:])

        def step(state, i):
            state, diagnostics = timestep(state, i, dt, mesh_data=mesh_data)
            return state, diagnostics

        return jax.lax.scan(step, state, jnp.arange(steps))
    return (advanceStages, advanceStokesStages, fixed_run, timestep,)
