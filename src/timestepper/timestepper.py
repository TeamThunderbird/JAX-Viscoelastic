"""ARS222 stages, adaptive timestep proposals and trial-state acceptance."""
import jax
import jax.numpy as jnp


def build_timestepper(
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
    *, ENABLE_DIFFUSION=False,
):
    #==============================================================================================================
    #ARS222 stage selection
    #==============================================================================================================
    def timestep(state, i, dt, *, mesh_data=None, parameters=None):
        if mesh_data is None:
            mesh_data = operators
        if parameters is not None:
            mesh_data = dict(mesh_data, parameters=parameters)
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        if USE_OLIVEIRA or USE_IMPLICIT_POLYMER:
            return advanceStages(state, i, dt, mesh_data=mesh_data)
        u, v, w, p, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A = state[:18]

        v_cache = state[18] if len(state) > 18 else jnp.zeros((Ncells, 3))
        time_n = state[19] if len(state) > 19 else jnp.asarray(0.0)
        p = normalise_pressure(p, mesh_data=mesh_data)
        p_avg_old = normalise_pressure(state[20] if len(state) > 20 else p, mesh_data=mesh_data)
        dt_old = state[21] if len(state) > 21 else jnp.asarray(0.0)

        u_new, v_new, w_new, p_new, F_new, Psi_new, A_new, eigvals_new, R_new, tau_new, diagnostics, v_cache_new = momentum_stage(F, u,
            v, w, p_avg_old, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A, beta, Re, Wi, dt,
            i, v_cache, time_n, mesh_data=mesh_data)

        psi11_new = Psi_new[:,0,0]
        psi12_new = Psi_new[:,0,1]
        psi13_new = Psi_new[:,0,2]
        psi21_new = Psi_new[:,1,0]
        psi22_new = Psi_new[:,1,1]
        psi23_new = Psi_new[:,1,2]
        psi31_new = Psi_new[:,2,0]
        psi32_new = Psi_new[:,2,1]
        psi33_new = Psi_new[:,2,2]

        p_avg_new = p_new
        p_new, pressure_ok = recover_pressure(jnp.stack((u_new, v_new, w_new), axis=1), F_new, tau_new, time_n + dt, p, mesh_data=mesh_data)

        def report_failure(_):
            jax.debug.print("LINEAR_STATUS t={t:.8e}: stage1={s1} stage2={s2} pressure_recovery={p}", t=time_n + dt, s1=diagnostics[-2],
                s2=diagnostics[-1], p=pressure_ok, ordered=True)

        jax.lax.cond(~(diagnostics[-2] & diagnostics[-1] & pressure_ok), report_failure, lambda _: None, None)
        diagnostics = diagnostics[:-1] + (diagnostics[-1] & pressure_ok,)
        state_new = (
            u_new,
            v_new,
            w_new,
            p_new,
            F_new,
            psi11_new,
            psi12_new,
            psi13_new,
            psi21_new,
            psi22_new,
            psi23_new,
            psi31_new,
            psi32_new,
            psi33_new,
            tau_new,
            A_new,
            eigvals_new,
            R_new,
            v_cache_new,
            time_n + dt,
            p_avg_new,
            dt,
        )

        return state_new, diagnostics


    #==============================================================================================================
    #Adaptive timestep controls
    #==============================================================================================================
    @mesh_jit
    def adaptive_dt(state, An_prev, dt_prev, dt, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        N_safe = mesh_data['N_safe']
        cell_volumes = mesh_data['cell_volumes']
        is_connected = mesh_data['is_connected']
        owners = mesh_data['owners']
        F = state[4]
        An = state[15]

        # ---------- CFL ----------
        absF = jnp.abs(F)*mesh_data['active_faces']

        flux_sum = jax.ops.segment_sum(absF, owners, num_segments=Ncells) + jax.ops.segment_sum(absF*is_connected, N_safe, num_segments=Ncells)

        advection_rate_max = jnp.max(0.5*flux_sum/cell_volumes)

        if USE_ELASTIC_CFL:
            trace_cfl = jnp.trace(An, axis1=1, axis2=2)
            gap_cfl = jnp.maximum(L**2 - trace_cfl, eps)
            f_cfl = (L**2 - 3.0)/gap_cfl
            lam = state[16]
            speed2 = ((1.0 - beta)/(Re*Wi))*f_cfl*(lam[:,-1] + 0.5*(lam[:,-1] - lam[:,0])**2/gap_cfl)
            # The implicit solvent Laplacian damps the shortest elastic modes.
            # For this ARS split, dt*c^2/nu <= 2 is stable in the Maxwell control.
            dt_elastic_damped = CFL_max*(beta/Re)/jnp.maximum(jnp.max(speed2), 1e-30)
            speed = jnp.sqrt(jnp.maximum(speed2, 0.0))
            face_speed = jnp.where(is_connected, jnp.maximum(speed[owners], speed[N_safe]), speed[owners])
            wave_flux = face_speed*jnp.linalg.norm(mesh_data['Sf'], axis=1)*mesh_data['active_faces']
            if PSEUDO_2D:
                wave_flux = jnp.where(mesh_data['pseudo_2d_faces'], 0.0, wave_flux)
            flux_sum = (
                flux_sum
                + jax.ops.segment_sum(wave_flux, owners, num_segments=Ncells)
                + jax.ops.segment_sum(wave_flux*is_connected, N_safe, num_segments=Ncells)
            )
        cfl_rate_max = jnp.max(0.5*flux_sum/cell_volumes)

        dt_cfl = CFL_max/jnp.maximum(cfl_rate_max, 1e-12)
        if USE_ELASTIC_CFL and USE_IMPLICIT_POLYMER and not USE_MOMENTUM_CONVECTION:
            dt_advection = CFL_max/jnp.maximum(advection_rate_max, 1e-12)
            dt_cfl = jnp.minimum(dt_advection, jnp.maximum(dt_cfl, dt_elastic_damped))

        # ---------- FENE ----------
        trace = jnp.trace(An, axis1=1, axis2=2)
        trace_prev = jnp.trace(An_prev, axis1=1, axis2=2)

        approach_rate = jnp.maximum((trace - trace_prev)/dt_prev, 0.0)

        dt_fene = 0.50*jnp.min(jnp.maximum(trace, 3.0)/jnp.maximum(approach_rate, 1e-12))

        gap = jnp.maximum(L**2 - trace, 1e-12)

        dt_L = 0.50*jnp.min(gap/jnp.maximum(approach_rate, 1e-12))

        dt_candidate = jnp.minimum(
            jnp.where(USE_CFL_DT, dt_cfl, jnp.inf),
            jnp.minimum(jnp.where(USE_FENE_DT, dt_fene, jnp.inf), jnp.where(USE_EXTENSIBILITY_DT, dt_L, jnp.inf))
        )
        if USE_CFL_DT or USE_FENE_DT or USE_EXTENSIBILITY_DT:
            dt_new = jnp.minimum(dt_max, jnp.minimum(dt_candidate, 2.0*dt_prev))
        else:
            dt_new = jnp.minimum(dt_max, dt)

        return dt_new, dt_cfl, dt_fene, dt_L


    @jax.jit
    def accept_or_reject(state_old, state_new, dt_step):

        lambda_old = jnp.max(state_old[16])
        lambda_new = jnp.max(state_new[16])

        lambda_growth = lambda_new/jnp.maximum(lambda_old, 1e-12)

        trace_old_max = jnp.max(jnp.trace(state_old[15], axis1=1, axis2=2))

        trace_new_max = jnp.max(jnp.trace(state_new[15], axis1=1, axis2=2))

        gap_old = L**2 - trace_old_max
        gap_new = L**2 - trace_new_max

        gap_ratio = gap_new/jnp.maximum(gap_old, 1e-12)

        finite = jnp.isfinite(lambda_growth) & jnp.isfinite(gap_ratio)

        accept = (
            finite
            & ((not USE_LAMBDA_DT) | (lambda_growth <= lambda_growth_max))
            & (gap_new > 0.0)
            & ((not USE_GAP_RATIO_REJECTION) | (gap_ratio >= 0.25))
        )

        lambda_reduction = 0.8*lambda_growth_max/jnp.maximum(lambda_growth, 1e-12)

        gap_reduction = jnp.where(gap_ratio > 0.0, 0.8*gap_ratio/0.25, 0.25)

        reduction = jnp.minimum(jnp.where(USE_LAMBDA_DT, lambda_reduction, jnp.inf), jnp.where(USE_GAP_RATIO_REJECTION, gap_reduction, jnp.inf))
        reduction = jnp.clip(reduction, 0.1, 0.5)
        reduction = jnp.where(finite, reduction, 0.25)

        dt_retry = jnp.maximum(dt_step*reduction, 1e-12)

        return (accept, dt_retry, lambda_growth, gap_ratio)


    #==============================================================================================================
    #Coupled ARS222 stages
    #==============================================================================================================
    def advanceStages(state, i, dt, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        n = Ncells
        U0 = jnp.stack(state[:3], axis=1)
        F0 = state[4]
        Psi0 = jnp.stack(state[5:14], axis=1).reshape(n, 3, 3)
        time_n = state[19]
        pold = normalise_pressure(state[20], mesh_data=mesh_data)
        h = gamma*dt
        bc0 = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        bc1 = jnp.stack(velocity_bcs(time_n + h, mesh_data=mesh_data), axis=1)
        bc2 = jnp.stack(velocity_bcs(time_n + dt, mesh_data=mesh_data), axis=1)
        E0 = explicitMomentum(U0, F0, state[14], bc0, mesh_data=mesh_data)
        if not USE_IMPLICIT_POLYMER:
            old1 = fene_stage1(F0, *U0.T, *Psi0.reshape(n, 9).T, state[15], state[16], state[17], dt, Wi, L, i, U_bc=bc0, mesh_data=mesh_data)
        knownU1 = U0 + h*E0
        if USE_OLIVEIRA:
            W0 = state[22]
            knownW1 = W0 + h*faceAverage(E0, mesh_data=mesh_data)
            U1, p1, F1, W1, v1, okFluid1 = solveFaceStage(knownU1, knownW1, h, pold, U0, state[18], bc1, mesh_data=mesh_data)
        else:
            boundary1 = momentum_viscosity(jnp.zeros_like(U0), bc1, mesh_data=mesh_data)
            rhs1 = knownU1 + h*(boundary1 - pressure_gradient(pold, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data))
            pred1 = momentum_predictor(rhs1, U0, h, mesh_data=mesh_data)[0]
            U1, p1, F1, Gp1, v1, okFluid1 = coupled_pressure_correction(pred1, h, pold, state[18], U0, F0, U_bc_pred=bc1, U_bc_ref=bc0,
                pressure_step=h, return_status=True, mesh_data=mesh_data)
        if USE_IMPLICIT_POLYMER:
            P0 = polymerVector(Psi0)
            P1, A1, lam1, R1, H1, ok1, error1 = implicitPolymer(P0, P0, U1, F1, bc1, h, mesh_data=mesh_data)
            Psi1 = polymerMatrix(P1)
            trace1 = jnp.max(jnp.sum(lam1, axis=1))
            knownTrace1 = jnp.max(jnp.trace(state[15], axis1=1, axis2=2))
            diagnostics1 = (knownTrace1, trace1, L*L - knownTrace1, L*L - trace1, ok1)
        else:
            Psi1, A1, lam1, R1, f1, K1, *diagnostics1 = old1
        tau1 = tau_stress(A1, L, i)
        E1 = explicitMomentum(U1, F1, tau1, bc1, mesh_data=mesh_data)
        viscous1 = momentum_viscosity(U1, bc1, mesh_data=mesh_data)
        Gp1 = pressure_gradient(p1, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        if not USE_IMPLICIT_POLYMER:
            old2 = fene_stage2(F1, *U1.T, Psi0.reshape(n, 9), Psi1, A1, lam1, R1, f1, K1, dt, Wi, L, i, U_bc=bc1, mesh_data=mesh_data)
        if USE_OLIVEIRA:
            knownU2 = U0 + dt*(delta*E0 + (1. - delta)*E1 + (1. - gamma)*(viscous1 - Gp1))
            knownW2 = W0 + dt*(
                delta*faceAverage(E0, mesh_data=mesh_data)
                + (1. - delta)*faceAverage(E1, mesh_data=mesh_data)
                + (1. - gamma)*faceRhs(U1, W1, p1, bc1, mesh_data=mesh_data)
            )
            U2, p2, F2, W2, v2, okFluid2 = solveFaceStage(knownU2, knownW2, h, pold, U1, v1, bc2, mesh_data=mesh_data)
            Q2 = (1. - gamma)*p1 + gamma*p2
        else:
            boundary2 = momentum_viscosity(jnp.zeros_like(U0), bc2, mesh_data=mesh_data)
            rhs2 = (
                U0
                + dt
                *(
                    delta*E0
                    + (1. - delta)*E1
                    + (1. - gamma)*viscous1
                    - pressure_gradient(pold, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
                )
                + h*boundary2
            )
            pred2 = momentum_predictor(rhs2, U1, h, mesh_data=mesh_data)[0]
            U2, Q2, F2, Gp2, v2, okFluid2 = coupled_pressure_correction(pred2, h, pold, v1, U0, F0, U_bc_pred=bc2, U_bc_ref=bc0,
                pressure_step=dt, return_status=True, mesh_data=mesh_data)
        if USE_IMPLICIT_POLYMER:
            knownP2 = P0 + dt*(1. - gamma)*H1
            P2, A2, lam2, R2, H2, ok2, error2 = implicitPolymer(knownP2, P1, U2, F2, bc2, h, mesh_data=mesh_data)
            Psi2 = polymerMatrix(P2)
            knownA, knownLam, knownR = polymerValues(knownP2)
            knownTrace2 = jnp.max(jnp.sum(knownLam, axis=1))
            trace2 = jnp.max(jnp.sum(lam2, axis=1))
            diagnostics2 = (knownTrace2, trace2, L*L - knownTrace2, L*L - trace2, ok2)
        else:
            Psi2, A2, lam2, R2, f2, K2, *diagnostics2 = old2
        tau2 = tau_stress(A2, L, i)
        if USE_OLIVEIRA:
            p2, okPressure = recoverFacePressure(U2, F2, W2, tau2, time_n + dt, state[3], mesh_data=mesh_data)
        else:
            p2, okPressure = recover_pressure(U2, F2, tau2, time_n + dt, state[3], mesh_data=mesh_data)
        result = (*U2.T, p2, F2, *Psi2.reshape(n, 9).T, tau2, A2, lam2, R2, v2, time_n + dt, Q2, dt)
        if USE_OLIVEIRA:
            result = result + (W2,)
        return result, tuple(diagnostics1) + tuple(diagnostics2) + (okFluid1, okFluid2 & okPressure)


    #==============================================================================================================
    #Fixed-step trajectory for differentiation
    #==============================================================================================================
    def fixed_run(state, dt, steps, *, mesh_data=None, parameters=None):
        if mesh_data is None:
            mesh_data = operators
        if parameters is not None:
            mesh_data = dict(mesh_data, parameters=parameters)

        state = (*state[:14], tau_stress(state[15], mesh_data['parameters'][1], 0), *state[15:])

        def step(state, i):
            state, diagnostics = timestep(state, i, dt, mesh_data=mesh_data)
            return state, diagnostics

        return jax.lax.scan(step, state, jnp.arange(steps))


    return (
        timestep, adaptive_dt, accept_or_reject,
        advanceStages, fixed_run,
    )
