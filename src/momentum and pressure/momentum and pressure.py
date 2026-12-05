"""Momentum prediction, conservative face coupling and pressure correction."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from jax.experimental.sparse import BCSR
import numpy as np
import scipy.sparse as sp


from backprop.derivatives import implicit_backward

def build_momentum(
    CORRECTION_MAX_BATCHES, CORRECTION_RTOL, INLET_RAMP_TIME, L,
    Ncells, Nfaces, PRESSURE_DRIVEN, Re,
    USE_DIRECT_PRESSURE_RECOVERY, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Uin,
    Vin, Wi, Win, beta,
    coupled_boundary, delta, direct_pressure_solve, div_tau,
    divergence_advection, fene_stage1, fene_stage2, gamma,
    inlet_velocity, laplacian_momentum_quadratic, mesh_jit, normalise_pressure,
    operators, pressure_drive, pressure_gradient, same_viscous_hierarchy,
    steady_csr, tau_stress, velocity_bcs, velocity_boundary_value,
    *, ENABLE_BACKPROP=False, ENABLE_DIFFUSION=False,
):
    #==============================================================================================================
    #Face momentum and pressure operators
    #==============================================================================================================
    @mesh_jit
    def face_solve(value, diagonal_scale, identity_scale, *, mesh_data=None):
        scale = mesh_data['reference_Re']/mesh_data['parameters'][2]
        if not coupled_boundary:
            return value/(identity_scale + diagonal_scale*(scale*mesh_data['faceDiagonal']))
        rows = mesh_data['blockFaces']
        diagonal = identity_scale + diagonal_scale*(scale*mesh_data['faceDiagonal'])
        diagonal = jnp.where(mesh_data['velocity_dirichlet_faces'], 1.0, diagonal)
        diagonal = diagonal.at[rows].set(1.0, indices_are_sorted=True, unique_indices=True)
        result = value/diagonal
        matrix = identity_scale*jnp.eye(3) + diagonal_scale*(scale*mesh_data['faceBlock'])[rows]
        normal = mesh_data['normals_oriented_unit'][rows]
        fixed = (mesh_data['slip_faces'] | mesh_data['symmetry_faces'])[rows]
        normal_part = normal[:,:,None]*normal[:,None,:]
        tangent = jnp.eye(3) - normal_part
        constrained = tangent @ matrix @ tangent + normal_part
        rhs = jnp.einsum('fij,fj->fi', tangent, value[rows])
        matrix = jnp.where(fixed[:,None,None], constrained, matrix)
        rhs = jnp.where(fixed[:,None], rhs, value[rows])
        answer = jnp.linalg.solve(matrix, rhs[...,None])[...,0]
        return result.at[rows].set(answer, indices_are_sorted=True, unique_indices=True)


    @mesh_jit
    def face_drag(W, *, mesh_data=None):
        scale = mesh_data['reference_Re']/mesh_data['parameters'][2]
        if coupled_boundary:
            return jnp.einsum('fij,fj->fi', (scale*mesh_data['faceBlock']), W)
        return (scale*mesh_data['faceDiagonal'])*W


    def pack_state(v, p):
        return jnp.concatenate((v.reshape(-1), p))


    def unpack_state(x):
        return (x[:3*Ncells].reshape(Ncells, 3), x[3*Ncells:])


    @mesh_jit
    def velocity_flux_linear(U, *, mesh_data=None):
        uf = jnp.stack([mesh_data['mass_face_matrices'][j] @ U[:,j] for j in range(3)], axis=1)
        return jnp.where(mesh_data['slip_faces'] | mesh_data['symmetry_faces'], 0., jnp.sum(uf*mesh_data['Sf'], axis=1))


    @mesh_jit
    def divergence_velocity_flux(U, *, mesh_data=None):
        velocity_divergence_matrices = mesh_data['velocity_divergence_matrices']
        return sum((velocity_divergence_matrices[j] @ U[:,j] for j in range(3)))


    def viscous_vcycle(level, b, hnu, hierarchy, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        amg_prolongation = mesh_data['amg_prolongation']
        amg_restriction = mesh_data['amg_restriction']
        mass, stiff, md, ad, mrows, arows, mc, ac = hierarchy
        if level == len(amg_prolongation):
            return jnp.linalg.solve(mc + hnu*ac, b)
        diagonal = md[level] + hnu*ad[level]
        damping = 0.9/jnp.maximum(jnp.max((mrows[level] + hnu*arows[level])/diagonal), 1.0)
        diagonal = diagonal.reshape((-1,) + (1,)*(b.ndim - 1))

        def apply(x):
            return mass[level] @ x + hnu*(stiff[level] @ x)

        x = damping*b/diagonal
        x = x + amg_prolongation[level] @ viscous_vcycle(level + 1, amg_restriction[level] @ (b - apply(x)), hnu, hierarchy,
            mesh_data=mesh_data)
        return x + damping*(b - apply(x))/diagonal


    @mesh_jit
    def helmholtz_preconditioner(r, h, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        viscous_hierarchies = mesh_data['viscous_hierarchies']
        cell_volumes = mesh_data['cell_volumes']

        def one(b):
            if same_viscous_hierarchy:
                return viscous_vcycle(0, cell_volumes[:,None]*b, h*(1.0/Re), viscous_hierarchies[0], mesh_data=mesh_data)
            return jnp.stack(
                [viscous_vcycle(0, cell_volumes*b[:,j], h*(1.0/Re), viscous_hierarchies[j], mesh_data=mesh_data) for j in range(3)],
                axis=1
            )

        x = one(r)
        return x + one(r - lhs_operator_ars(x, h, mesh_data=mesh_data))


    @mesh_jit
    def poisson_krylov(rhs, guess, *, mesh_data=None):
        return gmres(lambda p: pressure_poisson(p, mesh_data=mesh_data), rhs, x0=guess,
            M=lambda r: pressure_amg_preconditioner(r, mesh_data=mesh_data), tol=1e-11, atol=0.0, restart=40, maxiter=30,
            solve_method='incremental')[0]


    @mesh_jit
    def predictor_krylov(rhs, guess, h, *, mesh_data=None):
        return gmres(lambda U: lhs_operator_ars(U, h, mesh_data=mesh_data), rhs, x0=guess,
            M=lambda r: helmholtz_preconditioner(r, h, mesh_data=mesh_data), tol=1e-11, atol=0.0, restart=30, maxiter=20,
            solve_method='incremental')[0]


    @mesh_jit
    def correction_operator(x, h, *, mesh_data=None):
        v, p = unpack_state(x)
        gp = pressure_gradient(p, mesh_data=mesh_data)
        return pack_state(lhs_operator_ars(v - gp, h, mesh_data=mesh_data) + gp,
            divergence_velocity_flux(v, mesh_data=mesh_data) + pressure_poisson(p, mesh_data=mesh_data))


    @mesh_jit
    def correction_preconditioner(r, h, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        row_scale = mesh_data['row_scale']
        rm, rp = unpack_state(r)
        rp = rp/row_scale
        p = pressure_amg_preconditioner(rp, mesh_data=mesh_data) + h*(beta/Re)*rp/mesh_data['cell_volumes']
        gp = pressure_gradient(p, mesh_data=mesh_data)
        return pack_state(gp + helmholtz_preconditioner(rm - gp, h, mesh_data=mesh_data), p)


    @mesh_jit
    def correction_batch(residual, h, *, mesh_data=None):
        row_scale = mesh_data['row_scale']
        'One right-preconditioned GMRES residual-correction batch; at most 30 steps.'

        def right_operator(y):
            rm, rp = unpack_state(correction_operator(correction_preconditioner(y, h, mesh_data=mesh_data), h, mesh_data=mesh_data))
            return pack_state(rm, row_scale*rp)

        rm, rp = unpack_state(residual)
        rhs = pack_state(rm, row_scale*rp)
        y, _ = gmres(right_operator, rhs, tol=1e-11, atol=0.0, restart=30, maxiter=1, solve_method='incremental')
        return correction_preconditioner(y, h, mesh_data=mesh_data)


    @mesh_jit
    def cell_pressure_solve(rhs,guess,*,mesh_data=None):
        modes = mesh_data['pressure_modes']
        left = mesh_data['pressure_left_modes']

        def project(q):
            return q - modes @ (modes.T @ q)

        def apply(q):
            # Solve on the pressure quotient space on BOTH sides. In exact
            # arithmetic these projections are identities on -C G; retaining them
            # prevents numerical-nullspace roundoff setting a false residual floor.
            value = -divergence_velocity_flux(pressure_gradient(project(q), mesh_data=mesh_data), mesh_data=mesh_data)
            return value - left @ (left.T @ value)

        def precondition(q):
            hierarchy = mesh_data['cell_pressure_amg']
            if len(hierarchy['amg_prolongation']) == 0:
                return project(hierarchy['pressure_coarse_inverse'] @ q)
            diagonal = hierarchy['pressure_level_diagonals'][0]
            damping = hierarchy['pressure_level_damping'][0]
            x = damping*q/diagonal
            x = x + hierarchy['amg_prolongation'][0] @ amg_vcycle(1, hierarchy['amg_restriction'][0] @ (q - apply(x)), mesh_data=hierarchy)
            return project(x + damping*(q - apply(x))/diagonal)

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
            residual = (rhs - apply(base))/rhs_norm
            if USE_DIRECT_PRESSURE_RECOVERY:

                def direct(op, r):
                    return jax.pure_callback(direct_pressure_solve, jax.ShapeDtypeStruct(r.shape, r.dtype), r, vmap_method='sequential')

                def direct_transpose(op, r):
                    return jax.pure_callback(lambda q: direct_pressure_solve(q, True), jax.ShapeDtypeStruct(r.shape, r.dtype), r,
                        vmap_method='sequential')

                correction = jax.lax.custom_linear_solve(apply, residual, solve=direct, transpose_solve=direct_transpose)
                return base + rhs_norm*project(correction)
            y, _ = gmres(lambda y: apply(precondition(y)), residual, tol=0., atol=1e-11, restart=40, maxiter=30, solve_method='incremental')
            return base + rhs_norm*precondition(y)

        x = jax.lax.cond(rhs_norm > 0., solve, lambda _: jnp.zeros_like(rhs), None)
        # Existing retry status only; no run-aborting residual assertion.
        residual = jnp.linalg.norm(rhs - apply(x))
        converged = jnp.isfinite(residual) & (residual <= 1e-8*jnp.maximum(rhs_norm, 1e-30))

        def report_failure(_):
            jax.debug.print("CELL_PRESSURE_FAIL: true_relative={r:.6e} residual={a:.6e} rhs={b:.6e}",
                r=residual/jnp.maximum(rhs_norm, 1e-30), a=residual, b=rhs_norm, ordered=True)

        jax.lax.cond(~converged, report_failure, lambda _: None, None)
        return project(x), converged, jnp.where(converged, 0, 1)


    @mesh_jit
    def recover_pressure(U,F,tau,time_n,guess,*,mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        U_bc = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        zero = jnp.zeros(Ncells)
        boundary_flux = reconstruct_F(zero, zero, zero, U_bc=U_bc, mesh_data=mesh_data)
        residual = divergence_velocity_flux(U, mesh_data=mesh_data) + mesh_data['face_divergence'] @ boundary_flux
        machine_eps = jnp.finfo(U.dtype).eps
        roundoff = jnp.asarray(0.0, dtype=U.dtype)
        for j in range(3):
            C = mesh_data['velocity_divergence_matrices'][j]
            absolute_C = BCSR((jnp.abs(C.data), C.indices, C.indptr), shape=C.shape)
            count = jnp.max(jnp.diff(C.indptr)) + 4  # Three components and the BC addition.
            gamma_n = count*machine_eps/(1.0 - count*machine_eps)
            norm_C = jnp.max(absolute_C @ jnp.ones(Ncells, dtype=U.dtype))
            roundoff = roundoff + gamma_n*norm_C*jnp.max(jnp.abs(U[:,j]))
        D = mesh_data['face_divergence']
        absolute_D = BCSR((jnp.abs(D.data), D.indices, D.indptr), shape=D.shape)
        count = jnp.max(jnp.diff(D.indptr)) + 1
        gamma_n = count*machine_eps/(1.0 - count*machine_eps)
        norm_D = jnp.max(absolute_D @ jnp.ones(Nfaces, dtype=U.dtype))
        roundoff = jnp.sqrt(jnp.asarray(Ncells, dtype=U.dtype))*(roundoff + gamma_n*norm_D*jnp.max(jnp.abs(boundary_flux)))

        def project_velocity(_):
            potential, ok, _ = cell_pressure_solve(residual, jnp.zeros_like(guess), mesh_data=mesh_data)
            return U + pressure_gradient(potential, mesh_data=mesh_data), ok

        U, ok_velocity = jax.lax.cond(jnp.linalg.norm(residual) <= roundoff, lambda _: (U, jnp.asarray(True)), project_velocity, None)
        force = (
            (
                -divergence_advection(F, mesh_data['A_inv_velocity'], U, U_bc, mesh_data['velocity_dirichlet_faces'],
                    mesh_data['velocity_neumann_faces'], mesh_data=mesh_data)
                if USE_MOMENTUM_CONVECTION
                else jnp.zeros_like(U)
            )
            + (beta/Re)*laplacian_momentum_quadratic(U, U_bc, mesh_data=mesh_data)
            + ((1 - beta)/(Re*Wi))*jnp.stack(div_tau(tau, mesh_data=mesh_data), axis=1)
            + pressure_drive
        )
        speed_dt = jnp.zeros(3) if PRESSURE_DRIVEN else jnp.stack([inlet_velocity(time_n, a)[1] for a in (Uin, Vin, Win)])
        bc_dot = jnp.where((mesh_data['inlet_faces'] & ~mesh_data['periodic_faces'])[:,None], speed_dt[None,:], 0.)
        bc_dot = bc_dot.at[:,0].multiply(mesh_data['inlet_profile'])
        zero = jnp.zeros(Ncells)
        lift_dot = reconstruct_F(zero, zero, zero, U_bc=bc_dot, mesh_data=mesh_data)
        boundary_gradient = pressure_gradient(jnp.zeros_like(guess), p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        rhs = (
            -divergence_velocity_flux(force, mesh_data=mesh_data)
            - mesh_data['face_divergence'] @ lift_dot
            + divergence_velocity_flux(boundary_gradient, mesh_data=mesh_data)
        )
        pressure, ok_pressure, _ = cell_pressure_solve(rhs, guess, mesh_data=mesh_data)

        def report_failure(_):
            jax.debug.print("PRESSURE_RECOVERY_FAIL t={t:.8e}: velocity_projection={u} endpoint_pressure={p}", t=time_n, u=ok_velocity,
                p=ok_pressure, ordered=True)

        jax.lax.cond(~(ok_velocity & ok_pressure), report_failure, lambda _: None, None)
        return normalise_pressure(pressure, mesh_data=mesh_data), ok_velocity & ok_pressure


    def endpoint_pressure(state):
        if len(state) > 21:
            return state[3]
        time_n = state[19] if len(state) > 19 else jnp.asarray(0.)
        pressure, _ = recover_pressure(jnp.stack(state[:3], axis=1), state[4], state[14], time_n, state[3])
        return pressure


    @mesh_jit
    def lhs_operator_ars(U_stage, dt_stage, *, mesh_data=None):
        z = jnp.zeros((Nfaces, 3), dtype=U_stage.dtype)
        return U_stage - dt_stage*momentum_viscosity(U_stage, z, mesh_data=mesh_data)


    def momentum_predictor(rhs, U_guess, h, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        U = predictor_krylov(rhs, U_guess, h, mesh_data=mesh_data)
        return (U, None)


    def momentum_stage(F, u_base, v_base, w_base, p_old, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, 
                       tau_n, An, eigvals_A, R_A, beta, Re, Wi, dt, i, v_cache, time_n=0.0, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        _, L, _, mus, mup, Sc = mesh_data['parameters']
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        A_inv_velocity = mesh_data['A_inv_velocity']
        velocity_dirichlet_faces = mesh_data['velocity_dirichlet_faces']
        velocity_neumann_faces = mesh_data['velocity_neumann_faces']
        U0 = jnp.stack((u_base, v_base, w_base), axis=1)
        U_bc0 = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        U_bc1 = jnp.stack(velocity_bcs(time_n + gamma*dt, mesh_data=mesh_data), axis=1)
        U_bc2 = jnp.stack(velocity_bcs(time_n + dt, mesh_data=mesh_data), axis=1)
        Psi0 = jnp.stack((psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33), axis=1)

        h = gamma*dt
        nu = beta/Re

        # Quadratic viscous boundary contribution
        B = laplacian_momentum_quadratic(jnp.zeros_like(U0), U_bc1, mesh_data=mesh_data)

        B2 = B if INLET_RAMP_TIME <= 0.0 else laplacian_momentum_quadratic(jnp.zeros_like(U0), U_bc2, mesh_data=mesh_data)

        # Explicit momentum RHS at n
        E0 = (
            (
                -divergence_advection(F, A_inv_velocity, U0, U_bc0, velocity_dirichlet_faces, velocity_neumann_faces,
                    jnp.zeros((Nfaces, 3)), mesh_data=mesh_data)
                if USE_MOMENTUM_CONVECTION
                else jnp.zeros_like(U0)
            )
            + ((1.0 - beta)/(Re*Wi))*jnp.stack(div_tau(tau_n, mesh_data=mesh_data), axis=1)
            + pressure_drive  # PRESSURE DRIVE: explicit ARS stage n.
        )

        Gp_old = pressure_gradient(p_old, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        # ===================== STAGE 1 =====================

        Psi1, A1, eig1, R1, f1, K1, Tk1, Tf1, gk1, gf1, ok1 = fene_stage1(F, u_base, v_base, w_base, psi11, psi12, psi13, psi21, psi22,
            psi23, psi31, psi32, psi33, An, eigvals_A, R_A, dt, Wi, L, i, U_bc=U_bc0, mesh_data=mesh_data)

        rhs1 = U0 + h*(E0 + nu*B - Gp_old)

        U_pred1, _ = momentum_predictor(rhs1, U0, h, mesh_data=mesh_data)
        U1, p1, F1, Gp1, v1, linear_ok1 = coupled_pressure_correction(
            U_pred1,
            h,
            p_old,  # Known pressure reference; the correction is an increment.
            v_cache,
            U0,
            F,
            U_bc_pred=U_bc1,
            U_bc_ref=U_bc0,
            pressure_step=h,
            return_status=True,
            mesh_data=mesh_data
        )

        I1 = nu*laplacian_momentum_quadratic(U1, U_bc1, mesh_data=mesh_data)

        # Explicit momentum RHS at stage 1
        E1 = (
            (
                -divergence_advection(F1, A_inv_velocity, U1, U_bc1, velocity_dirichlet_faces, velocity_neumann_faces,
                    jnp.zeros((Nfaces, 3)), mesh_data=mesh_data)
                if USE_MOMENTUM_CONVECTION
                else jnp.zeros_like(U1)
            )
            + ((1.0 - beta)/(Re*Wi))*jnp.stack(div_tau(tau_stress(A1, L, i), mesh_data=mesh_data), axis=1)
            + pressure_drive  # PRESSURE DRIVE: explicit ARS stage 1.
        )

        # ===================== STAGE 2 =====================

        Psi2, A2, eig2, R2, f2, K2, Tk2, Tf2, gk2, gf2, ok2 = fene_stage2(F1, U1[:,0], U1[:,1], U1[:,2], Psi0, Psi1, A1, eig1, R1, f1,
            K1, dt, Wi, L, i, U_bc=U_bc1, mesh_data=mesh_data)

        rhs2 = U0 + dt*(delta*E0 + (1.0 - delta)*E1 + (1.0 - gamma)*I1 - Gp_old) + h*nu*B2

        U_pred2, _ = momentum_predictor(rhs2, U1, h, mesh_data=mesh_data)

        U2, p_weighted, F2, Gp_weighted, v2, linear_ok2 = coupled_pressure_correction(U_pred2, h, p_old, v1, U0, F, U_bc_pred=U_bc2,
            U_bc_ref=U_bc0, pressure_step=dt, return_status=True, mesh_data=mesh_data)
        # Exact individual ARS stage pressure, if needed for stage diagnostics:
        p2 = (p_weighted - (1.0 - gamma)*p1)/gamma
        Gp2 = (Gp_weighted - (1.0 - gamma)*Gp1)/gamma
        # Return Q2 for the existing cache; timestep recovers physical endpoint
        # pressure separately. Internal stage/Butcher pressures are unchanged.

        diagnostics = (Tk1, Tf1, gk1, gf1, ok1, Tk2, Tf2, gk2, gf2, ok2, linear_ok1, linear_ok2)

        return (U2[:,0], U2[:,1], U2[:,2], p_weighted, F2, Psi2, A2, eig2, R2, tau_stress(A2, L, i), diagnostics, v2)


    def amg_vcycle(level, b, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        amg_prolongation = mesh_data['amg_prolongation']
        amg_restriction = mesh_data['amg_restriction']
        pressure_level_diagonals = mesh_data['pressure_level_diagonals']
        pressure_level_damping = mesh_data['pressure_level_damping']
        pressure_levels_gpu = mesh_data['pressure_levels_gpu']
        pressure_coarse_inverse = mesh_data['pressure_coarse_inverse']
        if level == len(amg_prolongation):
            return pressure_coarse_inverse @ b
        d = pressure_level_diagonals[level]
        x = pressure_level_damping[level]*b/d
        x = x + amg_prolongation[level] @ amg_vcycle(level + 1, amg_restriction[level] @ (b - pressure_levels_gpu[level] @ x),
            mesh_data=mesh_data)
        return x + pressure_level_damping[level]*(b - pressure_levels_gpu[level] @ x)/d


    @mesh_jit
    def pressure_amg_preconditioner(r, *, mesh_data=None):
        return amg_vcycle(0, r, mesh_data=mesh_data)


    @mesh_jit
    def pressure_poisson(phi, *, mesh_data=None):
        pressure_poisson_matrix = mesh_data['pressure_poisson_matrix']
        return pressure_poisson_matrix @ phi


    def poisson_solve(rhs, guess=None):
        if guess is None:
            guess = jnp.zeros_like(rhs)
        p = poisson_krylov(rhs, guess)
        return p


    @mesh_jit
    def reconstruct_F(u, v, w, phi=None, h=None, Gphi=None, Hphi=None, F_pred=None, face_flux=None, U_bc=None, *, mesh_data=None):
        if phi is None:
            velocity_bc_values = mesh_data['velocity_bc_values'] if U_bc is None else U_bc
            velocity_operators_gpu = mesh_data['velocity_operators_gpu']
            Sf = mesh_data['Sf']
            slip_faces = mesh_data['slip_faces']
            symmetry_faces = mesh_data['symmetry_faces']
            U = jnp.stack((u, v, w), axis=1)
            ub = jnp.stack([mesh_data['mass_face_boundary'][j] @ velocity_bc_values[:,j] for j in range(3)], axis=1)
            raw = velocity_flux_linear(U, mesh_data=mesh_data) + jnp.sum(ub*Sf, axis=1)
            return jnp.where(slip_faces | symmetry_faces, 0.0, raw if face_flux is None else face_flux)
        return F_pred - h*(mesh_data['pressure_face_matrix'] @ phi)


    #==============================================================================================================
    #Coupled pressure correction and its backward rule
    #==============================================================================================================
    def coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,U_bc_pred=None, U_bc_ref=None, pressure_step=None,
                                        return_status=False, *, mesh_data=None, return_solution=False):

        if mesh_data is None:
            mesh_data = operators
        p_guess = normalise_pressure(p_guess, mesh_data=mesh_data)
        face_divergence = mesh_data['face_divergence']
        pressure_dt = h if pressure_step is None else pressure_step
        F_pred = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], U_bc=U_bc_pred, mesh_data=mesh_data)
        rhs = pack_state(jnp.zeros_like(U_pred), -(face_divergence @ F_pred)/h)
        solution = pack_state(v_guess, jnp.zeros_like(p_guess))
        rhs_norm = jnp.linalg.norm(rhs)
        target = CORRECTION_RTOL*jnp.maximum(rhs_norm, 1e-30)

        def evaluate(batch,solution,best_solution,best_residual):
            residual = rhs - correction_operator(solution, h, mesh_data=mesh_data)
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
        dU_viscous, phi = unpack_state(best_solution)
        grad_phi = pressure_gradient(phi, mesh_data=mesh_data)
        U_new = U_pred + h*(dU_viscous - grad_phi)
        F_new = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], phi=phi, h=h,
            F_pred=F_pred + h*velocity_flux_linear(dU_viscous, mesh_data=mesh_data), mesh_data=mesh_data)
        p_new = normalise_pressure(p_guess + (h/pressure_dt)*phi, mesh_data=mesh_data)
        Gp_new = pressure_gradient(p_new, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        # Exactly: F_new-R(U_new,t_stage)=sigma*(R0 G-J)*(p_new-p_guess).
        # No old F-R(U) term appears in this identity.
        result = (U_new, p_new, F_new, Gp_new, dU_viscous)
        converged = jnp.isfinite(best_residual) & (best_residual <= CORRECTION_RTOL*jnp.maximum(rhs_norm, 1e-30))

        def report_failure(_):
            jax.debug.print(
                "ARS_CORRECTION_FAIL h={h:.8e} pressure_interval={s:.8e} batches={n}: "
                "true_relative={r:.6e} residual={a:.6e} target={t:.6e} rhs={b:.6e}",
                h=h,
                s=pressure_dt,
                n=batches_used,
                r=best_residual/jnp.maximum(rhs_norm, 1e-30),
                a=best_residual,
                t=target,
                b=rhs_norm,
                ordered=True
            )

        jax.lax.cond(~converged, report_failure, lambda _: None, None)
        if return_solution:
            return result + (jnp.asarray(converged),), best_solution
        return result + (jnp.asarray(converged),) if return_status else result


    @mesh_jit
    def adjoint_correction_preconditioner(r, h, *, mesh_data=None):
        modes = mesh_data['pressure_modes']
        rows = mesh_data['pressure_gauge_rows']
        left = mesh_data['pressure_left_modes']

        def inverse(rhs):
            rm, rp = unpack_state(rhs)
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
                rp = rp - modes @ reference
            v, phi = unpack_state(correction_preconditioner(pack_state(rm, mesh_data['row_scale']*rp), h, mesh_data=mesh_data))
            phi = phi - modes @ (rows @ phi)
            if modes.shape[1]:
                phi = phi + modes @ reference
            return pack_state(v, phi)

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]


    @mesh_jit
    def coupledPressureCorrectionResidual(z, x, *, mesh_data=None):
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        F_pred = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], U_bc=U_bc_pred, mesh_data=mesh_data)
        rhs = pack_state(jnp.zeros_like(U_pred), -(mesh_data['face_divergence'] @ F_pred)/h)
        momentum, mass = unpack_state(correction_operator(z, h, mesh_data=mesh_data) - rhs)
        _, phi = unpack_state(z)
        mass = mass + mesh_data['pressure_modes'] @ (mesh_data['pressure_gauge_rows'] @ phi)
        return pack_state(momentum, mass)


    @mesh_jit
    def coupledPressureCorrectionValues(z, x, *, mesh_data=None):
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        p_guess = normalise_pressure(p_guess, mesh_data=mesh_data)
        dU_viscous, phi = unpack_state(z)
        F_pred = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], U_bc=U_bc_pred, mesh_data=mesh_data)
        grad_phi = pressure_gradient(phi, mesh_data=mesh_data)
        U_new = U_pred + h*(dU_viscous - grad_phi)
        F_new = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], phi=phi, h=h,
            F_pred=F_pred + h*velocity_flux_linear(dU_viscous, mesh_data=mesh_data), mesh_data=mesh_data)
        p_new = normalise_pressure(p_guess + (h/pressure_dt)*phi, mesh_data=mesh_data)
        Gp_new = pressure_gradient(p_new, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        return U_new, p_new, F_new, Gp_new, dU_viscous


    @jax.custom_vjp
    def coupledPressureCorrectionAD(x, v_guess, references, mesh_data):
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U_ref, F_ref, U_bc_ref = references
        result, _ = coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,
            U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True)
        return result


    def coupledPressureCorrectionForward(x, v_guess, references, mesh_data):
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U_ref, F_ref, U_bc_ref = references
        result, z = coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,
            U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True)
        v, phi = unpack_state(z)
        z = pack_state(v, normalise_pressure(phi, mesh_data=mesh_data))
        return result, (z, x, mesh_data, result[-1])


    def coupledPressureCorrectionBackward(saved, gradients):
        z, x, mesh_data, ok = saved
        _, h, _, _, _, _ = x

        #Outputs depend directly on the predictor/pressure and indirectly through the solve.
        _, pull_values = jax.vjp(lambda z, x: coupledPressureCorrectionValues(z, x, mesh_data=mesh_data), z, x)
        grad_z, direct_x = pull_values(gradients[:5])
        residual = lambda z, x: coupledPressureCorrectionResidual(z, x, mesh_data=mesh_data)
        M = lambda r: adjoint_correction_preconditioner(r, h, mesh_data=mesh_data)
        implicit_x, converged, error = implicit_backward(residual, z, x, grad_z, M=M, return_status=True)
        grad_x = jax.tree.map(lambda direct, implicit: jnp.where(ok & converged, direct + implicit, jnp.nan), direct_x, implicit_x)
        return grad_x, None, None, None


    coupledPressureCorrectionAD.defvjp(coupledPressureCorrectionForward, coupledPressureCorrectionBackward)


    def coupled_pressure_correction(U_pred, h, p_guess, v_guess, U_ref, F_ref,
                                    U_bc_pred=None, U_bc_ref=None, pressure_step=None,
                                    return_status=False, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        if not ENABLE_BACKPROP:
            return coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,
                U_bc_pred, U_bc_ref, pressure_step, return_status, mesh_data=mesh_data)

        pressure_dt = h if pressure_step is None else pressure_step
        x = (U_pred, h, p_guess, U_bc_pred, pressure_dt, mesh_data['parameters'])
        result = coupledPressureCorrectionAD(x, v_guess, (U_ref, F_ref, U_bc_ref), mesh_data)
        return result if return_status else result[:5]


    @mesh_jit
    def adjoint_pressure_preconditioner(r, *, mesh_data=None):
        modes = mesh_data['pressure_modes']
        rows = mesh_data['pressure_gauge_rows']
        left = mesh_data['pressure_left_modes']

        def inverse(rhs):
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
                rhs = rhs - modes @ reference
            p = pressure_amg_preconditioner(rhs, mesh_data=mesh_data)
            p = p - modes @ (rows @ p)
            return p + modes @ reference if modes.shape[1] else p

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]


    @mesh_jit
    def adjoint_fluid_preconditioner(r, h, *, mesh_data=None):
        modes = mesh_data['pressure_modes']
        rows = mesh_data['pressure_gauge_rows']
        left = mesh_data['pressure_left_modes']

        def inverse(rhs):
            rm, rp = unpack_state(rhs)
            if modes.shape[1]:
                reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
                rp = rp - modes @ reference
            value = correction_preconditioner(pack_state(rm, mesh_data['row_scale']*rp), h, mesh_data=mesh_data)
            v, p = unpack_state(value)
            u = v - pressure_gradient(p, mesh_data=mesh_data)
            p = p/h
            p = p - modes @ (rows @ p)
            if modes.shape[1]:
                p = p + modes @ reference
            return pack_state(u, p)

        transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
        return transpose_inverse(r)[0]


    #==============================================================================================================
    #Oliveira face momentum coefficients
    #==============================================================================================================
    def buildFaceMomentum(mesh):
        diagonal = []
        for op in mesh['velocity_operators_gpu']:
            a = op['L']
            matrix = sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)
            diagonal.append(-(1.0/Re)*matrix.diagonal())
        diagonal = jnp.asarray(np.column_stack(diagonal))
        faceDiagonal = jnp.stack([mesh['coefficient_face_matrices'][j] @ diagonal[:,j] for j in range(3)], axis=1)
        result = dict(momentumDiagonal=diagonal, faceDiagonal=faceDiagonal)
        if coupled_boundary:
            patch = steady_csr(mesh['velocity_boundary']['L'])
            rows = np.arange(Ncells)
            block = np.zeros((Ncells, 3, 3))
            for i in range(3):
                for j in range(3):
                    block[:,i,j] = -(1.0/Re)*np.asarray(patch[3*rows + i,3*rows + j]).ravel()
            for j in range(3):
                block[:,j,j] += np.asarray(diagonal[:,j])
            faceBlock = jnp.stack(
                [jnp.stack([mesh['coefficient_face_matrices'][i] @ jnp.asarray(block[:,i,j]) for j in range(3)], axis=1) for i in range(3)],
                axis=1
            )
            off_diagonal = np.asarray(faceBlock).copy()
            off_diagonal[:,np.arange(3),np.arange(3)] = 0.0
            normal = np.asarray(mesh['normals_oriented_unit'])
            fixed = np.asarray(mesh['slip_faces'] | mesh['symmetry_faces'])
            tilted = fixed & (np.sort(np.abs(normal), axis=1)[:,-2] > 1e-12)
            blockFaces = np.flatnonzero(np.any(off_diagonal != 0.0, axis=(1, 2)) | tilted)
            result.update(blockFaces=jnp.asarray(blockFaces), momentumBlock=jnp.asarray(block), faceBlock=faceBlock,
                momentumDiagonal=jnp.diagonal(jnp.asarray(block), axis1=1, axis2=2),
                faceDiagonal=jnp.diagonal(faceBlock, axis1=1, axis2=2))
        return result


    @mesh_jit
    def faceAverage(U, Ubc=None, *, mesh_data=None):
        value = jnp.stack([mesh_data['mass_face_matrices'][j] @ U[:,j] for j in range(3)], axis=1)
        if Ubc is not None:
            value = value + jnp.stack([mesh_data['mass_face_boundary'][j] @ Ubc[:,j] for j in range(3)], axis=1)
        return value


    @mesh_jit
    def faceBoundary(W, Ubc, *, mesh_data=None):
        W = jnp.where(mesh_data['velocity_dirichlet_faces'], Ubc, W)
        sf = mesh_data['Sf']
        fixed = mesh_data['slip_faces'] | mesh_data['symmetry_faces']
        W = W - jnp.where(fixed, jnp.sum(W*sf, axis=1)/jnp.sum(sf*sf, axis=1), 0.0)[:,None]*sf
        return W


    @mesh_jit
    def facePressure(p, pbc=None, *, mesh_data=None):
        Gp = pressure_gradient(p, p_face_bc=pbc, mesh_data=mesh_data)
        owner = mesh_data['owners']
        neighbour = mesh_data['N_safe']
        inside = mesh_data['is_connected']
        average = jnp.where(inside[:,None], .5*(Gp[owner] + Gp[neighbour]), Gp[owner])
        normal = mesh_data['pressure_face_matrix'] @ p
        if pbc is not None:
            normal = normal + mesh_data['pressure_face_boundary'] @ pbc
        sf = mesh_data['Sf']
        d = jnp.where(inside[:,None], mesh_data['q_rO'] - mesh_data['q_rN'], mesh_data['q_rO'])
        return average + d*((normal - jnp.sum(average*sf, axis=1))/jnp.sum(sf*d, axis=1))[:,None]


    @mesh_jit
    def faceWeighted(U, *, mesh_data=None):
        scale = mesh_data['reference_Re']/mesh_data['parameters'][2]
        value = faceAverage(U, mesh_data=mesh_data)
        if coupled_boundary:
            return jnp.einsum('fij,fj->fi', (scale*mesh_data['faceBlock']), value)
        return (scale*mesh_data['faceDiagonal'])*value


    @mesh_jit
    def steadyFace(U, p, Ubc=None, *, mesh_data=None):
        scale = mesh_data['reference_Re']/mesh_data['parameters'][2]
        Ubc = mesh_data['velocity_bc_values'] if Ubc is None else Ubc
        Gp = pressure_gradient(p, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        value = faceWeighted(U, mesh_data=mesh_data) + faceAverage(Gp, mesh_data=mesh_data)
        value = value - facePressure(p, mesh_data['p_bc'], mesh_data=mesh_data)
        if coupled_boundary:
            return faceBoundary(face_solve(value, 1.0, 0.0, mesh_data=mesh_data), Ubc, mesh_data=mesh_data)
        denominator = (scale*mesh_data['faceDiagonal'])
        free = ~mesh_data['velocity_dirichlet_faces']
        value = value/jnp.where(free & (denominator != 0.0), denominator, 1.0)
        return faceBoundary(value, Ubc, mesh_data=mesh_data)


    def prepareState(state, *, mesh_data=None):
        mesh = operators if mesh_data is None else mesh_data
        if USE_OLIVEIRA and len(state) == 22:
            U = jnp.stack(state[:3], axis=1)
            Ubc = jnp.stack(velocity_bcs(state[19], mesh_data=mesh), axis=1)
            W = faceAverage(U, Ubc, mesh_data=mesh)
            sf = mesh['Sf']
            W = W + ((state[4] - jnp.sum(W*sf, axis=1))/jnp.sum(sf*sf, axis=1))[:,None]*sf
            state = tuple(state) + (faceBoundary(W, Ubc, mesh_data=mesh),)
        return state


    @mesh_jit
    def faceStageVelocity(U, p, knownU, knownW, h, Ubc, *, mesh_data=None):
        value = knownW - faceAverage(knownU, mesh_data=mesh_data)
        value = value + faceAverage(U, mesh_data=mesh_data) + h*faceWeighted(U, mesh_data=mesh_data)
        Gp = pressure_gradient(p, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        value = value - h*(facePressure(p, mesh_data['p_bc'], mesh_data=mesh_data) - faceAverage(Gp, mesh_data=mesh_data))
        return faceBoundary(face_solve(value, h, 1.0, mesh_data=mesh_data), Ubc, mesh_data=mesh_data)


    @mesh_jit
    def faceStageChange(U, p, h, *, mesh_data=None):
        Gp = pressure_gradient(p, mesh_data=mesh_data)
        value = faceAverage(U, mesh_data=mesh_data) + h*faceWeighted(U, mesh_data=mesh_data)
        value = value - (facePressure(p, mesh_data=mesh_data) - faceAverage(Gp, mesh_data=mesh_data))
        zero = jnp.zeros_like(value)
        return faceBoundary(face_solve(value, h, 1.0, mesh_data=mesh_data), zero, mesh_data=mesh_data)


    @mesh_jit
    def faceCorrection(x, h, *, mesh_data=None):
        v, p = unpack_state(x)
        Gp = pressure_gradient(p, mesh_data=mesh_data)
        first = lhs_operator_ars(v - Gp, h, mesh_data=mesh_data) + Gp
        change = faceStageChange(v - Gp, p, h, mesh_data=mesh_data)
        second = mesh_data['face_divergence'] @ jnp.sum(change*mesh_data['Sf'], axis=1)
        return pack_state(first, second)


    @mesh_jit
    def faceCorrectionBatch(rhs, h, *, mesh_data=None):
        scale = mesh_data['row_scale']

        def action(y):
            value = correction_preconditioner(y, h, mesh_data=mesh_data)
            u, p = unpack_state(faceCorrection(value, h, mesh_data=mesh_data))
            return pack_state(u, scale*p)

        u, p = unpack_state(rhs)
        b = pack_state(u, scale*p)
        length = jnp.linalg.norm(b)

        def solve(_):
            y, _ = gmres(action, b/length, tol=1e-11, atol=0., restart=80, maxiter=1, solve_method='incremental')
            return length*correction_preconditioner(y, h, mesh_data=mesh_data)

        return jax.lax.cond(length > 0., solve, lambda _: jnp.zeros_like(rhs), None)


    #==============================================================================================================
    #Face stage solve and its backward rule
    #==============================================================================================================
    def solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, *, mesh_data=None):
        if mesh_data is None:
            mesh_data = operators
        guess = normalise_pressure(guess, mesh_data=mesh_data)
        boundary = momentum_viscosity(jnp.zeros_like(Uguess), Ubc, mesh_data=mesh_data)
        known = knownU + h*boundary
        rhs = known - h*pressure_gradient(guess, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
        pred = momentum_predictor(rhs, Uguess, h, mesh_data=mesh_data)[0]
        D = mesh_data['face_divergence']
        absoluteD = BCSR((jnp.abs(D.data), D.indices, D.indptr), shape=D.shape)
        momentumScale = jnp.maximum(jnp.linalg.norm(known), 1e-30)

        def residual(U,p):
            W = faceStageVelocity(U, p, knownU, knownW, h, Ubc, mesh_data=mesh_data)
            F = jnp.sum(W*mesh_data['Sf'], axis=1)
            momentum = (
                lhs_operator_ars(U, h, mesh_data=mesh_data) - known + h*pressure_gradient(p, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data)
            )
            mass = D @ F
            massScale = jnp.maximum(jnp.linalg.norm(absoluteD @ jnp.abs(F)), 1e-30)
            # Continuity retains the existing pressure Krylov accuracy (1e-11);
            # a small corrector must not bypass this check.
            massTolerance = jnp.minimum(CORRECTION_RTOL, 1e-11)
            error = jnp.maximum(jnp.linalg.norm(momentum)/momentumScale, (CORRECTION_RTOL/massTolerance)*jnp.linalg.norm(mass)/massScale)
            # Solve increments against the actual ARS and continuity residuals.
            # This retains predictor error and avoids cancellation against a large
            # pressure guess or an almost-zero correction RHS.
            return pack_state(-momentum/h, -mass/h), error, W, F

        U = pred + h*vguess
        r, error, W, F = residual(U, guess)

        def condition(c):
            count, U, p, v, r, error, W, F = c
            return (count < CORRECTION_MAX_BATCHES) & jnp.isfinite(error) & (error > CORRECTION_RTOL)

        def iterate(c):
            count, U, p, v, r, error, W, F = c
            change = faceCorrectionBatch(r, h, mesh_data=mesh_data)
            dv, phi = unpack_state(change)
            U = U + h*(dv - pressure_gradient(phi, mesh_data=mesh_data))
            p = normalise_pressure(p + phi, mesh_data=mesh_data)
            r, error, W, F = residual(U, p)
            return count + 1, U, p, v + dv, r, error, W, F

        count, U, p, v, r, error, W, F = jax.lax.while_loop(condition, iterate, (jnp.asarray(0), U, guess, vguess, r, error, W, F))
        ok = jnp.isfinite(error) & (error <= CORRECTION_RTOL)
        return U, p, F, W, v, ok


    @mesh_jit
    def faceStageResidual(z, x, h, *, mesh_data=None):
        U, p = unpack_state(z)
        knownU, knownW, Ubc, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        W = faceStageVelocity(U, p, knownU, knownW, h, Ubc, mesh_data=mesh_data)
        F = jnp.sum(W*mesh_data['Sf'], axis=1)
        boundary = momentum_viscosity(jnp.zeros_like(U), Ubc, mesh_data=mesh_data)
        momentum = (lhs_operator_ars(U, h, mesh_data=mesh_data) - knownU - h*boundary + h*pressure_gradient(p, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data))
        mass = (mesh_data['face_divergence'] @ F + mesh_data['pressure_modes'] @ (mesh_data['pressure_gauge_rows'] @ p))
        return pack_state(momentum, mass)


    @jax.custom_vjp
    def solveFaceStageAD(x, h, guesses, mesh_data):
        knownU, knownW, Ubc, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        guess, Uguess, vguess = guesses
        U, p, _, _, v, ok = solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, mesh_data=mesh_data)
        return pack_state(U, p), v, ok


    def solveFaceStageForward(x, h, guesses, mesh_data):
        z, v, ok = solveFaceStageAD(x, h, guesses, mesh_data)
        return (z, v, ok), (z, x, h, mesh_data, ok)


    def solveFaceStageBackward(saved, gradients):
        z, x, h, mesh_data, ok = saved
        grad_z, _, _ = gradients
        residual = lambda z, x: faceStageResidual(z, x, h, mesh_data=mesh_data)
        M = lambda r: adjoint_fluid_preconditioner(r, h, mesh_data=mesh_data)
        grad_x, converged, error = implicit_backward(residual, z, x, grad_z, M=M, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(ok & converged, grad, jnp.nan), grad_x)
        return grad_x, None, None, None


    solveFaceStageAD.defvjp(solveFaceStageForward, solveFaceStageBackward)


    def solveFaceStage(knownU, knownW, h, guess, Uguess, vguess, Ubc, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        if not ENABLE_BACKPROP:
            return solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, mesh_data=mesh_data)

        x = (knownU, knownW, Ubc, mesh_data['parameters'])
        guesses = (guess, Uguess, vguess)
        z, v, ok = solveFaceStageAD(x, h, guesses, mesh_data)
        U, p = unpack_state(z)
        W = faceStageVelocity(U, p, knownU, knownW, h, Ubc, mesh_data=mesh_data)
        F = jnp.sum(W*mesh_data['Sf'], axis=1)
        return U, p, F, W, v, ok


    @mesh_jit
    def momentum_viscosity(U, Ubc, *, mesh_data=None):
        """Unchanged linear block (L-(1-beta)K)/Re, evaluated at one ARS stage."""
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        K = jnp.stack(
            [mesh_data['velocity_operators_gpu'][j]['K'] @ U[:,j] + mesh_data['velocity_operators_gpu'][j]['KB'] @ Ubc[:,j] for j in range(3)],
            axis=1
        )
        if coupled_boundary:
            K = K + velocity_boundary_value(U, Ubc, 'K', mesh_data=mesh_data).reshape(Ncells, 3)
        return (laplacian_momentum_quadratic(U, Ubc, mesh_data=mesh_data) - (1. - beta)*K)/Re


    @mesh_jit
    def explicitMomentum(U, F, tau, Ubc, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        value = ((1. - beta)/(Re*Wi))*jnp.stack(div_tau(tau, mesh_data=mesh_data), axis=1)
        if USE_MOMENTUM_CONVECTION:
            value = value - divergence_advection(F, mesh_data['A_inv_velocity'], U, Ubc, mesh_data['velocity_dirichlet_faces'],
                mesh_data['velocity_neumann_faces'], mesh_data=mesh_data)
        return value + pressure_drive


    @mesh_jit
    def faceRhs(U, W, p, Ubc, *, mesh_data=None):
        viscous = momentum_viscosity(U, Ubc, mesh_data=mesh_data)
        value = faceAverage(viscous, mesh_data=mesh_data) + faceWeighted(U, mesh_data=mesh_data)
        value = value - face_drag(W, mesh_data=mesh_data) - facePressure(p, mesh_data['p_bc'], mesh_data=mesh_data)
        return value


    #==============================================================================================================
    #Endpoint pressure solve and its backward rule
    #==============================================================================================================
    @mesh_jit
    def compactPressureNative(rhs, guess, *, mesh_data=None):
        guess = normalise_pressure(guess, mesh_data=mesh_data)
        closed = mesh_data['pressure_modes'].shape[1] != 0
        if closed:
            guess = guess - guess[0]

        def action(p):
            return pressure_poisson(p, mesh_data=mesh_data)

        target = CORRECTION_RTOL*jnp.maximum(jnp.linalg.norm(rhs), 1e-30)

        def residual(p):
            r = rhs - action(p)
            return r, jnp.linalg.norm(r)

        # A large pressure guess can make the initial correction RHS much larger
        # than the physical RHS. Refine against the TRUE equation residual, rather
        # than accepting GMRES's tolerance relative to that initial correction.
        guess = jnp.where(jnp.linalg.norm(rhs) == 0., jnp.zeros_like(guess), guess)
        r, length = residual(guess)

        def condition(c):
            count, p, r, length = c
            return (count < CORRECTION_MAX_BATCHES) & jnp.isfinite(length) & (length > target)

        def iterate(c):
            count, p, r, length = c

            def right(y):
                return action(pressure_amg_preconditioner(y, mesh_data=mesh_data))

            y, _ = gmres(right, r/length, tol=1e-11, atol=0., restart=40, maxiter=30, solve_method='incremental')
            p = p + length*pressure_amg_preconditioner(y, mesh_data=mesh_data)
            r, length = residual(p)
            return count + 1, p, r, length

        count, p, r, error = jax.lax.while_loop(condition, iterate, (jnp.asarray(0), guess, r, length))
        ok = jnp.isfinite(error) & (error <= target)
        return normalise_pressure(p, mesh_data=mesh_data), ok


    def compactPressureResidual(p, rhs, mesh_data):
        modes = mesh_data['pressure_modes']
        rows = mesh_data['pressure_gauge_rows']
        left = mesh_data['pressure_left_modes']

        if modes.shape[1]:
            reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
            rhs = rhs - modes @ reference
        return (pressure_poisson(p, mesh_data=mesh_data) + modes @ (rows @ p) - rhs)


    @jax.custom_vjp
    def compactPressureAD(rhs, guess, mesh_data):
        return compactPressureNative(rhs, guess, mesh_data=mesh_data)


    def compactPressureForward(rhs, guess, mesh_data):
        p, ok = compactPressureNative(rhs, guess, mesh_data=mesh_data)
        return (p, ok), (p, rhs, mesh_data, ok)


    def compactPressureBackward(saved, gradients):
        p, rhs, mesh_data, ok = saved
        pressure_gradient, _ = gradients
        residual = lambda p, rhs: compactPressureResidual(p, rhs, mesh_data)
        M = lambda r: adjoint_pressure_preconditioner(r, mesh_data=mesh_data)
        rhs_gradient, converged, error = implicit_backward(residual, p, rhs, pressure_gradient, M=M, return_status=True)
        rhs_gradient = jnp.where(ok & converged, rhs_gradient, jnp.nan)
        return rhs_gradient, None, None


    compactPressureAD.defvjp(compactPressureForward, compactPressureBackward)


    @mesh_jit
    def compactPressure(rhs, guess, *, mesh_data=None):
        if ENABLE_BACKPROP:
            return compactPressureAD(rhs, guess, mesh_data)
        return compactPressureNative(rhs, guess, mesh_data=mesh_data)


    @mesh_jit
    def recoverFacePressure(U, F, W, tau, time_n, guess, *, mesh_data=None):
        Ubc = jnp.stack(velocity_bcs(time_n, mesh_data=mesh_data), axis=1)
        H = explicitMomentum(U, F, tau, Ubc, mesh_data=mesh_data)
        H = H + momentum_viscosity(U, Ubc, mesh_data=mesh_data)
        value = faceAverage(H, mesh_data=mesh_data) + faceWeighted(U, mesh_data=mesh_data) - face_drag(W, mesh_data=mesh_data)
        # Fixed velocity faces use their physical prescribed derivative.
        bcDot = jax.jvp(lambda t: jnp.stack(velocity_bcs(t, mesh_data=mesh_data), axis=1), (time_n,), (jnp.ones_like(time_n),))[1]
        value = faceBoundary(value, bcDot, mesh_data=mesh_data)
        sf = mesh_data['Sf']
        lift = facePressure(jnp.zeros_like(guess), mesh_data['p_bc'], mesh_data=mesh_data)
        rhs = -(mesh_data['face_divergence'] @ jnp.sum((value - lift)*sf, axis=1))
        return compactPressure(rhs, guess, mesh_data=mesh_data)


    return (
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
    )
