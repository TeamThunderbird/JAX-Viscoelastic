# Numerical functions and setup moved from the supplied solver.

def build_polymer(DEFAULT_PARAMETERS, ENABLE_DIFFUSION, Ncells, Nfaces, POLYMER_ATOL, POLYMER_MAX_NEWTON, POLYMER_MAX_PICARD, POLYMER_RTOL,
    cuda_eigh, cuda_exp, cuda_jacobian, cuda_source, delta, divergence_advection, eps, gamma, gmres, gradient, jax, jnp, laplacian_A,
    laplacian_quadratic, mesh_jit, operators, tensor_boundary):
    # ===========================================================================================================================================================


    # Recover a positive conformation tensor from its symmetric logarithm.
    @jax.custom_jvp
    @jax.jit
    def matrix_exp_3x3(Psi):
        return cuda_exp(Psi)

    # Evaluate the optional conformation diffusion contribution.
    @mesh_jit
    def MAD_coefficient(A, *, mesh_data=None):
        """Evaluate the optional conformation diffusion contribution.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        A_vec = A.reshape(Ncells, 9)
        A_bc = mesh_data["A_bc"]
        gradA = gradient(
            A_vec,
            mesh_data["A_inv_psi"],
            A_bc,
            mesh_data["psi_dirichlet_faces"],
            mesh_data["psi_neumann_faces"],
            jnp.zeros((Nfaces, 9)),
            mesh_data=mesh_data,
        )
        gradmag2 = jnp.sum(gradA**2, axis=-1)
        # Use a zero subgradient only at an exactly zero norm.
        gradmag = jnp.where(gradmag2 == 0.0, 0.0, jnp.sqrt(jnp.where(gradmag2 == 0.0, 1.0, gradmag2)))
        Q = jnp.sum(gradmag, axis=1)
        Qmax = jnp.max(Q)
        kappa = jax.lax.cond(Qmax > 0.0, lambda _: diffusion_strength * Q / Qmax, lambda _: jnp.zeros_like(Q), operand=None)
        return kappa

    @mesh_jit
    def MAD_diffusion(A, eigvals, R, *, mesh_data=None, kappa=None, lapA=None):
        """Convert modified artificial diffusion of A into its log-conformation contribution."""
        if kappa is None:
            kappa = MAD_coefficient(A, mesh_data=mesh_data)
        if lapA is None:
            lapA = laplacian_A(A, mesh_data=mesh_data)
        DA = kappa[:, None, None] * lapA
        return logTensor(A, DA, eigvals, R).reshape(Ncells, 9)

    @jax.jit
    def implicit_log_relaxation(mu_known, coe, L):
        """Solve the local implicit FENE relaxation in log eigenvalue variables."""
        c = coe
        L2 = L**2

        def lambda_from_f(f):
            a = jnp.log(c) - mu_known + c * f[:, None]
            z = jnp.where(a > 1.0, jnp.log(jnp.maximum(a, 1e-30)), a)

            def newton_y(_, z):
                ez = jnp.exp(z)
                R = ez + z - a
                dR = ez + 1.0
                return z - R / dR

            z = jax.lax.fori_loop(0, 8, newton_y, z)
            lam = c * jnp.exp(-z)
            return lam

        def G(f):
            lam = lambda_from_f(f)
            T = jnp.sum(lam, axis=1)
            return T - (L2 - (L2 - 3.0) / f)

        flo = jnp.full(mu_known.shape[0], (L2 - 3.0) / L2)
        fhi = jnp.full(mu_known.shape[0], 2.0)

        def expand_bracket(_, fhi):
            need_expand = G(fhi) > 0.0
            return jnp.where(need_expand, 2.0 * fhi, fhi)

        fhi = jax.lax.fori_loop(0, 30, expand_bracket, fhi)

        def newton(_, state):
            flo, fhi, f = state
            lam = lambda_from_f(f)
            Gval = jnp.sum(lam, axis=1) - (L2 - (L2 - 3.0) / f)
            dG = -jnp.sum(c * lam**2 / (lam + c), axis=1) - (L2 - 3.0) / f**2
            converged = jnp.abs(Gval) < 1e-12 * (L2 + jnp.sum(lam, axis=1))
            flo_new = jnp.where(Gval > 0.0, f, flo)
            fhi_new = jnp.where(Gval > 0.0, fhi, f)
            f_newton = f - Gval / dG
            f_bisect = 0.5 * (flo_new + fhi_new)
            valid = jnp.isfinite(f_newton) & (f_newton > flo_new) & (f_newton < fhi_new)
            f_next = jnp.where(valid, f_newton, f_bisect)
            flo = jnp.where(converged, flo, flo_new)
            fhi = jnp.where(converged, fhi, fhi_new)
            f = jnp.where(converged, f, f_next)
            return flo, fhi, f

        f = 0.5 * (flo + fhi)
        flo, fhi, f = jax.lax.fori_loop(0, 30, newton, (flo, fhi, f))

        # Final safeguarded Newton polish
        Gval = G(f)
        lam = lambda_from_f(f)
        dG = -jnp.sum(c * lam**2 / (lam + c), axis=1) - (L2 - 3.0) / f**2
        f_newton = f - Gval / dG
        f = jnp.where(jnp.isfinite(f_newton) & (f_newton >= flo) & (f_newton <= fhi), f_newton, f)
        lam = lambda_from_f(f)
        mu = jnp.log(lam)
        T = jnp.sum(lam, axis=1)
        T_known = jnp.sum(jnp.exp(mu_known), axis=1)
        T_known_max = jnp.max(T_known)
        T_final_max = jnp.max(T)
        gap_known_min = L2 - T_known_max
        gap_final_min = L2 - T_final_max
        root_ok = jnp.all(
            jnp.isfinite(T)
            & jnp.isfinite(f)
            & (f >= (L2 - 3.0) / L2)
            & (T > 0.0)
            & (T < L2)
            & (jnp.abs(G(f)) / (L2 + jnp.sum(lam, axis=1)) < 1e-10)
        )
        return mu, lam, f, T_known_max, T_final_max, gap_known_min, gap_final_min, root_ok

    @jax.jit
    def log_stretch_pair(lambda_i, lambda_j, m_ij, m_ji):
        """Evaluate an off-diagonal log stretching component with its coincident-eigenvalue limit."""
        d = jnp.log(lambda_j) - jnp.log(lambda_i)
        a = jnp.abs(d)
        safe_a = jnp.where(a == 0.0, 1.0, a)
        factor = jnp.where(a == 0.0, 1.0 + 0.5 * a, safe_a / (-jnp.expm1(-safe_a)))
        q = jnp.exp(-a)
        return factor * jnp.where(d >= 0.0, m_ij + q * m_ji, q * m_ij + m_ji)

    # First retained explicit-polymer ARS stage.
    def fene_stage1(
        F_n,
        u_n,
        v_n,
        w_n,
        psi11,
        psi12,
        psi13,
        psi21,
        psi22,
        psi23,
        psi31,
        psi32,
        psi33,
        An,
        eigvals_n,
        R_n,
        dt,
        Wi,
        L,
        i,
        U_bc=None,
        *,
        mesh_data=None,
    ):
        """First retained explicit-polymer ARS stage.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        if mesh_data is None:
            mesh_data = operators
        _, _, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        A_inv_psi = mesh_data["A_inv_psi"]
        A_inv_velocity = mesh_data["A_inv_velocity"]
        psi_dirichlet_faces = mesh_data["psi_dirichlet_faces"]
        psi_neumann_faces = mesh_data["psi_neumann_faces"]
        u_bc = mesh_data["u_bc"]
        v_bc = mesh_data["v_bc"]
        velocity_dirichlet_faces = mesh_data["velocity_dirichlet_faces"]
        velocity_neumann_faces = mesh_data["velocity_neumann_faces"]
        w_bc = mesh_data["w_bc"]
        U_bc = jnp.stack((u_bc, v_bc, w_bc), axis=1) if U_bc is None else U_bc
        Psi_n_vec = jnp.stack([psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33], axis=1)

        eigvals_known1 = eigvals_n
        R_known1 = R_n

        gradU = gradient(
            jnp.stack((u_n, v_n, w_n), axis=1),
            A_inv_velocity,
            phi_face_bc=U_bc,
            dirichlet_faces=velocity_dirichlet_faces,
            neumann_faces=velocity_neumann_faces,
            neumann_bc=jnp.zeros((Nfaces, 3)),
            face_flux=F_n,
            mesh_data=mesh_data,
        )

        psi_bc = mesh_data["psi_bc"]

        ADV = divergence_advection(
            F_n, A_inv_psi, Psi_n_vec, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)), mesh_data=mesh_data
        )

        Dpsi_MAD = MAD_diffusion(An, eigvals_known1, R_known1, mesh_data=mesh_data) if ENABLE_DIFFUSION else jnp.zeros_like(Psi_n_vec)

        RHS = -ADV + polymerMatrix(polymerStretch(polymerVector(Psi_n_vec.reshape(Ncells, 3, 3)), gradU)).reshape(Ncells, 9) + Dpsi_MAD

        Khat1 = RHS

        Psi_known1_vec = Psi_n_vec + gamma * dt * Khat1
        Psi_known1 = Psi_known1_vec.reshape(Ncells, 3, 3)

        coe1 = gamma * (dt / Wi)
        Psi_stage1, A1, eigvals_1, R_1, f1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1 = logRelaxation(Psi_known1, coe1, L)

        return (Psi_stage1, A1, eigvals_1, R_1, f1, Khat1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1)

    # Second retained explicit-polymer ARS stage.
    def fene_stage2(F1, u1, v1, w1, Psi_n_vec, Psi1, A1, eigvals_1, R_1, f1, Khat1, dt, Wi, L, i, U_bc=None, *, mesh_data=None):
        """Second retained explicit-polymer ARS stage.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        if mesh_data is None:
            mesh_data = operators
        _, _, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        A_inv_psi = mesh_data["A_inv_psi"]
        A_inv_velocity = mesh_data["A_inv_velocity"]
        psi_dirichlet_faces = mesh_data["psi_dirichlet_faces"]
        psi_neumann_faces = mesh_data["psi_neumann_faces"]
        u_bc = mesh_data["u_bc"]
        v_bc = mesh_data["v_bc"]
        velocity_dirichlet_faces = mesh_data["velocity_dirichlet_faces"]
        velocity_neumann_faces = mesh_data["velocity_neumann_faces"]
        w_bc = mesh_data["w_bc"]
        U_bc = jnp.stack((u_bc, v_bc, w_bc), axis=1) if U_bc is None else U_bc
        I = jnp.eye(3)[None, :, :]
        psi_bc = mesh_data["psi_bc"]

        gradU_1 = gradient(
            jnp.stack((u1, v1, w1), axis=1),
            A_inv_velocity,
            phi_face_bc=U_bc,
            dirichlet_faces=velocity_dirichlet_faces,
            neumann_faces=velocity_neumann_faces,
            neumann_bc=jnp.zeros((Nfaces, 3)),
            face_flux=F1,
            mesh_data=mesh_data,
        )

        Psi_vec_1 = Psi1.reshape(Ncells, 9)

        ADV_1 = divergence_advection(
            F1, A_inv_psi, Psi_vec_1, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)), mesh_data=mesh_data
        )

        Dpsi_MAD_1 = MAD_diffusion(A1, eigvals_1, R_1, mesh_data=mesh_data) if ENABLE_DIFFUSION else jnp.zeros_like(Psi_vec_1)

        RHS_1 = -ADV_1 + polymerMatrix(polymerStretch(polymerVector(Psi1), gradU_1)).reshape(Ncells, 9) + Dpsi_MAD_1

        Khat2 = RHS_1

        A1_inv = jnp.linalg.inv(A1)
        K1_mat = (A1_inv - f1[:, None, None] * I) / Wi
        K1 = K1_mat.reshape(Ncells, 9)

        Psi_known2_vec = Psi_n_vec + dt * (delta * Khat1 + (1.0 - delta) * Khat2 + (1.0 - gamma) * K1)
        Psi_known2 = Psi_known2_vec.reshape(Ncells, 3, 3)

        coe2 = gamma * (dt / Wi)
        Psi_stage2, A2, eigvals_2, R_2, f2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2 = logRelaxation(Psi_known2, coe2, L)

        return (Psi_stage2, A2, eigvals_2, R_2, f2, Khat2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2)

    @jax.jit
    def tau_stress(A, L, i):
        """Compute polymer stress from conformation A using the existing FENE factor."""
        traceA = jnp.trace(A, axis1=1, axis2=2)
        denom = jnp.maximum(L**2 - traceA, eps)
        f = (L**2 - 3.0) / denom
        I = jnp.eye(3)[None, :, :]
        tau = f[:, None, None] * A - I
        return tau

    # Expand the six symmetric components into a tensor.
    @jax.jit
    def polymerMatrix(P):
        """Expand components ordered (11, 22, 33, 12, 13, 23) to symmetric 3x3 tensors."""
        newton_log_conformation = jnp.stack([P[:, 0], P[:, 3], P[:, 4], P[:, 3], P[:, 1], P[:, 5], P[:, 4], P[:, 5], P[:, 2]], axis=1)
        return newton_log_conformation.reshape(P.shape[0], 3, 3)

    # Store the six independent components of a symmetric tensor.
    @jax.jit
    def polymerVector(Q):
        """Extract symmetric components ordered (11, 22, 33, 12, 13, 23)."""
        return jnp.stack([Q[:, i, j] for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)

    # Recover conformation, eigenvalues and eigenvectors from log-conformation.
    @jax.custom_jvp
    @jax.jit
    def polymerValues(P):
        """Convert six symmetric log-conformation components to A = exp(Psi).

    Diagonalise Psi, exponentiate its eigenvalues and rotate back.
    Returns A, its three eigenvalues, and eigenvectors (columns).
    Its custom derivative supplies the physical tensor derivative without
    using singular eigenvector derivatives at repeated eigenvalues.
    """
        log_eigenvalues, eigenvectors = cuda_eigh(polymerMatrix(P))
        conformation_eigenvalues = jnp.exp(log_eigenvalues)
        # Sum the three local tensor products directly so XLA can fuse them.
        conformation = jnp.sum((eigenvectors * conformation_eigenvalues[:, None, :])[:, :, None, :] * eigenvectors[:, None, :, :], axis=3)
        return conformation, conformation_eigenvalues, eigenvectors

    # Evaluate stretching in log-conformation variables.
    @jax.custom_jvp
    @jax.jit
    def polymerStretch(P, GradU):
        return cuda_source(P, GradU, jnp.asarray(1., dtype=P.dtype), jnp.asarray(10., dtype=P.dtype), False)

    # Combine stretching with FENE-P relaxation.
    @jax.custom_jvp
    @jax.jit
    def polymerReaction(P, GradU, parameters=None):
        values = DEFAULT_PARAMETERS if parameters is None else parameters
        return cuda_source(P, GradU, values[0], values[1], True)

    # Analytical coefficients for the matrix exponential derivative.
    def expDerivative(a, b):
        """Return the analytical exponential derivative coefficient for eigenvalues a,b.

    For distinct values it equals (exp(a)-exp(b))/(a-b).
    For equal values it equals exp(a). The expm1 expression avoids
    cancellation as the two eigenvalues approach one another.
    """
        distance = jnp.abs(a - b)
        divided = -jnp.expm1(-distance) / jnp.where(distance == 0.0, 1.0, distance)
        return jnp.exp(jnp.maximum(a, b)) * jnp.where(distance == 0.0, 1.0, divided)

    # Analytical coefficients for the second matrix exponential derivative.
    def expSecondDerivative(a, b, c):
        """Return the second exponential divided-difference coefficient for a,b,c.

    Use a series for close eigenvalues to avoid subtractive cancellation.
    The name is retained so existing callers and derivative rules still work.
    """
        low = jnp.minimum(jnp.minimum(a, b), c)
        high = jnp.maximum(jnp.maximum(a, b), c)
        middle = jnp.maximum(jnp.minimum(a, b), jnp.minimum(jnp.maximum(a, b), c))
        span = high - low
        small = span <= 0.5
        direct = (expDerivative(middle, high) - expDerivative(low, middle)) / jnp.where(small, 1.0, span)

        # Evaluate close eigenvalues using the exponential series to avoid cancellation.
        x = jnp.where(small, low - high, 0.0)
        y = jnp.where(small, middle - high, 0.0)
        previous = jnp.ones_like(span)
        current = x + y
        series = 0.5 * previous + current / 6.0
        factorial = 6.0
        for order in range(2, 18):
            following = (x + y) * current - x * y * previous
            previous, current = current, following
            factorial *= order + 2
            series = series + current / factorial
        return jnp.where(small, jnp.exp(high) * series, direct)

    # Shared derivative of the log-conformation conversion, in eigenvector coordinates.
    def logDerivative(mu, changePsi, value, changeValue, divided):
        """Apply the derivative of the logarithm conversion in eigenvector coordinates.

    mu: log eigenvalues; changePsi: perturbation of log-conformation.
    value/changeValue: the tensor contribution and its perturbation in the
    same eigenbasis. divided contains first exponential derivative factors.
    The second derivative term accounts for the changing conversion map.
    """
        second = expSecondDerivative(mu[:, :, None, None], mu[:, None, :, None], mu[:, None, None, :])
        changeExp = jnp.einsum("bikj,bik,bkj->bij", second, changePsi, value)
        changeExp = changeExp + jnp.einsum("bikj,bik,bkj->bij", second, value, changePsi)
        return (changeValue - changeExp) / divided

    # Convert a conformation contribution into its log-conformation contribution.
    @jax.custom_jvp
    def logTensor(A, contribution, lam, R):
        """Convert a conformation contribution into its log-conformation contribution."""
        eigenvectors_transposed = R.transpose(0, 2, 1)
        log_eigenvalues = jnp.log(lam)
        derivative_coefficients = 1.0 / expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :])
        return R @ (derivative_coefficients * (eigenvectors_transposed @ contribution @ R)) @ eigenvectors_transposed

    # The original local relaxation solve, expressed as a complete tensor map.
    @jax.custom_jvp
    def logRelaxation(Psi_known, coe, L):
        """The original local relaxation solve, expressed as a complete tensor map."""
        mu_known, R = cuda_eigh(Psi_known)
        mu, lam, f, Tknown, Tfinal, gapknown, gapfinal, ok = implicit_log_relaxation(mu_known, coe, L)
        RT = R.transpose(0, 2, 1)
        Psi = (R * mu[:, None, :]) @ RT
        A = (R * lam[:, None, :]) @ RT
        return Psi, A, lam, R, f, Tknown, Tfinal, gapknown, gapfinal, ok

    # Evaluate the local derivative used by the implicit polymer solve.
    @cuda_jacobian(DEFAULT_PARAMETERS)
    @jax.jit
    def polymerJacobian(P, GradU, parameters=None):
        # Reuse the analytical reaction JVP; cache its common intermediates once.
        """Build the six-by-six local reaction Jacobian in every cell.

    Linearise the analytical reaction rule once at P (six log components).
    Apply it to each of the six coordinate directions sequentially.
    Each result is one Jacobian column; transpose to (cells, rows, columns).
    """
        _, derivative = jax.linearize(lambda trial_log_conformation: polymerReaction(trial_log_conformation, GradU, parameters), P)

        def column(j):
            direction = jnp.zeros_like(P).at[:, j].set(1.0)
            return derivative(direction)

        return jax.lax.map(column, jnp.arange(6)).transpose(1, 2, 0)

    # Transport log-conformation using the selected advection scheme.
    @mesh_jit
    def polymerAdvection(P, F, *, mesh_data=None):
        """Transport log-conformation using the selected advection scheme."""
        trial_log_conformation = divergence_advection(F, mesh_data["A_inv_psi"], polymerMatrix(P).reshape(Ncells, 9), mesh_data["psi_bc"],
                                                      mesh_data["psi_dirichlet_faces"], mesh_data["psi_neumann_faces"], mesh_data=mesh_data,)
        return polymerVector(trial_log_conformation.reshape(Ncells, 3, 3))

    # Combine polymer reaction, advection and optional diffusion.
    @mesh_jit
    def polymerRhs(P, F, GradU, *, mesh_data=None):
        """Combine polymer reaction, advection and optional diffusion.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        trial_log_conformation = polymerReaction(P, GradU, mesh_data["parameters"]) - polymerAdvection(P, F, mesh_data=mesh_data)
        if ENABLE_DIFFUSION:
            conformation, conformation_eigenvalues, eigenvectors = polymerValues(P)
            trial_log_conformation = trial_log_conformation + polymerVector(
                MAD_diffusion(conformation, conformation_eigenvalues, eigenvectors, mesh_data=mesh_data).reshape(Ncells, 3, 3))
        return trial_log_conformation

    # Solve the nonlinear polymer stage with the current velocity and flux.
    @mesh_jit
    def implicitPolymerNative(known, guess, U, F, Ubc, h, *, mesh_data=None):
        """Solve one implicit polymer stage with Picard, Newton and backtracking.

    known: six-component log-conformation right-hand side; guess: initial guess.
    U/F/Ubc: cell velocity, face volume flux and boundary velocity.
    h: implicit stage timestep. Return the solved log-conformation,
    conformation/eigensystem, polymer RHS, success flag and residual norm.

    Velocity is fixed during this stage. Each Picard iteration freezes the
    advection linearisation and the specified diffusion linearisation.
    Newton updates the local reaction Jacobian. GMRES applies the Newton
    operator with a right local-block preconditioner. Backtracking accepts
    only a decreasing residual with positive conformation eigenvalues and
    trace below L^2. The full nonlinear residual decides Picard convergence.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = mesh_data["parameters"]
        solvent_viscosity_ratio = solvent_viscosity / (solvent_viscosity + polymer_viscosity)
        diffusion_strength = solvent_viscosity_ratio / (reynolds_number * schmidt_number) if ENABLE_DIFFUSION else 0.0
        velocity_gradient = gradient(U, mesh_data["A_inv_velocity"], phi_face_bc=Ubc, dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
                                     neumann_faces=mesh_data["velocity_neumann_faces"], face_flux=F, mesh_data=mesh_data,)
        residual_tolerance = POLYMER_ATOL + POLYMER_RTOL * jnp.maximum(1.0, jnp.max(jnp.abs(known)))

        def full_polymer_residual(log_conformation_components):
            return log_conformation_components - known - h * polymerRhs(log_conformation_components, F, velocity_gradient, mesh_data=mesh_data)

        def admissible(log_conformation_components):
            conformation, conformation_eigenvalues, eigenvectors = polymerValues(log_conformation_components)
            return (
                jnp.all(jnp.isfinite(conformation_eigenvalues))
                & jnp.all(conformation_eigenvalues > 0.0)
                & jnp.all(jnp.sum(conformation_eigenvalues, axis=1) < extensibility_limit * extensibility_limit)
            )

        def norm(full_residual):
            return jnp.max(jnp.abs(full_residual))

        full_residual = full_polymer_residual(guess)

        def continue_picard(iteration_values):
            picard_iteration, log_conformation_components, full_residual, stage_ok = iteration_values
            return (
                (picard_iteration < POLYMER_MAX_PICARD)
                & jnp.isfinite(norm(full_residual))
                & (norm(full_residual) > residual_tolerance)
                & stage_ok
            )

        def picard_iteration_step(iteration_values):
            picard_iteration, log_conformation_components, full_residual, stage_ok = iteration_values
            picard_base = log_conformation_components
            # The Picard base stays fixed throughout its Newton/GMRES solves.
            advection_at_picard_base, advection_linear_action = jax.linearize(
                lambda trial_log_conformation: polymerAdvection(trial_log_conformation, F, mesh_data=mesh_data), picard_base
            )

            if not ENABLE_DIFFUSION:
                diffusion_at_picard_base = jnp.zeros_like(picard_base)

                def diffusion_linear_action(log_conformation_direction):
                    return jnp.zeros_like(log_conformation_direction)

            else:
                conformation, conformation_eigenvalues, eigenvectors = polymerValues(picard_base)
                eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
                kappa, kappaLinear = jax.linearize(
                    lambda trial_log_conformation: MAD_coefficient(trial_log_conformation, mesh_data=mesh_data), conformation
                )
                lapA = laplacian_A(conformation, mesh_data=mesh_data)
                diffusion_at_picard_base = polymerVector(
                    MAD_diffusion(conformation, conformation_eigenvalues, eigenvectors, mesh_data=mesh_data, kappa=kappa, lapA=lapA).reshape(
                        Ncells, 3, 3
                    )
                )
                log_eigenvalues = jnp.log(conformation_eigenvalues)
                distance = jnp.abs(log_eigenvalues[:, :, None] - log_eigenvalues[:, None, :])
                derivative_coefficients = -jnp.expm1(-distance) / jnp.where(distance == 0.0, 1.0, distance)
                derivative_coefficients = jnp.where(distance == 0.0, 1.0, derivative_coefficients)
                exponential_derivative_coefficients = (
                    jnp.maximum(conformation_eigenvalues[:, :, None], conformation_eigenvalues[:, None, :]) * derivative_coefficients
                )
                gap = conformation_eigenvalues[:, :, None] - conformation_eigenvalues[:, None, :]
                logarithm_derivative_coefficients = 1.0 / expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :])
                zero_bc = jnp.zeros((Nfaces, 9), dtype=picard_base.dtype)

                # Linearize conformation and kappa; freeze the local logarithm map.
                def diffusion_linear_action(log_conformation_direction):
                    rotated = eigenvectors_transposed @ polymerMatrix(log_conformation_direction) @ eigenvectors
                    conformation_change = (eigenvectors @ (exponential_derivative_coefficients * rotated) @ eigenvectors_transposed).reshape(
                        Ncells, 9
                    )
                    op = mesh_data["polymer_operator_gpu"]
                    if "L" in op:
                        lap = op["L"] @ conformation_change
                        if "JS" in op:
                            flux = op["JS"] @ conformation_change
                            flux = flux - tensor_boundary(flux, mesh_data=mesh_data)
                            lap = lap + (mesh_data["face_divergence"] @ flux) / mesh_data["cell_volumes"][:, None]
                    else:
                        lap = laplacian_quadratic(
                            conformation_change,
                            mesh_data["q_polymer"],
                            zero_bc,
                            mesh_data["psi_dirichlet_faces"],
                            mesh_data["psi_neumann_faces"],
                            zero_bc,
                            mesh_data=mesh_data,
                        )
                    changeD = (
                        kappa[:, None, None] * lap.reshape(Ncells, 3, 3)
                        + kappaLinear(conformation_change.reshape(Ncells, 3, 3))[:, None, None] * lapA
                    )
                    return polymerVector(
                        eigenvectors
                        @ (logarithm_derivative_coefficients * (eigenvectors_transposed @ changeD @ eigenvectors))
                        @ eigenvectors_transposed
                    )

            def frozen_polymer_residual(newton_log_conformation):
                return (
                    newton_log_conformation - known + h * (advection_at_picard_base + advection_linear_action(newton_log_conformation - picard_base)) - 
                    h * (polymerReaction(newton_log_conformation, velocity_gradient, mesh_data["parameters"]) + diffusion_at_picard_base
                          + diffusion_linear_action(newton_log_conformation - picard_base)))

            newton_residual = frozen_polymer_residual(log_conformation_components)

            def continue_newton(iteration_values):
                newton_iteration, newton_log_conformation, newton_residual, newton_ok = iteration_values
                return (newton_iteration < POLYMER_MAX_NEWTON) & (norm(newton_residual) > residual_tolerance * 0.1) & newton_ok

            def newton_iteration_step(iteration_values):
                newton_iteration, newton_log_conformation, newton_residual, newton_ok = iteration_values
                reaction_jacobian = polymerJacobian(newton_log_conformation, velocity_gradient, mesh_data["parameters"])
                local_newton_blocks = jnp.eye(6)[None, :, :] - h * reaction_jacobian

                def apply_local_block_inverse(v):
                    return jnp.linalg.solve(local_newton_blocks, v.reshape(Ncells, 6)[..., None])[..., 0].reshape(-1)

                def apply_newton_operator(v):
                    log_conformation_direction = v.reshape(Ncells, 6)
                    result = (
                        log_conformation_direction
                        + h * advection_linear_action(log_conformation_direction)
                        - h * jnp.einsum("cij,cj->ci", reaction_jacobian, log_conformation_direction)
                        - h * diffusion_linear_action(log_conformation_direction)
                    )
                    return result.reshape(-1)

                residual_length = jnp.linalg.norm(newton_residual)

                def apply_right_preconditioned_operator(preconditioned_update):
                    return apply_newton_operator(apply_local_block_inverse(preconditioned_update))

                preconditioned_update, _ = gmres(apply_right_preconditioned_operator, -newton_residual.reshape(-1) / residual_length, tol=1e-11,
                                                 atol=0.0, restart=30, maxiter=10, solve_method="incremental",)
                newton_update = (residual_length * apply_local_block_inverse(preconditioned_update)).reshape(Ncells, 6)
                linear_residual_norm = jnp.linalg.norm(apply_newton_operator(newton_update.reshape(-1)) + newton_residual.reshape(-1))
                linear_solve_ok = jnp.isfinite(linear_residual_norm) & (linear_residual_norm <= 1e-8 * residual_length)
                previous_residual_norm = norm(newton_residual)

                def evaluate_trial_step(step_fraction):
                    trial_log_conformation = newton_log_conformation + step_fraction * newton_update
                    trial_residual = frozen_polymer_residual(trial_log_conformation)
                    trial_is_admissible = (
                        admissible(trial_log_conformation)
                        & jnp.isfinite(norm(trial_residual))
                        & (norm(trial_residual) < previous_residual_norm)
                    )
                    return trial_log_conformation, trial_residual, trial_is_admissible

                step_fraction = jnp.asarray(1.0, dtype=newton_log_conformation.dtype)
                trial_log_conformation, trial_residual, trial_is_admissible = evaluate_trial_step(step_fraction)

                def continue_backtracking(iteration_values):
                    return (iteration_values[0] < 20) & ~iteration_values[4]

                def halve_newton_step(iteration_values):
                    count, step_fraction, trial_log_conformation, trial_residual, trial_is_admissible = iteration_values
                    step_fraction = step_fraction * 0.5
                    trial_log_conformation, trial_residual, trial_is_admissible = evaluate_trial_step(step_fraction)
                    return (count + 1, step_fraction, trial_log_conformation, trial_residual, trial_is_admissible)

                count, step_fraction, trial_log_conformation, trial_residual, trial_is_admissible = jax.lax.while_loop(
                    continue_backtracking,
                    halve_newton_step,
                    (jnp.asarray(0), step_fraction, trial_log_conformation, trial_residual, trial_is_admissible),
                )
                jax.lax.cond(
                    ~(linear_solve_ok & trial_is_admissible),
                    lambda _: jax.debug.print(
                        "POLYMER_INNER_FAIL linear={l} line_search={a} relative_linear={r:.3e}",
                        l=linear_solve_ok,
                        a=trial_is_admissible,
                        r=linear_residual_norm / residual_length,
                        ordered=True,
                    ),
                    lambda _: None,
                    None,
                )
                return (
                    newton_iteration + 1,
                    jnp.where(trial_is_admissible, trial_log_conformation, newton_log_conformation),
                    jnp.where(trial_is_admissible, trial_residual, newton_residual),
                    newton_ok & linear_solve_ok & trial_is_admissible,
                )

            newton_iteration, log_conformation_components, newton_residual, stage_ok = jax.lax.while_loop(
                continue_newton, newton_iteration_step, (jnp.asarray(0), log_conformation_components, newton_residual, stage_ok)
            )
            return (picard_iteration + 1, log_conformation_components, full_polymer_residual(log_conformation_components), stage_ok)

        picard_iteration, log_conformation_components, full_residual, stage_ok = jax.lax.while_loop(
            continue_picard, picard_iteration_step, (jnp.asarray(0), guess, full_residual, jnp.asarray(True))
        )
        iteration_ok = stage_ok
        conformation, conformation_eigenvalues, eigenvectors = polymerValues(log_conformation_components)
        stage_ok = (
            stage_ok & admissible(log_conformation_components) & jnp.isfinite(norm(full_residual)) & (norm(full_residual) <= residual_tolerance)
        )
        jax.lax.cond(
            ~stage_ok,
            lambda _: jax.debug.print(
                "POLYMER_FAIL h={h:.3e} picard={k} inner_ok={o} residual={r:.3e} target={t:.3e}",
                h=h,
                k=picard_iteration,
                o=iteration_ok,
                r=norm(full_residual),
                t=residual_tolerance,
                ordered=True,
            ),
            lambda _: None,
            None,
        )
        return (
            log_conformation_components,
            conformation,
            conformation_eigenvalues,
            eigenvectors,
            polymerRhs(log_conformation_components, F, velocity_gradient, mesh_data=mesh_data),
            stage_ok,
            norm(full_residual),
        )
    return (MAD_coefficient, MAD_diffusion, expDerivative, expSecondDerivative, fene_stage1, fene_stage2, implicitPolymerNative,
            implicit_log_relaxation, logDerivative, logRelaxation, logTensor, log_stretch_pair, matrix_exp_3x3, polymerAdvection,
            polymerJacobian, polymerMatrix, polymerReaction, polymerRhs, polymerStretch, polymerValues, polymerVector, tau_stress,)


def build_implicit_polymer_stages(CORRECTION_RTOL, ENABLE_BACKPROP, POLYMER_MAX_PICARD, explicitMomentum, gradient, implicitPolymerAD,
    implicitPolymerNative, jax, jnp, mesh_jit, pack_state, polymerMatrix, polymerRhs, polymerValues, stokesFluidStage, stokesStageMomentum):
    @mesh_jit
    def implicitPolymer(known, guess, U, F, Ubc, h, *, mesh_data=None):
        """Choose the implicit polymer forward solve or its explicitly defined custom VJP."""
        if not ENABLE_BACKPROP:
            return implicitPolymerNative(known, guess, U, F, Ubc, h, mesh_data=mesh_data)

        x = (known, U, F, Ubc, h, mesh_data["parameters"])
        log_conformation_components, stage_ok, trial_residual = implicitPolymerAD(x, guess, mesh_data)
        conformation, conformation_eigenvalues, eigenvectors = polymerValues(log_conformation_components)
        velocity_gradient = gradient(U, mesh_data["A_inv_velocity"], phi_face_bc=Ubc, dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
                                     neumann_faces=mesh_data["velocity_neumann_faces"], face_flux=F, mesh_data=mesh_data,)
        return (log_conformation_components, conformation, conformation_eigenvalues, eigenvectors,
                 polymerRhs(log_conformation_components, F, velocity_gradient, mesh_data=mesh_data), stage_ok, trial_residual,)

    @mesh_jit
    def stokesPolymerStageNative(x, guesses, *, mesh_data=None):
        known, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U, p, vguess, P = guesses

        def forcing(P):
            return explicitMomentum(None, None, polymerMatrix(P), polymerValues(P)[0], Ubc, mesh_data=mesh_data)

        def continue_stage(carry):
            count, _, _, _, _, _, _, _, inner_ok, converged = carry
            return (count < POLYMER_MAX_PICARD) & inner_ok & ~converged

        def iterate(carry):
            count, U, p, vguess, P, old_forcing, prev_r, omega, _, _ = carry
            U, p, F, _, vguess, fluid_ok = stokesFluidStage(old_forcing, h, Ubc, (U, p, vguess), mesh_data=mesh_data, native=True)
            P, _, _, _, _, polymer_ok, _ = implicitPolymerNative(known, P, U, F, Ubc, h, mesh_data=mesh_data)
            new_forcing = forcing(P)
            momentum, momentum_rhs = stokesStageMomentum(U, p, new_forcing, Ubc, h, mesh_data=mesh_data)
            momentum_error = jnp.linalg.norm(momentum) / jnp.maximum(jnp.linalg.norm(momentum_rhs), 1e-30)
            # Continuity was checked by the fluid solve and is independent of the polymer update.
            inner_ok = fluid_ok & polymer_ok & jnp.isfinite(momentum_error)
            converged = inner_ok & (momentum_error <= CORRECTION_RTOL)

            r = new_forcing - old_forcing
            diff = r - prev_r
            denom = jnp.sum(diff * diff)
            scale = jnp.maximum(jnp.sum(r * r), jnp.sum(prev_r * prev_r))
            safe = (count > 0) & jnp.isfinite(denom) & (denom > 1e-14 * scale)
            trial_omega = -omega * jnp.sum(prev_r * diff) / jnp.where(safe, denom, 1.0)
            safe = safe & jnp.isfinite(trial_omega) & (trial_omega > 0)
            trial_forcing = old_forcing + trial_omega * r
            safe = safe & jnp.all(jnp.isfinite(trial_forcing))
            next_forcing = jnp.where(safe, trial_forcing, new_forcing)
            omega = jnp.where(safe, trial_omega, 1.0)

            return count + 1, U, p, vguess, P, next_forcing, r, omega, inner_ok, converged

        initial_forcing = forcing(P)
        prev_r = jnp.zeros_like(initial_forcing)
        omega = jnp.ones((), dtype=initial_forcing.dtype)
        _, U, p, vguess, P, _, _, _, _, ok = jax.lax.while_loop(
            continue_stage, iterate, (jnp.asarray(0), U, p, vguess, P, initial_forcing, prev_r, omega, jnp.asarray(True), jnp.asarray(False)))
        return jnp.concatenate((pack_state(U, p), P.reshape(-1))), vguess, ok
    return (implicitPolymer, stokesPolymerStageNative,)


def build_stokes_polymer_stage(ENABLE_BACKPROP, Ncells, gradient, jnp, polymerRhs, polymerValues, stokesPolymerStageAD, stokesPolymerStageNative,
    stokesStageFlux, unpack_state):
    def stokesPolymerStage(known, Pguess, h, Ubc, guesses, *, mesh_data=None):
        x = (known, Ubc, h, mesh_data["parameters"])
        guesses = (*guesses, Pguess)
        if ENABLE_BACKPROP:
            solution, vguess, ok = stokesPolymerStageAD(x, guesses, mesh_data)
        else:
            solution, vguess, ok = stokesPolymerStageNative(x, guesses, mesh_data=mesh_data)
        U, p = unpack_state(solution[:4 * Ncells])
        P = solution[4 * Ncells:].reshape(Ncells, 6)
        F, W = stokesStageFlux(U, p, Ubc, mesh_data=mesh_data)
        gradU = gradient(U, mesh_data["A_inv_velocity"], phi_face_bc=Ubc, dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
                         neumann_faces=mesh_data["velocity_neumann_faces"], face_flux=F, mesh_data=mesh_data)
        rhs = polymerRhs(P, F, gradU, mesh_data=mesh_data)
        A, eigenvalues, R = polymerValues(P)
        max_known = jnp.max(jnp.sum(polymerValues(known)[1], axis=1))
        max_trace = jnp.max(jnp.sum(eigenvalues, axis=1))
        L2 = mesh_data["parameters"][1] ** 2
        diagnostics = (max_known, max_trace, L2 - max_known, L2 - max_trace, ok)
        return (U, p, F, W, vguess, ok), P, A, eigenvalues, R, rhs, diagnostics
    return (stokesPolymerStage,)
