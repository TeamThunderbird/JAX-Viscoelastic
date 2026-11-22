"""Log-conformation transport, relaxation, stress and polymer stage solves."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres


def build_polymer(
    A_bc, A_inv_psi, L, Ncells,
    Nfaces, POLYMER_ATOL, POLYMER_MAX_NEWTON, POLYMER_MAX_PICARD,
    POLYMER_RTOL, PSEUDO_2D, Wi, coupled_boundary,
    delta, divergence_advection, eps, gamma,
    gradient, kMAD, laplacian_A, mesh_jit,
    operators, psi_dirichlet_faces, psi_neumann_faces, tensor_boundary,
):
    conformation_bc = A_bc

    #Recover conformation from its symmetric logarithm.
    @jax.jit
    def matrix_exp_3x3(Psi):
        eigvals, R = jnp.linalg.eigh(Psi)
        expLambda = jnp.diag(jnp.exp(eigvals))
        return R @ expLambda @ R.T


    #Evaluate optional conformation diffusion in log variables.
    @jax.jit
    def MAD_diffusion(A, eigvals, R):
        A_vec = A.reshape(Ncells, 9)
        A_bc = conformation_bc
        gradA = gradient(A_vec, A_inv_psi, A_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)))
        gradmag = jnp.sqrt(jnp.sum(gradA**2, axis=-1))
        Q = jnp.sum(gradmag, axis=1)
        Qmax = jnp.max(Q)
        kappa = jax.lax.cond(Qmax > 0.0, lambda _: kMAD*Q/Qmax, lambda _: jnp.zeros_like(Q), operand=None)
        lapA = laplacian_A(A)
        DA = kappa[:,None,None]*lapA
        RT = R.transpose(0, 2, 1)
        DA_tilde = RT @ DA @ R
        li = eigvals[:,:,None]
        lj = eigvals[:,None,:]
        logli = jnp.log(li)
        loglj = jnp.log(lj)
        gap = li - lj
        G = jnp.where(jnp.abs(gap) >= eps, (logli - loglj)/gap, 2.0/(li + lj))
        Dpsi_tilde = G*DA_tilde
        Dpsi = R @ Dpsi_tilde @ RT
        return Dpsi.reshape(Ncells, 9)


    #Solve the local FENE-P relaxation equation.
    @jax.jit
    def implicit_log_relaxation(mu_known, coe, L):
        c = coe
        L2 = L**2
        def lambda_from_f(f):
            a = jnp.log(c) - mu_known + c*f[:,None]
            z = jnp.where(a > 1.0, jnp.log(jnp.maximum(a, 1e-30)), a)
            def newton_y(_, z):
                ez = jnp.exp(z)
                R = ez + z - a
                dR = ez + 1.0
                return z - R/dR
            z = jax.lax.fori_loop(0, 8, newton_y, z)
            lam = c*jnp.exp(-z)
            return lam

        def G(f):
            lam = lambda_from_f(f)
            T = jnp.sum(lam, axis=1)
            return T - (L2 - (L2 - 3.0)/f)

        flo = jnp.full(mu_known.shape[0], (L2 - 3.0)/L2)
        fhi = jnp.full(mu_known.shape[0], 2.0)

        def expand_bracket(_, fhi):
            need_expand = G(fhi) > 0.0
            return jnp.where(need_expand, 2.0*fhi, fhi)

        fhi = jax.lax.fori_loop(0, 30, expand_bracket, fhi)

        def newton(_, state):
            flo, fhi, f = state
            lam = lambda_from_f(f)
            Gval = jnp.sum(lam, axis=1) - (L2 - (L2 - 3.0)/f)
            dG = -jnp.sum(c*lam**2/(lam + c), axis=1) - (L2 - 3.0)/f**2
            converged = jnp.abs(Gval) < 1e-12*(L2 + jnp.sum(lam, axis=1))
            flo_new = jnp.where(Gval > 0.0, f, flo)
            fhi_new = jnp.where(Gval > 0.0, fhi, f)
            f_newton = f - Gval/dG
            f_bisect = 0.5*(flo_new + fhi_new)
            valid = jnp.isfinite(f_newton) & (f_newton > flo_new) & (f_newton < fhi_new)
            f_next = jnp.where(valid, f_newton, f_bisect)
            flo = jnp.where(converged, flo, flo_new)
            fhi = jnp.where(converged, fhi, fhi_new)
            f = jnp.where(converged, f, f_next)
            return flo, fhi, f

        f = 0.5*(flo + fhi)
        flo, fhi, f = jax.lax.fori_loop(0, 30, newton, (flo, fhi, f))

        # Final safeguarded Newton polish
        Gval = G(f)
        lam = lambda_from_f(f)
        dG = -jnp.sum(c*lam**2/(lam + c), axis=1) - (L2 - 3.0)/f**2
        f_newton = f - Gval/dG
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
            & (f >= (L2 - 3.0)/L2)
            & (T > 0.0)
            & (T < L2)
            & (jnp.abs(G(f))/(L2 + jnp.sum(lam, axis=1)) < 1e-10)
        )
        return mu, lam, f, T_known_max, T_final_max, gap_known_min, gap_final_min, root_ok


    #Evaluate stretching with the coincident-eigenvalue limit.
    @jax.jit
    def log_stretch_pair(lambda_i, lambda_j, m_ij, m_ji):
        d = jnp.log(lambda_j) - jnp.log(lambda_i)
        a = jnp.abs(d)
        safe_a = jnp.where(a == 0.0, 1.0, a)
        factor = jnp.where(a == 0.0, 1.0 + 0.5*a, safe_a/(-jnp.expm1(-safe_a)))
        q = jnp.exp(-a)
        return factor*jnp.where(d >= 0.0, m_ij + q*m_ji, q*m_ij + m_ji)


    #First retained explicit-transport polymer stage.
    def fene_stage1(F_n, u_n, v_n, w_n, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, An, eigvals_n, R_n, dt, Wi, L, i, U_bc=None, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        A_inv_psi = mesh_data['A_inv_psi']
        A_inv_velocity = mesh_data['A_inv_velocity']
        psi_dirichlet_faces = mesh_data['psi_dirichlet_faces']
        psi_neumann_faces = mesh_data['psi_neumann_faces']
        u_bc = mesh_data['u_bc']
        v_bc = mesh_data['v_bc']
        velocity_dirichlet_faces = mesh_data['velocity_dirichlet_faces']
        velocity_neumann_faces = mesh_data['velocity_neumann_faces']
        w_bc = mesh_data['w_bc']
        U_bc = jnp.stack((u_bc, v_bc, w_bc), axis=1) if U_bc is None else U_bc
        Psi_n_vec = jnp.stack([psi11,psi12,psi13,psi21,psi22,psi23,psi31,psi32,psi33], axis=1)

        eigvals_known1 = eigvals_n
        R_known1 = R_n

        gradU = gradient(jnp.stack((u_n, v_n, w_n), axis=1), A_inv_velocity, phi_face_bc=U_bc, dirichlet_faces=velocity_dirichlet_faces,
            neumann_faces=velocity_neumann_faces, neumann_bc=jnp.zeros((Nfaces, 3)), face_flux=F_n, mesh_data=mesh_data)

        Mtilde = R_known1.transpose(0, 2, 1) @ gradU @ R_known1
        m11 = Mtilde[:,0,0]
        m12 = Mtilde[:,0,1]
        m13 = Mtilde[:,0,2]

        m21 = Mtilde[:,1,0]
        m22 = Mtilde[:,1,1]
        m23 = Mtilde[:,1,2]

        m31 = Mtilde[:,2,0]
        m32 = Mtilde[:,2,1]
        m33 = Mtilde[:,2,2]

        lambda1 = eigvals_known1[:,0]
        lambda2 = eigvals_known1[:,1]
        lambda3 = eigvals_known1[:,2]

        W12 = log_stretch_pair(lambda1, lambda2, m12, m21)
        W13 = log_stretch_pair(lambda1, lambda3, m13, m31)
        W23 = log_stretch_pair(lambda2, lambda3, m23, m32)

        z = jnp.zeros_like(W12)

        W_tilde = jnp.stack([z,W12,W13,W12,z,W23,W13,W23,z], axis=1).reshape(Ncells, 3, 3)

        RT = R_known1.transpose(0, 2, 1)

        Bdiag = jnp.stack([m11,m22,m33], axis=1)

        W = R_known1 @ W_tilde @ RT
        B = (R_known1*Bdiag[:,None,:]) @ RT

        psi_bc = mesh_data['psi_bc']

        ADV = divergence_advection(F_n, A_inv_psi, Psi_n_vec, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)),
            mesh_data=mesh_data)

        Dpsi_MAD = MAD_diffusion(An, eigvals_known1, R_known1) if kMAD != 0.0 else jnp.zeros_like(Psi_n_vec)

        RHS = -ADV + W.reshape(Ncells, 9) + 2.0*B.reshape(Ncells, 9) + Dpsi_MAD

        Khat1 = RHS

        Psi_known1_vec = Psi_n_vec + gamma*dt*Khat1
        Psi_known1 = Psi_known1_vec.reshape(Ncells, 3, 3)

        mu_known1, R_1 = jnp.linalg.eigh(Psi_known1)

        coe1 = gamma*(dt/Wi)

        mu_stage1, eigvals_1, f1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1 = implicit_log_relaxation(mu_known1, coe1, L)

        RT_1 = R_1.transpose(0, 2, 1)

        Psi_stage1 = (R_1*mu_stage1[:,None,:]) @ RT_1
        A1 = (R_1*eigvals_1[:,None,:]) @ RT_1

        return Psi_stage1, A1, eigvals_1, R_1, f1, Khat1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1


    #Second retained explicit-transport polymer stage.
    def fene_stage2(F1, u1, v1, w1, Psi_n_vec, Psi1, A1, eigvals_1, R_1, f1, Khat1, dt, Wi, L, i, U_bc=None, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        A_inv_psi = mesh_data['A_inv_psi']
        A_inv_velocity = mesh_data['A_inv_velocity']
        psi_dirichlet_faces = mesh_data['psi_dirichlet_faces']
        psi_neumann_faces = mesh_data['psi_neumann_faces']
        u_bc = mesh_data['u_bc']
        v_bc = mesh_data['v_bc']
        velocity_dirichlet_faces = mesh_data['velocity_dirichlet_faces']
        velocity_neumann_faces = mesh_data['velocity_neumann_faces']
        w_bc = mesh_data['w_bc']
        U_bc = jnp.stack((u_bc, v_bc, w_bc), axis=1) if U_bc is None else U_bc
        I = jnp.eye(3)[None,:,:]
        psi_bc = mesh_data['psi_bc']

        gradU_1 = gradient(jnp.stack((u1, v1, w1), axis=1), A_inv_velocity, phi_face_bc=U_bc, dirichlet_faces=velocity_dirichlet_faces,
            neumann_faces=velocity_neumann_faces, neumann_bc=jnp.zeros((Nfaces, 3)), face_flux=F1, mesh_data=mesh_data)

        Mtilde1 = R_1.transpose(0, 2, 1) @ gradU_1 @ R_1
        m11_1 = Mtilde1[:,0,0]
        m12_1 = Mtilde1[:,0,1]
        m13_1 = Mtilde1[:,0,2]

        m21_1 = Mtilde1[:,1,0]
        m22_1 = Mtilde1[:,1,1]
        m23_1 = Mtilde1[:,1,2]

        m31_1 = Mtilde1[:,2,0]
        m32_1 = Mtilde1[:,2,1]
        m33_1 = Mtilde1[:,2,2]

        lambda1_1 = eigvals_1[:,0]
        lambda2_1 = eigvals_1[:,1]
        lambda3_1 = eigvals_1[:,2]

        W12_1 = log_stretch_pair(lambda1_1, lambda2_1, m12_1, m21_1)
        W13_1 = log_stretch_pair(lambda1_1, lambda3_1, m13_1, m31_1)
        W23_1 = log_stretch_pair(lambda2_1, lambda3_1, m23_1, m32_1)

        z = jnp.zeros_like(W12_1)

        W_tilde_1 = jnp.stack([z,W12_1,W13_1,W12_1,z,W23_1,W13_1,W23_1,z], axis=1).reshape(Ncells, 3, 3)

        RT_1 = R_1.transpose(0, 2, 1)

        Bdiag_1 = jnp.stack([m11_1,m22_1,m33_1], axis=1)

        W_1 = R_1 @ W_tilde_1 @ RT_1
        B_1 = (R_1*Bdiag_1[:,None,:]) @ RT_1

        Psi_vec_1 = Psi1.reshape(Ncells, 9)

        ADV_1 = divergence_advection(F1, A_inv_psi, Psi_vec_1, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)),
            mesh_data=mesh_data)

        Dpsi_MAD_1 = MAD_diffusion(A1, eigvals_1, R_1) if kMAD != 0.0 else jnp.zeros_like(Psi_vec_1)

        RHS_1 = -ADV_1 + W_1.reshape(Ncells, 9) + 2.0*B_1.reshape(Ncells, 9) + Dpsi_MAD_1

        Khat2 = RHS_1

        A1_inv = (R_1*(1.0/eigvals_1)[:,None,:]) @ RT_1
        K1_mat = (A1_inv - f1[:,None,None]*I)/Wi
        K1 = K1_mat.reshape(Ncells, 9)

        Psi_known2_vec = Psi_n_vec + dt*(delta*Khat1 + (1.0 - delta)*Khat2 + (1.0 - gamma)*K1)
        Psi_known2 = Psi_known2_vec.reshape(Ncells, 3, 3)

        mu_known2, R_2 = jnp.linalg.eigh(Psi_known2)

        coe2 = gamma*(dt/Wi)

        mu_stage2, eigvals_2, f2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2 = implicit_log_relaxation(mu_known2, coe2, L)

        RT_2 = R_2.transpose(0, 2, 1)

        Psi_stage2 = (R_2*mu_stage2[:,None,:]) @ RT_2
        A2 = (R_2*eigvals_2[:,None,:]) @ RT_2

        return Psi_stage2, A2, eigvals_2, R_2, f2, Khat2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2


    #Evaluate the dimensionless polymer stress.
    @jax.jit
    def tau_stress(A, L, i):
        traceA = jnp.trace(A, axis1=1, axis2=2)
        denom = jnp.maximum(L**2 - traceA, eps)
        f = (L**2 - 3.0)/denom
        I = jnp.eye(3)[None,:,:]
        tau = f[:,None,None]*A - I
        return tau


    #Reconstruct conformation at faces and evaluate polymer force.
    @mesh_jit
    def div_tau(tau, *, mesh_data=None):
        f = 1.0 + jnp.trace(tau, axis1=1, axis2=2)/(L*L)
        A = (tau + jnp.eye(3)[None,:,:])/f[:,None,None]
        A_vec = A.reshape(Ncells, 9)
        A_bc = mesh_data['A_bc']
        op = mesh_data['polymer_operator_gpu']
        connected = mesh_data['is_connected']
        weight = mesh_data['interp_weight']
        A_owner = op['E'][0] @ A_vec + op['EB'][0] @ A_bc
        A_neigh = op['E'][1] @ A_vec + op['EB'][1] @ A_bc
        A_inner = weight[:,None]*A_owner + (1.0 - weight)[:,None]*A_neigh
        A_wall = jnp.where(mesh_data['psi_dirichlet_faces'][:,None], A_bc, A_owner)
        A_wall = tensor_boundary(A_wall, mesh_data=mesh_data) if coupled_boundary else jnp.where(mesh_data['tensor_symmetry_odd'], 0.0, A_wall)
        A_face = jnp.where(connected[:,None], A_inner, A_wall)
        sf = mesh_data['Sf']
        gradA = jnp.stack([mesh_data['face_divergence'] @ (A_face*sf[:,j,None]) for j in range(3)], axis=2)
        gradA = (gradA/mesh_data['cell_volumes'][:,None,None]).reshape(Ncells, 3, 3, 3)
        if PSEUDO_2D:
            gradA = gradA.at[:,:,:,2].set(0.0)  # front/back planes carry no derivative
        divA = sum(gradA[:,:,j,j] for j in range(3))
        grad_trace = sum(gradA[:,j,j,:] for j in range(3))
        grad_f = (f*f/(L*L - 3.0))[:,None]*grad_trace
        force = f[:,None]*divA + jnp.einsum('nij,nj->ni', A, grad_f)
        return force[:,0], force[:,1], force[:,2]


    #Expand the six symmetric components into a tensor.
    @jax.jit
    def polymerMatrix(P):
        Q = jnp.zeros((P.shape[0], 3, 3), dtype=P.dtype)
        for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
            Q = Q.at[:,i,j].set(P[:,k]).at[:,j,i].set(P[:,k])
        return Q


    #Store the six independent symmetric components.
    @jax.jit
    def polymerVector(Q):
        return jnp.stack([Q[:,i,j] for i,j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)


    #Recover conformation and its eigendecomposition.
    @jax.jit
    def polymerValues(P):
        mu, R = jnp.linalg.eigh(polymerMatrix(P))
        lam = jnp.exp(mu)
        A = (R*lam[:,None,:]) @ R.transpose(0, 2, 1)
        return A, lam, R


    #Evaluate stretching in log-conformation variables.
    @jax.jit
    def polymerStretch(P, GradU):
        A, lam, R = polymerValues(P)
        M = R.transpose(0, 2, 1) @ GradU @ R
        W = jnp.zeros_like(M)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            value = log_stretch_pair(lam[:,i], lam[:,j], M[:,i,j], M[:,j,i])
            W = W.at[:,i,j].set(value).at[:,j,i].set(value)
        for i in range(3):
            W = W.at[:,i,i].set(2.0*M[:,i,i])
        return polymerVector(R @ W @ R.transpose(0, 2, 1))


    #Combine stretching and relaxation.
    @jax.jit
    def polymerReaction(P, GradU):
        A, lam, R = polymerValues(P)
        f = (L*L - 3.0)/(L*L - jnp.sum(lam, axis=1))
        inverse = (R*(1.0/lam)[:,None,:]) @ R.transpose(0, 2, 1)
        relaxation = (inverse - f[:,None,None]*jnp.eye(3)[None,:,:])/Wi
        return polymerStretch(P, GradU) + polymerVector(relaxation)


    #Evaluate the local derivative for the implicit solve.
    @jax.jit
    def polymerJacobian(P, GradU):
        # Differentiate the stiff relaxation exactly. The exponential divided
        # difference has its analytic limit when two eigenvalues coincide.
        A, lam, R = polymerValues(P)
        mu = jnp.log(lam)
        distance = jnp.abs(mu[:,:,None] - mu[:,None,:])
        divided = -jnp.expm1(-distance)/jnp.where(distance == 0., 1., distance)
        divided = jnp.where(distance == 0., 1., divided)
        inverseDivided = jnp.maximum(1./lam[:,:,None], 1./lam[:,None,:])*divided
        gap = L*L - jnp.sum(lam, axis=1)
        f = (L*L - 3.)/gap

        def column(j):
            unit = jnp.zeros_like(P).at[:,j].set(1.)
            Z = polymerMatrix(unit)
            rotated = R.transpose(0, 2, 1) @ Z @ R
            inverseDerivative = R @ (inverseDivided*rotated) @ R.transpose(0, 2, 1)
            traceDerivative = jnp.sum(lam*jnp.diagonal(rotated, axis1=1, axis2=2), axis=1)
            relaxation = -(inverseDerivative + (f*traceDerivative/gap)[:,None,None]*jnp.eye(3)[None,:,:])/Wi
            # Only the smooth stretching map uses a central numerical derivative;
            # no eigenvector automatic differentiation or singular f differences.
            step = jnp.finfo(P.dtype).eps**(1./3.)*(1. + jnp.abs(P[:,j]))
            change = unit*step[:,None]
            stretching = (polymerStretch(P + change, GradU) - polymerStretch(P - change, GradU))/(2.*step[:,None])
            return stretching + polymerVector(relaxation)

        # A native loop compiles this local derivative once, rather than expanding
        # six copies of its eigendecompositions inside every Newton stage.
        return jax.lax.map(column, jnp.arange(6)).transpose(1, 2, 0)


    #Transport log-conformation with the selected advection scheme.
    @mesh_jit
    def polymerAdvection(P, F, *, mesh_data=None):
        value = divergence_advection(F, mesh_data['A_inv_psi'], polymerMatrix(P).reshape(Ncells, 9), mesh_data['psi_bc'],
            mesh_data['psi_dirichlet_faces'], mesh_data['psi_neumann_faces'], mesh_data=mesh_data)
        return polymerVector(value.reshape(Ncells, 3, 3))


    #Combine reaction, advection and optional diffusion.
    @mesh_jit
    def polymerRhs(P, F, GradU, *, mesh_data=None):
        value = polymerReaction(P, GradU) - polymerAdvection(P, F, mesh_data=mesh_data)
        if kMAD != 0.0:
            A, lam, R = polymerValues(P)
            value = value + polymerVector(MAD_diffusion(A, lam, R).reshape(Ncells, 3, 3))
        return value


    #Solve the nonlinear polymer stage at fixed velocity and flux.
    @mesh_jit
    def implicitPolymer(known, guess, U, F, Ubc, h, *, mesh_data=None):
        GradU = gradient(U, mesh_data['A_inv_velocity'], phi_face_bc=Ubc, dirichlet_faces=mesh_data['velocity_dirichlet_faces'],
            neumann_faces=mesh_data['velocity_neumann_faces'], face_flux=F, mesh_data=mesh_data)
        target = POLYMER_ATOL + POLYMER_RTOL*jnp.maximum(1., jnp.max(jnp.abs(known)))

        def fullResidual(P):
            return P - known - h*polymerRhs(P, F, GradU, mesh_data=mesh_data)

        def admissible(P):
            A, lam, R = polymerValues(P)
            return jnp.all(jnp.isfinite(lam)) & jnp.all(lam > 0.) & jnp.all(jnp.sum(lam, axis=1) < L*L)

        def norm(r):
            return jnp.max(jnp.abs(r))

        r = fullResidual(guess)

        def picardCondition(c):
            k, P, r, ok = c
            return (k < POLYMER_MAX_PICARD) & jnp.isfinite(norm(r)) & (norm(r) > target) & ok

        def picard(c):
            k, P, r, ok = c
            base = P
            adv = polymerAdvection(base, F, mesh_data=mesh_data)

            def advLinear(Z):
                return jax.jvp(lambda Q: polymerAdvection(Q, F, mesh_data=mesh_data), (base,), (Z,))[1]

            def diffusion(Q):
                if kMAD == 0.0:
                    return jnp.zeros_like(Q)
                A, lam, R = polymerValues(Q)
                return polymerVector(MAD_diffusion(A, lam, R).reshape(Ncells, 3, 3))

            diffusionBase = diffusion(base)

            def frozenResidual(Q):
                return Q - known + h*(adv + advLinear(Q - base)) - h*(polymerReaction(Q, GradU) + diffusionBase)

            rr = frozenResidual(P)

            def newtonCondition(c):
                it, Q, rr, good = c
                return (it < POLYMER_MAX_NEWTON) & (norm(rr) > target*.1) & good

            def newton(c):
                it, Q, rr, good = c
                local = polymerJacobian(Q, GradU)
                diagonal = jnp.eye(6)[None,:,:] - h*local

                def precondition(v):
                    return jnp.linalg.solve(diagonal, v.reshape(Ncells, 6)[...,None])[...,0].reshape(-1)

                def action(v):
                    Z = v.reshape(Ncells, 6)
                    result = Z + h*advLinear(Z) - h*jnp.einsum('cij,cj->ci', local, Z)
                    return result.reshape(-1)

                length = jnp.linalg.norm(rr)

                def right(y):
                    return action(precondition(y))

                y, _ = gmres(right, -rr.reshape(-1)/length, tol=1e-11, atol=0., restart=30, maxiter=10, solve_method='incremental')
                change = (length*precondition(y)).reshape(Ncells, 6)
                linearError = jnp.linalg.norm(action(change.reshape(-1)) + rr.reshape(-1))
                linearOk = jnp.isfinite(linearError) & (linearError <= 1e-8*length)
                old = norm(rr)

                def trial(alpha):
                    value = Q + alpha*change
                    error = frozenResidual(value)
                    accept = admissible(value) & jnp.isfinite(norm(error)) & (norm(error) < old)
                    return value, error, accept

                alpha = jnp.asarray(1., dtype=Q.dtype)
                value, error, accept = trial(alpha)

                def lsCondition(c):
                    return (c[0] < 20) & ~c[4]

                def ls(c):
                    count, alpha, value, error, accept = c
                    alpha = alpha*.5
                    value, error, accept = trial(alpha)
                    return count + 1, alpha, value, error, accept

                count, alpha, value, error, accept = jax.lax.while_loop(lsCondition, ls, (jnp.asarray(0), alpha, value, error, accept))
                return it + 1, jnp.where(accept, value, Q), jnp.where(accept, error, rr), good & linearOk & accept

            it, P, rr, ok = jax.lax.while_loop(newtonCondition, newton, (jnp.asarray(0), P, rr, ok))
            return k + 1, P, fullResidual(P), ok

        k, P, r, ok = jax.lax.while_loop(picardCondition, picard, (jnp.asarray(0), guess, r, jnp.asarray(True)))
        A, lam, R = polymerValues(P)
        ok = ok & admissible(P) & jnp.isfinite(norm(r)) & (norm(r) <= target)
        return P, A, lam, R, polymerRhs(P, F, GradU, mesh_data=mesh_data), ok, norm(r)


    return (
        matrix_exp_3x3, MAD_diffusion, implicit_log_relaxation,
        log_stretch_pair, fene_stage1, fene_stage2,
        tau_stress, div_tau, polymerMatrix,
        polymerVector, polymerValues, polymerStretch,
        polymerReaction, polymerJacobian, polymerAdvection,
        polymerRhs, implicitPolymer,
    )
