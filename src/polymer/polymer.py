"""Log-conformation transport, relaxation, stress and polymer stage solves."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres


from backprop.derivatives import implicit_backward, expDerivative, logDerivative

def build_polymer(
    A_bc, A_inv_psi, L, Ncells,
    Nfaces, POLYMER_ATOL, POLYMER_MAX_NEWTON, POLYMER_MAX_PICARD,
    POLYMER_RTOL, PSEUDO_2D, Wi, coupled_boundary,
    delta, divergence_advection, eps, gamma,
    gradient, kMAD, laplacian_A, mesh_jit,
    operators, psi_dirichlet_faces, psi_neumann_faces, tensor_boundary,
    *, ENABLE_BACKPROP=False, ENABLE_DIFFUSION=False, DEFAULT_PARAMETERS=None, laplacian_quadratic=None,
):
    if DEFAULT_PARAMETERS is None:
        DEFAULT_PARAMETERS = operators['parameters']

    #==============================================================================================================
    #Conformation recovery and optional diffusion
    #==============================================================================================================
    @jax.custom_jvp
    @jax.jit
    def matrix_exp_3x3(Psi):
        eigvals, R = jnp.linalg.eigh(Psi)
        expLambda = jnp.diag(jnp.exp(eigvals))
        return R @ expLambda @ R.T


    @mesh_jit
    def MAD_coefficient(A, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        A_vec = A.reshape(Ncells, 9)
        A_bc = mesh_data['A_bc']
        gradA = gradient(A_vec, mesh_data['A_inv_psi'], A_bc, mesh_data['psi_dirichlet_faces'], mesh_data['psi_neumann_faces'], jnp.zeros((Nfaces, 9)), mesh_data=mesh_data)
        gradmag2 = jnp.sum(gradA**2, axis=-1)
        # Use a zero subgradient only at an exactly zero norm.
        gradmag = jnp.where(gradmag2 == 0., 0., jnp.sqrt(jnp.where(gradmag2 == 0., 1., gradmag2)))
        Q = jnp.sum(gradmag, axis=1)
        Qmax = jnp.max(Q)
        kappa = jax.lax.cond(Qmax > 0.0, lambda _: kMAD*Q/Qmax, lambda _: jnp.zeros_like(Q), operand=None)
        return kappa


    @mesh_jit
    def MAD_diffusion(A, eigvals, R, *, mesh_data=None, kappa=None, lapA=None):
        if kappa is None:
            kappa = MAD_coefficient(A, mesh_data=mesh_data)
        if lapA is None:
            lapA = laplacian_A(A, mesh_data=mesh_data)
        DA = kappa[:,None,None]*lapA
        return logTensor(A, DA, eigvals, R).reshape(Ncells, 9)


    #==============================================================================================================
    #Local relaxation and explicit polymer stages
    #==============================================================================================================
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


    @jax.jit
    def log_stretch_pair(lambda_i, lambda_j, m_ij, m_ji):
        d = jnp.log(lambda_j) - jnp.log(lambda_i)
        a = jnp.abs(d)
        safe_a = jnp.where(a == 0.0, 1.0, a)
        factor = jnp.where(a == 0.0, 1.0 + 0.5*a, safe_a/(-jnp.expm1(-safe_a)))
        q = jnp.exp(-a)
        return factor*jnp.where(d >= 0.0, m_ij + q*m_ji, q*m_ij + m_ji)


    def fene_stage1(F_n, u_n, v_n, w_n, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, An, eigvals_n, R_n, dt, Wi, L, i, U_bc=None, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        _, _, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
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

        psi_bc = mesh_data['psi_bc']

        ADV = divergence_advection(F_n, A_inv_psi, Psi_n_vec, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)),
            mesh_data=mesh_data)

        Dpsi_MAD = MAD_diffusion(An, eigvals_known1, R_known1, mesh_data=mesh_data) if ENABLE_DIFFUSION else jnp.zeros_like(Psi_n_vec)

        RHS = -ADV + polymerMatrix(polymerStretch(polymerVector(Psi_n_vec.reshape(Ncells, 3, 3)), gradU)).reshape(Ncells, 9) + Dpsi_MAD

        Khat1 = RHS

        Psi_known1_vec = Psi_n_vec + gamma*dt*Khat1
        Psi_known1 = Psi_known1_vec.reshape(Ncells, 3, 3)

        coe1 = gamma*(dt/Wi)
        Psi_stage1, A1, eigvals_1, R_1, f1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1 = logRelaxation(Psi_known1, coe1, L)

        return Psi_stage1, A1, eigvals_1, R_1, f1, Khat1, Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1


    def fene_stage2(F1, u1, v1, w1, Psi_n_vec, Psi1, A1, eigvals_1, R_1, f1, Khat1, dt, Wi, L, i, U_bc=None, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = operators
        _, _, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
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

        Psi_vec_1 = Psi1.reshape(Ncells, 9)

        ADV_1 = divergence_advection(F1, A_inv_psi, Psi_vec_1, psi_bc, psi_dirichlet_faces, psi_neumann_faces, jnp.zeros((Nfaces, 9)),
            mesh_data=mesh_data)

        Dpsi_MAD_1 = MAD_diffusion(A1, eigvals_1, R_1, mesh_data=mesh_data) if ENABLE_DIFFUSION else jnp.zeros_like(Psi_vec_1)

        RHS_1 = -ADV_1 + polymerMatrix(polymerStretch(polymerVector(Psi1), gradU_1)).reshape(Ncells, 9) + Dpsi_MAD_1

        Khat2 = RHS_1

        A1_inv = jnp.linalg.inv(A1)
        K1_mat = (A1_inv - f1[:,None,None]*I)/Wi
        K1 = K1_mat.reshape(Ncells, 9)

        Psi_known2_vec = Psi_n_vec + dt*(delta*Khat1 + (1.0 - delta)*Khat2 + (1.0 - gamma)*K1)
        Psi_known2 = Psi_known2_vec.reshape(Ncells, 3, 3)

        coe2 = gamma*(dt/Wi)
        Psi_stage2, A2, eigvals_2, R_2, f2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2 = logRelaxation(Psi_known2, coe2, L)

        return Psi_stage2, A2, eigvals_2, R_2, f2, Khat2, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2


    #==============================================================================================================
    #Polymer stress and conservative force
    #==============================================================================================================
    @jax.jit
    def tau_stress(A, L, i):
        traceA = jnp.trace(A, axis1=1, axis2=2)
        denom = jnp.maximum(L**2 - traceA, eps)
        f = (L**2 - 3.0)/denom
        I = jnp.eye(3)[None,:,:]
        tau = f[:,None,None]*A - I
        return tau


    @mesh_jit
    def div_tau(tau, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        op = mesh_data['polymer_operator_gpu']
        bc = tau_stress(mesh_data['A_bc'].reshape(Nfaces,3,3),L,0).reshape(Nfaces,9)
        values = tau.reshape(Ncells,9)
        owner = op['E'][0] @ values + op['EB'][0] @ bc
        neighbour = op['E'][1] @ values + op['EB'][1] @ bc
        weight = mesh_data['interp_weight']
        boundary = jnp.where(mesh_data['psi_dirichlet_faces'][:,None],bc,owner)
        boundary = tensor_boundary(boundary,mesh_data=mesh_data) if coupled_boundary else jnp.where(mesh_data['tensor_symmetry_odd'],0.,boundary)
        face = jnp.where(mesh_data['is_connected'][:,None],weight[:,None]*owner+(1-weight)[:,None]*neighbour,boundary)
        sf = mesh_data['Sf']
        if PSEUDO_2D:
            sf = sf.at[:,2].set(0.0)
        traction = jnp.einsum('fij,fj->fi',face.reshape(Nfaces,3,3),sf)
        force = (mesh_data['face_divergence'] @ traction)/mesh_data['cell_volumes'][:,None]
        return force[:,0],force[:,1],force[:,2]


    #==============================================================================================================
    #Tensor storage and constitutive terms
    #==============================================================================================================
    @jax.jit
    def polymerMatrix(P):
        Q = jnp.stack([P[:,0], P[:,3], P[:,4], P[:,3], P[:,1], P[:,5], P[:,4], P[:,5], P[:,2]], axis=1)
        return Q.reshape(P.shape[0], 3, 3)


    @jax.jit
    def polymerVector(Q):
        return jnp.stack([Q[:,i,j] for i,j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))], axis=1)


    @jax.custom_jvp
    @jax.jit
    def polymerValues(P):
        mu, R = jnp.linalg.eigh(polymerMatrix(P))
        lam = jnp.exp(mu)
        # Sum the three local tensor products directly so XLA can fuse them.
        A = jnp.sum((R*lam[:,None,:])[:,:,None,:]*R[:,None,:,:], axis=3)
        return A, lam, R


    @jax.custom_jvp
    @jax.jit
    def polymerStretch(P, GradU):
        A, lam, R = polymerValues(P)
        # M = R.T @ GradU @ R, evaluated as fused local sums.
        M = jnp.sum(R[:,:,:,None]*GradU[:,:,None,:], axis=1)
        M = jnp.sum(M[:,:,:,None]*R[:,None,:,:], axis=2)
        W = jnp.zeros_like(M)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            value = log_stretch_pair(lam[:,i], lam[:,j], M[:,i,j], M[:,j,i])
            W = W.at[:,i,j].set(value).at[:,j,i].set(value)
        for i in range(3):
            W = W.at[:,i,i].set(2.0*M[:,i,i])
        W = jnp.sum(R[:,:,:,None]*W[:,None,:,:], axis=2)
        return polymerVector(jnp.sum(W[:,:,None,:]*R[:,None,:,:], axis=3))


    @jax.custom_jvp
    @jax.jit
    def polymerReaction(P, GradU, parameters=None):
        Wi, L, Re, mus, mup, Sc = DEFAULT_PARAMETERS if parameters is None else parameters
        A, lam, R = polymerValues(P)
        f = (L*L - 3.0)/(L*L - jnp.sum(lam, axis=1))
        inverse = jnp.sum((R*(1.0/lam)[:,None,:])[:,:,None,:]*R[:,None,:,:], axis=3)
        relaxation = (inverse - f[:,None,None]*jnp.eye(3)[None,:,:])/Wi
        return polymerStretch(P, GradU) + polymerVector(relaxation)


    #==============================================================================================================
    #Analytical tensor derivatives
    #==============================================================================================================
    def polymerStretchJVP(inputs, input_changes):
        P, GradU = inputs
        changeP, changeGradU = input_changes
        value = polymerStretch(P, GradU)
        mu, R = jnp.linalg.eigh(polymerMatrix(P))
        lam = jnp.exp(mu)
        RT = R.transpose(0, 2, 1)
        changeP = RT @ polymerMatrix(changeP) @ R
        GradU = RT @ GradU @ R
        changeGradU = RT @ changeGradU @ R
        stretching = RT @ polymerMatrix(value) @ R

        divided = expDerivative(mu[:,:,None], mu[:,None,:])
        changeA = divided*changeP
        changeStretchA = changeGradU*lam[:,None,:] + lam[:,:,None]*changeGradU.transpose(0, 2, 1)
        changeStretchA = changeStretchA + GradU @ changeA + changeA @ GradU.transpose(0, 2, 1)
        changeStretching = logDerivative(mu, changeP, stretching, changeStretchA, divided)
        return value, polymerVector(R @ changeStretching @ RT)


    polymerStretch.defjvp(polymerStretchJVP)


    def polymerReactionJVP(inputs, input_changes):
        P, GradU, parameters = inputs
        changeP, changeGradU, changeParameters = input_changes
        Wi, L, Re, mus, mup, Sc = DEFAULT_PARAMETERS if parameters is None else parameters
        changeWi, changeL = (0., 0.) if parameters is None else changeParameters[:2]
        value = polymerReaction(P, GradU, parameters)
        _, changeStretching = jax.jvp(polymerStretch, (P, GradU), (changeP, changeGradU))
        (_, lam, R), (changeA, _, _) = jax.jvp(polymerValues, (P,), (changeP,))
        RT = R.transpose(0, 2, 1)
        inverse = (R*(1./lam)[:,None,:]) @ RT
        gap = L*L - jnp.sum(lam, axis=1)
        changeF = (L*L - 3.)*jnp.trace(changeA, axis1=1, axis2=2)/gap**2
        changeF = changeF + 2.*L*(3. - jnp.sum(lam, axis=1))*changeL/gap**2
        changeRelaxation = (-inverse @ changeA @ inverse - changeF[:,None,None]*jnp.eye(3)[None,:,:])/Wi
        f = (L*L - 3.)/gap
        changeRelaxation = changeRelaxation - (inverse - f[:,None,None]*jnp.eye(3)[None,:,:])*changeWi/Wi**2
        return value, changeStretching + polymerVector(changeRelaxation)


    polymerReaction.defjvp(polymerReactionJVP)


    def polymerValuesJVP(inputs, input_changes):
        P, = inputs
        changeP, = input_changes
        A, lam, R = polymerValues(P)
        RT = R.transpose(0, 2, 1)
        changeP = RT @ polymerMatrix(changeP) @ R
        mu = jnp.log(lam)
        changeA = expDerivative(mu[:,:,None], mu[:,None,:])*changeP
        #Eigenvectors are auxiliary coordinates, not differentiable physical outputs.
        changeLam = lam*jnp.diagonal(changeP, axis1=1, axis2=2)
        return (A, lam, R), (R @ changeA @ RT, changeLam, jnp.zeros_like(R))


    polymerValues.defjvp(polymerValuesJVP)


    def matrixExpJVP(inputs, input_changes):
        Psi, = inputs
        changePsi, = input_changes
        changePsi = 0.5*(changePsi + changePsi.T)
        value = matrix_exp_3x3(Psi)
        mu, R = jnp.linalg.eigh(Psi)
        changePsi = R.T @ changePsi @ R
        changeA = expDerivative(mu[:,None], mu[None,:])*changePsi
        return value, R @ changeA @ R.T


    matrix_exp_3x3.defjvp(matrixExpJVP)


    @jax.custom_jvp
    def logTensor(A, contribution, lam, R):
        RT = R.transpose(0, 2, 1)
        mu = jnp.log(lam)
        divided = 1./expDerivative(mu[:,:,None], mu[:,None,:])
        return R @ (divided*(RT @ contribution @ R)) @ RT


    def logTensorJVP(inputs, input_changes):
        A, contribution, lam, R = inputs
        changeA, changeContribution, _, _ = input_changes
        changeA = 0.5*(changeA + changeA.transpose(0, 2, 1))
        value = logTensor(A, contribution, lam, R)
        RT = R.transpose(0, 2, 1)
        mu = jnp.log(lam)
        divided = expDerivative(mu[:,:,None], mu[:,None,:])
        changePsi = (RT @ changeA @ R)/divided
        logContribution = RT @ value @ R
        changeValue = logDerivative(mu, changePsi, logContribution, RT @ changeContribution @ R, divided)
        return value, R @ changeValue @ RT


    logTensor.defjvp(logTensorJVP)


    @jax.custom_jvp
    def logRelaxation(Psi_known, coe, L):
        mu_known, R = jnp.linalg.eigh(Psi_known)
        mu, lam, f, Tknown, Tfinal, gapknown, gapfinal, ok = implicit_log_relaxation(mu_known, coe, L)
        RT = R.transpose(0, 2, 1)
        Psi = (R*mu[:,None,:]) @ RT
        A = (R*lam[:,None,:]) @ RT
        return Psi, A, lam, R, f, Tknown, Tfinal, gapknown, gapfinal, ok


    def logRelaxationJVP(inputs, input_changes):
        Psi_known, coe, L = inputs
        changeKnown, changeCoe, changeL = input_changes
        changeKnown = 0.5*(changeKnown + changeKnown.transpose(0, 2, 1))
        value = logRelaxation(Psi_known, coe, L)
        Psi, A, lam, R, f, Tknown, Tfinal, gapknown, gapfinal, ok = value
        RT = R.transpose(0, 2, 1)
        mu = jnp.log(lam)
        divided = expDerivative(mu[:,:,None], mu[:,None,:])
        inverseDivided = expDerivative(-mu[:,:,None], -mu[:,None,:])
        traceA = jnp.sum(lam, axis=1)
        gap = L*L - traceA
        externalF = 2.*L*(3. - traceA)*changeL/gap**2
        diagonal = jnp.eye(3)[None,:,:]
        rhs = RT @ changeKnown @ R + changeCoe*(1./lam - f[:,None])[:,None,:]*diagonal
        rhs = rhs - coe*externalF[:,None,None]*diagonal
        changePsi = rhs/(1. + coe*inverseDivided)
        matrix = (1. + coe/lam)[:,:,None]*diagonal
        matrix = matrix + (coe*(L*L - 3.)/gap**2)[:,None,None]*lam[:,None,:]
        changeDiagonal = jnp.linalg.solve(matrix, jnp.diagonal(rhs, axis1=1, axis2=2)[...,None])[...,0]
        changePsi = changePsi*(1. - diagonal) + changeDiagonal[:,:,None]*diagonal
        changeA = R @ (divided*changePsi) @ RT
        changePsi = R @ changePsi @ RT
        changeLam = lam*changeDiagonal
        changeFinal = jnp.sum(changeLam, axis=1)
        changeF = (L*L - 3.)*changeFinal/gap**2 + externalF
        changeKnownTrace = jnp.trace(jax.jvp(jax.vmap(matrix_exp_3x3), (Psi_known,), (changeKnown,))[1], axis1=1, axis2=2)
        knownTrace = jnp.trace(jax.vmap(matrix_exp_3x3)(Psi_known), axis1=1, axis2=2)
        changeKnownTrace = jax.jvp(jnp.max, (knownTrace,), (changeKnownTrace,))[1]
        changeFinal = jax.jvp(jnp.max, (traceA,), (changeFinal,))[1]
        changes = (changePsi, changeA, changeLam, jnp.zeros_like(R), changeF, changeKnownTrace,
            changeFinal, 2.*L*changeL - changeKnownTrace, 2.*L*changeL - changeFinal, jnp.zeros(ok.shape, dtype=jax.dtypes.float0))
        factor = jnp.where(ok, 1., jnp.nan)
        changes = tuple(factor*change for change in changes[:-1]) + changes[-1:]
        return value, changes


    logRelaxation.defjvp(logRelaxationJVP)


    @jax.jit
    def polymerJacobian(P, GradU, parameters=None):
        Wi, L, Re, mus, mup, Sc = DEFAULT_PARAMETERS if parameters is None else parameters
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
            # R.T @ Z @ R, then R @ inverseDerivative @ R.T.
            rotated = jnp.sum(R[:,:,:,None]*Z[:,:,None,:], axis=1)
            rotated = jnp.sum(rotated[:,:,:,None]*R[:,None,:,:], axis=2)
            inverseDerivative = inverseDivided*rotated
            inverseDerivative = jnp.sum(R[:,:,:,None]*inverseDerivative[:,None,:,:], axis=2)
            inverseDerivative = jnp.sum(inverseDerivative[:,:,None,:]*R[:,None,:,:], axis=3)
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


    @mesh_jit
    def polymerAdvection(P, F, *, mesh_data=None):
        value = divergence_advection(F, mesh_data['A_inv_psi'], polymerMatrix(P).reshape(Ncells, 9), mesh_data['psi_bc'],
            mesh_data['psi_dirichlet_faces'], mesh_data['psi_neumann_faces'], mesh_data=mesh_data)
        return polymerVector(value.reshape(Ncells, 3, 3))


    @mesh_jit
    def polymerRhs(P, F, GradU, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
        value = polymerReaction(P, GradU, mesh_data['parameters']) - polymerAdvection(P, F, mesh_data=mesh_data)
        if ENABLE_DIFFUSION:
            A, lam, R = polymerValues(P)
            value = value + polymerVector(MAD_diffusion(A, lam, R, mesh_data=mesh_data).reshape(Ncells, 3, 3))
        return value


    #==============================================================================================================
    #Implicit polymer solve and its backward rule
    #==============================================================================================================
    @mesh_jit
    def implicitPolymerNative(known, guess, U, F, Ubc, h, *, mesh_data=None):
        Wi, L, Re, mus, mup, Sc = mesh_data['parameters']
        beta = mus/(mus + mup)
        kMAD = beta/(Re*Sc) if ENABLE_DIFFUSION else 0.0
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

            if not ENABLE_DIFFUSION:
                diffusionBase = jnp.zeros_like(base)

                def diffusionLinear(Z):
                    return jnp.zeros_like(Z)
            else:
                A, lam, R = polymerValues(base)
                RT = R.transpose(0, 2, 1)
                kappa, kappaLinear = jax.linearize(lambda value: MAD_coefficient(value, mesh_data=mesh_data), A)
                lapA = laplacian_A(A, mesh_data=mesh_data)
                diffusionBase = polymerVector(MAD_diffusion(A, lam, R, mesh_data=mesh_data, kappa=kappa, lapA=lapA).reshape(Ncells, 3, 3))
                mu = jnp.log(lam)
                distance = jnp.abs(mu[:,:,None] - mu[:,None,:])
                divided = -jnp.expm1(-distance)/jnp.where(distance == 0., 1., distance)
                divided = jnp.where(distance == 0., 1., divided)
                expDivided = jnp.maximum(lam[:,:,None], lam[:,None,:])*divided
                gap = lam[:,:,None] - lam[:,None,:]
                logDivided = 1./expDerivative(mu[:,:,None], mu[:,None,:])
                zero_bc = jnp.zeros((Nfaces, 9), dtype=base.dtype)

                # Linearize conformation and kappa; freeze the local logarithm map.
                def diffusionLinear(Z):
                    rotated = RT @ polymerMatrix(Z) @ R
                    changeA = (R @ (expDivided*rotated) @ RT).reshape(Ncells, 9)
                    op = mesh_data['polymer_operator_gpu']
                    if 'L' in op:
                        lap = op['L'] @ changeA
                        if 'JS' in op:
                            flux = op['JS'] @ changeA
                            flux = flux - tensor_boundary(flux, mesh_data=mesh_data)
                            lap = lap + (mesh_data['face_divergence'] @ flux)/mesh_data['cell_volumes'][:,None]
                    else:
                        lap = laplacian_quadratic(changeA, mesh_data['q_polymer'], zero_bc,
                            mesh_data['psi_dirichlet_faces'], mesh_data['psi_neumann_faces'], zero_bc, mesh_data=mesh_data)
                    changeD = kappa[:,None,None]*lap.reshape(Ncells, 3, 3) + kappaLinear(changeA.reshape(Ncells, 3, 3))[:,None,None]*lapA
                    return polymerVector(R @ (logDivided*(RT @ changeD @ R)) @ RT)

            def frozenResidual(Q):
                return Q - known + h*(adv + advLinear(Q - base)) - h*(polymerReaction(Q, GradU, mesh_data['parameters']) + diffusionBase + diffusionLinear(Q - base))

            rr = frozenResidual(P)

            def newtonCondition(c):
                it, Q, rr, good = c
                return (it < POLYMER_MAX_NEWTON) & (norm(rr) > target*.1) & good

            def newton(c):
                it, Q, rr, good = c
                local = polymerJacobian(Q, GradU, mesh_data['parameters'])
                diagonal = jnp.eye(6)[None,:,:] - h*local

                def precondition(v):
                    return jnp.linalg.solve(diagonal, v.reshape(Ncells, 6)[...,None])[...,0].reshape(-1)

                def action(v):
                    Z = v.reshape(Ncells, 6)
                    result = Z + h*advLinear(Z) - h*jnp.einsum('cij,cj->ci', local, Z) - h*diffusionLinear(Z)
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
                jax.lax.cond(~(linearOk & accept),
                    lambda _: jax.debug.print('POLYMER_INNER_FAIL linear={l} line_search={a} relative_linear={r:.3e}',
                        l=linearOk, a=accept, r=linearError/length, ordered=True), lambda _: None, None)
                return it + 1, jnp.where(accept, value, Q), jnp.where(accept, error, rr), good & linearOk & accept

            it, P, rr, ok = jax.lax.while_loop(newtonCondition, newton, (jnp.asarray(0), P, rr, ok))
            return k + 1, P, fullResidual(P), ok

        k, P, r, ok = jax.lax.while_loop(picardCondition, picard, (jnp.asarray(0), guess, r, jnp.asarray(True)))
        iteration_ok = ok
        A, lam, R = polymerValues(P)
        ok = ok & admissible(P) & jnp.isfinite(norm(r)) & (norm(r) <= target)
        jax.lax.cond(~ok,
            lambda _: jax.debug.print('POLYMER_FAIL h={h:.3e} picard={k} inner_ok={o} residual={r:.3e} target={t:.3e}',
                h=h, k=k, o=iteration_ok, r=norm(r), t=target, ordered=True), lambda _: None, None)
        return P, A, lam, R, polymerRhs(P, F, GradU, mesh_data=mesh_data), ok, norm(r)


    @mesh_jit
    def polymerStageResidual(P, x, *, mesh_data=None):
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        GradU = gradient(U, mesh_data['A_inv_velocity'], phi_face_bc=Ubc, dirichlet_faces=mesh_data['velocity_dirichlet_faces'],
            neumann_faces=mesh_data['velocity_neumann_faces'], face_flux=F, mesh_data=mesh_data)
        return P - known - h*polymerRhs(P, F, GradU, mesh_data=mesh_data)


    @jax.custom_vjp
    def implicitPolymerAD(x, guess, mesh_data):
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        P, _, _, _, _, ok, error = implicitPolymerNative(known, guess, U, F, Ubc, h, mesh_data=mesh_data)
        return P, ok, error


    def implicitPolymerForward(x, guess, mesh_data):
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        P, _, _, _, _, ok, error = implicitPolymerNative(known, guess, U, F, Ubc, h, mesh_data=mesh_data)
        return (P, ok, error), (P, x, mesh_data, ok)


    def implicitPolymerBackward(saved, gradients):
        P, x, mesh_data, ok = saved
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        grad_P, _, _ = gradients

        #Reuse local reaction blocks only as a preconditioner for the full residual.
        GradU = gradient(U, mesh_data['A_inv_velocity'], phi_face_bc=Ubc, dirichlet_faces=mesh_data['velocity_dirichlet_faces'],
            neumann_faces=mesh_data['velocity_neumann_faces'], face_flux=F, mesh_data=mesh_data)
        diagonal = jnp.eye(6)[None,:,:] - h*polymerJacobian(P, GradU, mesh_data['parameters'])
        M = lambda r: jnp.linalg.solve(diagonal.transpose(0, 2, 1), r[...,None])[...,0]
        residual = lambda P, x: polymerStageResidual(P, x, mesh_data=mesh_data)
        grad_x, converged, error = implicit_backward(residual, P, x, grad_P, M=M, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(ok & converged, grad, jnp.nan), grad_x)
        return grad_x, None, None


    implicitPolymerAD.defvjp(implicitPolymerForward, implicitPolymerBackward)


    @mesh_jit
    def implicitPolymer(known, guess, U, F, Ubc, h, *, mesh_data=None):
        if not ENABLE_BACKPROP:
            return implicitPolymerNative(known, guess, U, F, Ubc, h, mesh_data=mesh_data)

        x = (known, U, F, Ubc, h, mesh_data['parameters'])
        P, ok, error = implicitPolymerAD(x, guess, mesh_data)
        A, lam, R = polymerValues(P)
        GradU = gradient(U, mesh_data['A_inv_velocity'], phi_face_bc=Ubc, dirichlet_faces=mesh_data['velocity_dirichlet_faces'],
            neumann_faces=mesh_data['velocity_neumann_faces'], face_flux=F, mesh_data=mesh_data)
        return P, A, lam, R, polymerRhs(P, F, GradU, mesh_data=mesh_data), ok, error


    return (
        matrix_exp_3x3, MAD_diffusion, implicit_log_relaxation,
        log_stretch_pair, fene_stage1, fene_stage2,
        tau_stress, div_tau, polymerMatrix,
        polymerVector, polymerValues, polymerStretch,
        polymerReaction, polymerJacobian, polymerAdvection,
        polymerRhs, implicitPolymer,
    )
