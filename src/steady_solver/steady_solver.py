"""Existing steady residual, linearisation and initialisation solve."""
import time
import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import scipy.linalg as la


def steady_csr(a):
    return sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)


def build_steady(
    L, Ncells, Nfaces, PSEUDO_2D,
    Re, STEADY_KRYLOV_RESTART, STEADY_LINEAR_TOL, STEADY_REPORT_INTERVAL,
    USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    coupled_boundary, device_csr, div_tau, divergence_advection,
    fene_stage1, gradient, laplacian_momentum_quadratic, log_stretch_pair,
    matrix_exp_3x3, normalise_pressure, operators, pressure_drive,
    pressure_gradient, reconstruct_F, steadyFace, tau_stress,
):
    #Build the steady residual, cached local derivatives and tangent action.
    def steady_operators(inertia=True):
        m = operators
        n = Ncells
        nf = Nfaces
        V = m["cell_volumes"]
        bc = m['velocity_bc_values']
        pb = m["psi_bc"]
        ij = [(0, 0),(1, 1),(2, 2),(0, 1),(0, 2),(1, 2)]

        def matrix(P):
            Q = jnp.zeros((n, 3, 3))
            for k, (i, j) in enumerate(ij):
                Q = Q.at[:,i,j].set(P[:,k]).at[:,j,i].set(P[:,k])
            return Q

        def vector(A):
            return jnp.stack([A[:,i,j] for i,j in ij], axis=1)

        def pack(U, p, P):
            return jnp.r_[U.T.reshape(-1),p,P.reshape(-1)]

        def unpack(x):
            return x[:3*n].reshape(3, n).T, x[3*n:4*n], x[4*n:].reshape(n, 6)

        def stretch(lam, R, G):
            M = R.transpose(0, 2, 1) @ G @ R
            W = jnp.zeros_like(G)
            for i, j in [(0, 1),(0, 2),(1, 2)]:
                w = log_stretch_pair(lam[:,i], lam[:,j], M[:,i,j], M[:,j,i])
                W = W.at[:,i,j].set(w).at[:,j,i].set(w)
            W = W.at[:,0,0].set(2*M[:,0,0]).at[:,1,1].set(2*M[:,1,1]).at[:,2,2].set(2*M[:,2,2])
            return R @ W @ R.transpose(0, 2, 1)

        def local(P, G):
            mu, R = jnp.linalg.eigh(matrix(P))
            lam = jnp.exp(mu)
            A = (R*lam[:,None,:]) @ R.transpose(0, 2, 1)
            f = (L**2 - 3)/(L**2 - jnp.sum(lam, axis=1))
            relax = (R*(1/lam - f[:,None])[:,None,:]) @ R.transpose(0, 2, 1)/Wi
            return vector(A), vector(stretch(lam, R, G) + relax), lam, R

        def kinematics(U, p, mesh):
            if USE_OLIVEIRA:
                W = steadyFace(U, p, mesh_data=mesh)
                F = jnp.sum(W*mesh['Sf'], axis=1)
            else:
                F = reconstruct_F(*U.T, U_bc=mesh['velocity_bc_values'], mesh_data=mesh)
            G = gradient(U, mesh["A_inv_velocity"], phi_face_bc=mesh['velocity_bc_values'],
                dirichlet_faces=mesh["velocity_dirichlet_faces"], neumann_faces=mesh["velocity_neumann_faces"], face_flux=F,
                mesh_data=mesh)
            return F, G

        def adv(F, P, mesh):
            return divergence_advection(F, mesh["A_inv_psi"], matrix(P).reshape(n, 9), mesh["psi_bc"], mesh["psi_dirichlet_faces"],
                mesh["psi_neumann_faces"], mesh_data=mesh).reshape(n, 3, 3)

        def convection(F, U, mesh):
            return divergence_advection(F, mesh["A_inv_velocity"], U, mesh['velocity_bc_values'], mesh["velocity_dirichlet_faces"],
                mesh["velocity_neumann_faces"], mesh_data=mesh)

        nu = float(beta/Re)
        sigma = float((1 - beta)/(Re*Wi))

        def evaluate(x, mesh):
            U, p, P = unpack(x)
            F, G = kinematics(U, p, mesh)
            Psi = matrix(P)
            A = jax.vmap(matrix_exp_3x3)(Psi)
            lam, R = jnp.linalg.eigh(A)
            av = vector(A)
            tau = tau_stress(A, L, 0)
            ru = (
                -nu*laplacian_momentum_quadratic(U, mesh['velocity_bc_values'], mesh_data=mesh)
                + pressure_gradient(p, p_face_bc=mesh["p_bc"], mesh_data=mesh)
                - sigma*jnp.stack(div_tau(tau, mesh_data=mesh), axis=1)
                - pressure_drive
            )
            if inertia:
                ru = ru + convection(F, U, mesh)
            modes = mesh["pressure_modes"]
            left = mesh["pressure_left_modes"]
            rc = (mesh['face_divergence'] @ F)/mesh["cell_volumes"] + left @ (modes.T @ p)
            # K is the existing spatial RHS; dt=0 performs no time advance.
            K = fene_stage1(F, *U.T, *Psi.reshape(n, 9).T, A, lam, R, jnp.asarray(0.0), Wi, L, 0, U_bc=mesh['velocity_bc_values'],
                mesh_data=mesh)[5]
            f = (L**2 - 3)/(L**2 - jnp.sum(lam, axis=1))
            relax = (R*(1/lam - f[:,None])[:,None,:]) @ R.transpose(0, 2, 1)/Wi
            rp = -vector(K.reshape(n, 3, 3) + relax)
            return pack(ru, rc, rp), (U, p, P, F, G, av, lam, R, tau)

        def prepare(x, mesh):
            _, cache = evaluate(x, mesh)
            U, p, P, F, G, av, lam, R, tau = cache
            da = []
            dn = []
            for k in range(6):
                step = np.finfo(float).eps**(1/3)*(1 + jnp.abs(P[:,k]))
                d = jnp.zeros_like(P).at[:,k].set(step)
                ap, reaction_plus, _, _ = local(P + d, G)
                am, nm, _, _ = local(P - d, G)
                da.append((ap - am)/(2*step[:,None]))
                dn.append((reaction_plus - nm)/(2*step[:,None]))
            return cache, jnp.stack(da, axis=2), jnp.stack(dn, axis=2)

        def tangent(v, data, mesh):
            cache, E, J = data
            U, p, P, F, G, av, lam, R, tau = cache
            u, q, Z = unpack(v)
            zero = jnp.zeros((nf, 3))
            if USE_OLIVEIRA:
                dW = jax.jvp(lambda a, b: steadyFace(a, b, mesh_data=mesh), (U, p), (u, q))[1]
                dF = jnp.sum(dW*mesh['Sf'], axis=1)
            else:
                dF = reconstruct_F(*u.T, U_bc=zero, mesh_data=mesh)
            dG = gradient(u, mesh["A_inv_velocity"], phi_face_bc=zero, dirichlet_faces=mesh["velocity_dirichlet_faces"],
                neumann_faces=mesh["velocity_neumann_faces"], face_flux=dF, mesh_data=mesh)
            dA = matrix(jnp.einsum("cij,cj->ci", E, Z))
            A = matrix(av)
            f = (L**2 - 3)/(L**2 - jnp.sum(av[:,:3], axis=1))
            dtau = f[:,None,None]*dA + (f*f/(L**2 - 3)*jnp.trace(dA, axis1=1, axis2=2))[:,None,None]*A
            df = jax.jvp(lambda t: jnp.stack(div_tau(t, mesh_data=mesh), axis=1), (tau,), (dtau,))[1]
            ru = -nu*laplacian_momentum_quadratic(u, zero, mesh_data=mesh) + pressure_gradient(q, mesh_data=mesh) - sigma*df
            if inertia:
                ru = ru + jax.jvp(lambda f, u: convection(f, u, mesh), (F, U), (dF, u))[1]
            rc = (mesh['face_divergence'] @ dF)/mesh["cell_volumes"] + mesh["pressure_left_modes"] @ (mesh["pressure_modes"].T @ q)
            rp = (
                vector(jax.jvp(lambda f, p: adv(f, p, mesh), (F, P), (dF, Z))[1]) - jnp.einsum("cij,cj->ci", J, Z) - vector(stretch(lam, R, dG))
            )
            # MAD is lagged in this Newton/Picard Jacobian; its FULL value stays in evaluate.
            return pack(ru, rc, rp)

        return dict(evaluate=jax.jit(evaluate), prepare=jax.jit(prepare), tangent=jax.jit(tangent), pack=pack, unpack=unpack,
            matrix=matrix, vector=vector, stretch=jax.jit(stretch))


    #Build the coupled fluid and polymer transport preconditioners.
    def steadyPreconditioner():
        m = operators
        n = Ncells
        V = np.asarray(m['cell_volumes'])
        diffusion = [-(1/float(Re))*steady_csr(op['L']) for op in m['velocity_operators_gpu']]
        A = diffusion
        coupling = sp.csr_matrix((3*n, 3*n))
        if coupled_boundary:
            order = np.arange(3*n).reshape(n, 3).T.ravel()
            coupling = -(1/float(Re))*steady_csr(m['velocity_boundary']['L'])[order,:][:,order]
        G = sp.vstack([steady_csr(a) for a in m['pressure_gradient_matrices']], format='csr')
        C = sp.hstack(
            [steady_csr(a) for a in (m['steadyVelocityDivergence'] if USE_OLIVEIRA else m['velocity_divergence_matrices'])], format='csr'
        )
        Cp = steady_csr(m['steadyPressureDivergence']) if USE_OLIVEIRA else sp.csr_matrix((n, n))
        modes = np.asarray(m['pressure_modes'])
        left = np.asarray(m['pressure_left_modes'])
        ng = modes.shape[1]
        pins = la.qr(modes.T, pivoting=True, mode='economic')[2][:ng] if ng else np.array([], int)
        gram = left.T @ (V[:,None]*left)

        def factorFluid():
            # Keep the exact continuity row of the same steady face-flux closure.
            matrix = sp.bmat([[sp.block_diag(A, format='csr') + coupling,G],[C,Cp]], format='lil')
            for k in pins:
                matrix.rows[3*n + k] = [3*n + k]
                matrix.data[3*n + k] = [1.0]
            matrix = matrix.tocsc()
            row = 1/np.asarray(abs(matrix).max(axis=1).toarray()).ravel()
            matrix = sp.diags(row) @ matrix
            column = 1/np.asarray(abs(matrix).max(axis=0).toarray()).ravel()
            factor = spla.splu((matrix @ sp.diags(column)).tocsc())
            return factor, row, column

        factor, row, column = factorFluid()

        def fluid(ru, rc):
            rhs = V*np.asarray(rc)
            gauge = np.linalg.solve(gram, left.T @ rhs) if ng else np.zeros(0)
            rhs = rhs - V*(left @ gauge)
            b = np.r_[np.asarray(ru).T.reshape(-1),rhs]
            b[3*n + pins] = 0.0
            answer = column*factor.solve(row*b)
            p = answer[3*n:]
            p = p - modes @ (modes.T @ p) + modes @ gauge
            return answer[:3*n].reshape(3, n).T, p

        def transport(F, J, shift=0.0):
            nonlocal A, factor, row, column
            F = np.asarray(F)
            o = np.asarray(m['owners'])
            nb = np.asarray(m['N_safe'])
            inside = np.asarray(m['is_connected'])
            active = np.asarray(m['active_faces'])

            def advection(dmask):
                use = inside & active
                rows = np.r_[o[use],nb[use]]
                cols = np.r_[np.where(F[use] >= 0, o[use], nb[use]),np.where(F[use] >= 0, o[use], nb[use])]
                values = np.r_[F[use],-F[use]]
                boundary = active & ~inside & ~dmask
                rows = np.r_[rows,o[boundary]]
                cols = np.r_[cols,o[boundary]]
                values = np.r_[values,F[boundary]]
                return sp.diags(1/V) @ sp.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()

            if USE_MOMENTUM_CONVECTION or shift != 0.0:
                mask = np.asarray(m['velocity_dirichlet_faces'])
                A = [
                    diffusion[j] + shift*sp.eye(n) + (advection(mask[:,j]) if USE_MOMENTUM_CONVECTION else sp.csr_matrix((n, n)))
                    for j in range(3)
                ]
                factor = None
                factor, row, column = factorFluid()
            T = advection(np.asarray(m['psi_dirichlet_faces']))
            local = sp.bsr_matrix((-np.asarray(J), np.arange(n), np.arange(n + 1)), shape=(6*n, 6*n))
            block = sp.kron(T, sp.eye(6), format='csc') + local.tocsc() + shift*sp.eye(6*n)
            block.eliminate_zeros()
            return spla.splu(block)

        return fluid, transport


    #Select the existing coupled or componentwise steady preconditioner.
    def steady_preconditioner():
        if USE_OLIVEIRA or coupled_boundary:
            return steadyPreconditioner()
        m = operators
        n = Ncells
        V = np.asarray(m["cell_volumes"])
        nu = 1/float(Re)
        A = [-nu*steady_csr(op["L"]) for op in m['velocity_operators_gpu']]
        diffusion = A
        G = [steady_csr(x) for x in m['pressure_gradient_matrices']]
        C = [steady_csr(x) for x in (m['steadyVelocityDivergence'] if USE_OLIVEIRA else m['velocity_divergence_matrices'])]
        factors = []
        for j, a in enumerate(A):
            same = next((k for k in range(j) if (a != A[k]).nnz == 0), None)
            factors.append(factors[same] if same is not None else spla.splu(a.tocsc()))
        modes = np.asarray(m["pressure_modes"])
        left = np.asarray(m["pressure_left_modes"])
        if USE_OLIVEIRA:
            Q = steady_csr(m['steadyPressureDivergence']) - sum(C[j] @ sp.diags(1./A[j].diagonal()) @ G[j] for j in range(3))
        else:
            Q = -sum(c @ g for c, g in zip(C, G))
        pins = la.qr(modes.T, pivoting=True, mode="economic")[2][:modes.shape[1]] if modes.shape[1] else np.array([], int)
        Q = Q.tolil()
        for k in pins:
            Q.rows[k] = [k]
            Q.data[k] = [1.0]
        qfactor = spla.splu(Q.tocsc())

        def qsolve(b):
            b = b - left @ (left.T @ b)
            b[pins] = 0.0
            p = qfactor.solve(b)
            return p - modes @ (modes.T @ p)

        def fluid(ru, rc):
            rhs = V*rc
            gauge = np.linalg.solve(left.T @ (V[:,None]*left), left.T @ rhs) if modes.shape[1] else np.zeros(0)
            rhs = rhs - V*(left @ gauge)
            u = [factors[j].solve(ru[:,j]) for j in range(3)]
            if USE_OLIVEIRA:
                p = qsolve(rhs - sum(c @ v for c, v in zip(C, u)))
            else:
                z = qsolve(sum(c @ v for c, v in zip(C, u)) - rhs)
                p = qsolve(sum(C[j] @ (A[j] @ (G[j] @ z)) for j in range(3)))
            u = np.column_stack([u[j] - factors[j].solve(G[j] @ p) for j in range(3)])
            return u, p + modes @ gauge

        def transport(F, J, shift=0.0):
            nonlocal A, factors
            F = np.asarray(F)
            o = np.asarray(m["owners"])
            nb = np.asarray(m["N_safe"])
            inside = np.asarray(m["is_connected"])
            active = np.asarray(m["active_faces"])

            def advection(dmask):
                use = inside & active
                row = np.r_[o[use],nb[use]]
                col = np.r_[np.where(F[use] >= 0, o[use], nb[use]),np.where(F[use] >= 0, o[use], nb[use])]
                val = np.r_[F[use],-F[use]]
                b = active & ~inside & ~dmask
                row = np.r_[row,o[b]]
                col = np.r_[col,o[b]]
                val = np.r_[val,F[b]]
                return sp.diags(1/V) @ sp.coo_matrix((val, (row, col)), shape=(n, n)).tocsr()

            if USE_MOMENTUM_CONVECTION or shift != 0.0:
                mask = np.asarray(m["velocity_dirichlet_faces"])
                A = [
                    diffusion[j] + shift*sp.eye(n) + (advection(mask[:,j]) if USE_MOMENTUM_CONVECTION else sp.csr_matrix((n, n)))
                    for j in range(3)
                ]
                factors = []
                for j, a in enumerate(A):
                    same = next((k for k in range(j) if (a != A[k]).nnz == 0), None)
                    factors.append(factors[same] if same is not None else spla.splu(a.tocsc()))
            T = advection(np.asarray(m["psi_dirichlet_faces"]))
            local = sp.bsr_matrix((-np.asarray(J), np.arange(n), np.arange(n + 1)), shape=(6*n, 6*n))
            block = sp.kron(T, sp.eye(6), format="csc") + local.tocsc() + shift*sp.eye(6*n)
            block.eliminate_zeros()
            return spla.splu(block)

        return fluid, transport


    #Assemble the existing tangent using sparse colouring.
    def buildSteadyMatrix(problem, mesh, size, batch_size=4):
        """Assemble the existing matrix-free tangent by sparse AD colouring."""
        n = len(mesh['cell_volumes'])
        nf = len(mesh['owners'])
        fields = problem['unpack'](np.arange(size))
        dofs = np.column_stack(fields)
        nvar = dofs.shape[1]

        def structure(a):
            a = steady_csr(a).copy() if not sp.issparse(a) else a.tocsr().copy()
            a.eliminate_zeros()
            a.data = np.ones(len(a.data), dtype=np.int32)
            return a

        cells = sp.eye(n, format='csr', dtype=np.int32)
        gradients = cells.copy()
        faces = sp.csr_matrix((nf, n), dtype=np.int32)
        seen = set()
        for op in list(mesh['velocity_operators_gpu']) + [mesh['polymer_operator_gpu']]:
            if id(op) in seen:
                continue
            seen.add(id(op))
            for a in op.get('G', ()):
                gradients = gradients + structure(a)
            if 'L' in op:
                cells = cells + structure(op['L'])
            for a in op.get('E', ()):
                faces = faces + structure(a)
            if 'I' in op:
                faces = faces + structure(op['I'])
        if coupled_boundary:

            def boundary_structure(matrix):
                matrix = steady_csr(matrix).tocoo()
                return sp.coo_matrix((np.ones(len(matrix.data), dtype=np.int32), (matrix.row//3, matrix.col//3)),
                    shape=(matrix.shape[0]//3, n)).tocsr()

            patch = mesh['velocity_boundary']
            cells = cells + boundary_structure(patch['L'])
            for j in range(3):
                gradients = gradients + boundary_structure(patch['G' + str(j)])
            for name in ('E0', 'E1', 'I'):
                faces = faces + boundary_structure(patch[name])
        for a in mesh['mass_face_matrices']:
            faces = faces + structure(a)
        for a in list(mesh['pressure_gradient_matrices']) + list(mesh['velocity_divergence_matrices']):
            cells = cells + structure(a)
        owners = np.asarray(mesh['owners'])
        neighbours = np.asarray(mesh['N_safe'])
        connected = np.asarray(mesh['is_connected'])
        face_ids = np.arange(nf)
        selector = sp.coo_matrix(
            (np.ones(nf + connected.sum(), dtype=np.int32), (np.r_[face_ids,face_ids[connected]], np.r_[owners,neighbours[connected]])),
            shape=(nf, n)
        ).tocsr()
        pattern = (cells + gradients + structure(mesh['face_divergence']) @ (faces + selector @ gradients)).tocsr()
        pattern = (pattern + structure(mesh['face_divergence']) @ structure(mesh['pressure_face_matrix'])).tocsr()
        pattern = (pattern + pattern @ pattern).tocsr()
        pattern.sum_duplicates()
        pattern.data[:] = 1
        pattern.sort_indices()

        conflicts = (pattern.T @ pattern).tocsr()
        conflicts.setdiag(0)
        conflicts.eliminate_zeros()
        colors = np.full(n, -1, dtype=int)
        last_color = -1
        for cell in np.argsort(-np.diff(conflicts.indptr), kind='stable'):
            neighbours = conflicts.indices[conflicts.indptr[cell]:conflicts.indptr[cell + 1]]
            used = colors[neighbours]
            unavailable = np.zeros(last_color + 2, dtype=bool)
            unavailable[used[used >= 0]] = True
            color = np.flatnonzero(~unavailable)[0]
            colors[cell] = color
            last_color = max(last_color, color)
        rows = np.repeat(np.arange(n), np.diff(pattern.indptr))
        edge_colors = colors[pattern.indices]
        edges = [np.flatnonzero(edge_colors == color) for color in range(last_color + 1)]
        nodes = [np.flatnonzero(colors == color) for color in range(last_color + 1)]
        inverse = np.argsort(dofs.reshape(-1))
        local_mesh = dict(mesh)
        # The known pressure gauge is applied separately; the physical Jacobian is local.
        local_mesh['pressure_left_modes'] = jnp.zeros_like(mesh['pressure_left_modes'])

        @jax.jit
        def responses(directions, data, local_mesh):
            return jax.vmap(lambda direction: problem['tangent'](direction, data, local_mesh))(directions)

        def assemble(data):
            values = np.zeros((pattern.nnz, nvar, nvar))
            directions = np.zeros((batch_size, size))
            for component in range(nvar):
                for start in range(0, last_color + 1, batch_size):
                    directions.fill(0.0)
                    stop = min(start + batch_size, last_color + 1)
                    for k, color in enumerate(range(start, stop)):
                        directions[k,dofs[nodes[color],component]] = 1.0
                    answer = np.asarray(responses(jnp.asarray(directions), data, local_mesh))
                    for k, color in enumerate(range(start, stop)):
                        use = edges[color]
                        values[use,:,component] = answer[k,dofs[rows[use]]]
            matrix = sp.bsr_matrix((values, pattern.indices, pattern.indptr), shape=(size, size)).tocsr()
            matrix.eliminate_zeros()
            return matrix[inverse,:][:,inverse].tocsr()

        return assemble, dict(colors=int(last_color + 1), cell_nonzeros=int(pattern.nnz), directions=int(nvar*(last_color + 1)))

        def diag(v):
            return sp.diags(np.asarray(v, dtype=float))

        m = mesh
        n = len(mesh["cell_volumes"])
        nf = len(mesh["owners"])
        V = np.asarray(m['cell_volumes'])
        IV = diag(1/V)
        D = steady_csr(m['face_divergence'])
        G = [steady_csr(a) for a in m['pressure_gradient_matrices']]
        C = IV @ sp.hstack([steady_csr(a) for a in m['velocity_divergence_matrices']], format='csr')
        U, p, P, F, GradU, av, lam, R, tau = data[0]
        U = np.asarray(U)
        P = np.asarray(P)
        F = np.asarray(F)
        A = np.asarray(problem['matrix'](av))
        ij = [(0, 0),(1, 1),(2, 2),(0, 1),(0, 2),(1, 2)]
        select = [sp.csr_matrix((np.ones(n), (np.arange(n), 6*np.arange(n) + q)), shape=(n, 6*n)) for q in range(6)]
        owner = np.asarray(m['owners'])
        neigh = np.asarray(m['N_safe'])
        inside = np.asarray(m['is_connected'])
        O = sp.csr_matrix((np.ones(nf), (np.arange(nf), owner)), shape=(nf, n))
        N = sp.csr_matrix((np.ones(nf), (np.arange(nf), neigh)), shape=(nf, n))
        up = (F >= 0) | ~inside
        PO = diag(up) @ O + diag(~up) @ N
        DN = diag(up) @ N + diag(~up) @ O
        d = np.where(up[:,None], np.asarray(m['q_rO']) - np.asarray(m['q_rN']), np.asarray(m['q_rN']) - np.asarray(m['q_rO']))
        rf = np.where(up[:,None], np.asarray(m['q_rO']), np.asarray(m['q_rN']))
        dist2 = (d*d).sum(1)
        frac = np.where(inside, (rf*d).sum(1)/np.where(dist2 > 0, dist2, 1), 0.5)
        distance_fraction = np.where(up, 1. - np.asarray(m['interp_weight']), np.asarray(m['interp_weight']))
        frac = np.where(inside & ((frac <= 0.0) | (frac >= 1.0)), distance_fraction, frac)
        skew = rf - frac[:,None]*d
        valid_geo = (dist2 > 0) & (frac > 0) & (frac < 1)
        xf = 0.5*(1 + frac)
        xf = np.where(valid_geo, xf, 0.75)

        def face_matrix(values,bc,op,dirichlet):
            gg = [steady_csr(op['G'][j]) for j in range(3)]
            grad = np.column_stack([gg[j] @ values + steady_csr(op['GB'][j]) @ bc for j in range(3)])
            gp = np.where(up[:,None], grad[owner], grad[neigh])
            gd = np.where(up[:,None], grad[neigh], grad[owner])
            pp = np.where(up, values[owner], values[neigh]) + (gp*skew).sum(1)
            dd = np.where(up, values[neigh], values[owner]) + (gd*skew).sum(1)
            uu = dd - 2*(gp*d).sum(1)
            difference = dd - uu
            normal = (pp - uu)/np.where(difference != 0, difference, 1)
            valid = (difference != 0) & (normal > 0) & (normal < 1)
            low = normal < 3/8
            middle = normal <= xf/(2*xf - .5)
            a = np.where(low, 4/3*xf*(1 + xf), np.where(middle, 4*xf*(1 - xf), 1 - xf))
            b = np.where(low, 0, np.where(middle, 2*xf*(xf - .5), xf))
            a = np.where(valid, a, 1)
            b = np.where(valid, b, 0)
            H = diag(a) @ PO + diag(1 - a) @ DN
            for j in range(3):
                H = H + diag(skew[:,j]) @ (diag(a) @ PO + diag(1 - a) @ DN) @ gg[j]
                H = H - diag(2*(1 - a - b)*d[:,j]) @ PO @ gg[j]
            H = diag(valid_geo) @ H + diag(~valid_geo) @ PO
            H = diag(inside) @ H + diag(~inside & ~dirichlet) @ steady_csr(op['E'][0])
            face = pp + (a - 1)*(pp - uu) + b*(dd - uu)
            face = np.where(valid_geo, face, PO @ values)
            wall = np.where(dirichlet, bc, steady_csr(op['E'][0]) @ values + steady_csr(op['EB'][0]) @ bc)
            face = np.where(inside, face, wall)
            H.eliminate_zeros()
            return IV @ D @ diag(F) @ H, IV @ D @ diag(face)

        vel = m['velocity_operators_gpu']
        poly = m['polymer_operator_gpu']
        ubc = np.asarray(m['velocity_bc_values'])
        pbc = np.asarray(m['psi_bc'])[:,[0,4,8,1,2,5]]
        vmask = np.asarray(m['velocity_dirichlet_faces'])
        pmask = np.asarray(m['psi_dirichlet_faces'])
        if inertia:
            adu = [face_matrix(U[:,j], ubc[:,j], vel[j], vmask[:,j]) for j in range(3)]
        adp = [face_matrix(P[:,j], pbc[:,j], poly, pmask) for j in range(6)]
        sf = np.asarray(m['Sf'])
        not_normal = ~np.asarray(m['slip_faces'] | m['symmetry_faces'])
        flux = [diag(not_normal*sf[:,j]) @ steady_csr(m['mass_face_matrices'][j]) for j in range(3)]
        Avec = []
        for i in range(3):
            row = []
            for k in range(3):
                a = (-float(beta/Re)*steady_csr(vel[i]['L'])) if i == k else sp.csr_matrix((n, n))
                if inertia:
                    a = a + adu[i][1] @ flux[k] + (adu[i][0] if i == k else 0)
                row.append(a)
            Avec.append(row)
        AA = sp.bmat(Avec, format='csr')
        AA.eliminate_zeros()
        if inertia:
            del adu
        del Avec
        # Exactly the Gauss/normal-flux velocity gradient used by the constitutive RHS.
        interp = [steady_csr(vel[j]['I']) for j in range(3)]
        invarea2 = 1/(sf*sf).sum(1)
        H = {}
        for i in range(3):
            for k in range(3):
                face = (interp[i] if i == k else sp.csr_matrix((nf, n))) + diag(sf[:,i]*invarea2) @ (flux[k] - diag(sf[:,k]) @ interp[k])
                for j in range(3):
                    H[i,j,k] = sp.csr_matrix((n, n)) if PSEUDO_2D and j == 2 else IV @ D @ diag(sf[:,j]) @ face
        coeff = []
        for i in range(3):
            for j in range(3):
                basis = jnp.zeros((n, 3, 3)).at[:,i,j].set(1.0)
                coeff.append(np.asarray(problem['vector'](problem['stretch'](lam, R, basis))))
        CU = []
        for k in range(3):
            block = sp.csr_matrix((6*n, n))
            for a in range(6):
                z = adp[a][1] @ flux[k]
                for i in range(3):
                    for j in range(3):
                        z = z - diag(coeff[3*i + j][:,a]) @ H[i,j,k]
                block = block + select[a].T @ z
            CU.append(block)
        CU = sp.hstack(CU, format='csr')
        CU.eliminate_zeros()
        del H, coeff, basis, block, face, interp, invarea2
        J = np.asarray(data[2])
        E = np.asarray(data[1])
        DD = (
            sum(select[j].T @ adp[j][0] @ select[j] for j in range(6))
            - sp.bsr_matrix((J, np.arange(n), np.arange(n + 1)), shape=(6*n, 6*n)).tocsr()
        )
        DD.eliminate_zeros()
        del adp, face_matrix, PO, DN, O, N, d, rf, skew, xf, valid_geo, dist2, frac, up, flux
        # Discrete chain-rule derivative of the existing div_tau(tau(A)).
        weight = np.asarray(m['interp_weight'])
        Ip = diag(inside) @ (diag(weight) @ steady_csr(poly['E'][0]) + diag(1 - weight) @ steady_csr(poly['E'][1])) + diag(~inside & ~pmask) @ steady_csr(poly['E'][0])
        ab = np.asarray(m['A_bc'])
        A9 = A.reshape(n, 9)
        af = weight[:,None]*(steady_csr(poly['E'][0]) @ A9 + steady_csr(poly['EB'][0]) @ ab) + (1 - weight)[:,None]*(
            steady_csr(poly['E'][1]) @ A9 + steady_csr(poly['EB'][1]) @ ab
        )
        af = np.where(inside[:,None], af, np.where(pmask[:,None], ab, steady_csr(poly['E'][0]) @ A9 + steady_csr(poly['EB'][0]) @ ab))
        dA = [np.asarray(IV @ D @ (sf[:,j,None]*af)).reshape(n, 3, 3) for j in range(3)]
        if PSEUDO_2D:
            dA[2] = np.zeros_like(dA[2])
        del af, A9, ab
        HH = [sp.csr_matrix((n, n)) if PSEUDO_2D and j == 2 else IV @ D @ diag(sf[:,j]) @ Ip for j in range(3)]
        del Ip
        f = (float(L)**2 - 3)/(float(L)**2 - np.trace(A, axis1=1, axis2=2))
        fp = f*f/(float(L)**2 - 3)
        divA = sum(dA[j][:,:,j] for j in range(3))
        gradT = np.column_stack([np.trace(dA[j], axis1=1, axis2=2) for j in range(3)])
        gradf = fp[:,None]*gradT
        K = [diag(f) @ HH[j] + diag(gradf[:,j]) for j in range(3)]
        Et = sp.bsr_matrix((E, np.arange(n), np.arange(n + 1)), shape=(6*n, 6*n)).tocsr()
        Et.eliminate_zeros()
        B = []
        for i in range(3):
            kk = diag(fp*divA[:,i] + np.sum(2*f[:,None]*fp[:,None]/(float(L)**2 - 3)*A[:,i,:]*gradT, axis=1))
            kk = kk + sum(diag(fp*A[:,i,j]) @ HH[j] for j in range(3))
            row = sp.csr_matrix((n, 6*n))
            for a, (j, k) in enumerate(ij):
                z = kk if j == k else sp.csr_matrix((n, n))
                if i == j:
                    z = z + K[k]
                if i == k and j != k:
                    z = z + K[j]
                row = row + z @ select[a]
            B.append(-float((1 - beta)/(Re*Wi))*(row @ Et))
        B = sp.vstack(B, format='csr')
        B.eliminate_zeros()
        del Et, HH, K, select, dA, row, kk, z
        Jall = sp.bmat([[AA,sp.vstack(G),B],[C,None,None],[CU,None,DD]], format='csr')
        Jall.eliminate_zeros()
        return Jall


    #Solve the steady equations without advancing physical time.
    def initialise_steady(state, tol=1e-8, maxiter=30):
        inertia = USE_MOMENTUM_CONVECTION
        stokes_start = True
        if Re <= 0.0 or Wi <= 0.0 or L**2 <= 3.0 or not 0.0 <= beta <= 1.0:
            raise ValueError("Steady solve requires Re>0, Wi>0, L^2>3 and 0<=beta<=1.")
        if USE_OLIVEIRA and 'steadyVelocityFlux' not in operators:
            operators.update(buildSteadyFlux(operators))
        problem = steady_operators(inertia)
        m = operators
        n = Ncells
        t0 = time.perf_counter()
        fluid, transport = steady_preconditioner()
        U = jnp.stack(state[:3], axis=1)
        p = state[3]
        P = problem["vector"](jnp.stack(state[5:14], axis=1).reshape(n, 3, 3))
        if stokes_start and float(jnp.max(abs(P))) == 0.0:
            # Exact same steady diffusion, pressure gradient and mass constraint as the PDE.
            nu = 1/float(Re)
            V = np.asarray(m["cell_volumes"])
            A = sp.block_diag([-nu*steady_csr(op["L"]) for op in m['velocity_operators_gpu']])
            if coupled_boundary:
                order = np.arange(3*n).reshape(n, 3).T.ravel()
                A = A - nu*steady_csr(m['velocity_boundary']['L'])[order,:][:,order]
            G = sp.vstack([steady_csr(a) for a in m['pressure_gradient_matrices']])
            C = sp.diags(1/V) @ sp.hstack(
                [steady_csr(a) for a in (m['steadyVelocityDivergence'] if USE_OLIVEIRA else m['velocity_divergence_matrices'])]
            )
            Cp = sp.diags(1/V) @ steady_csr(m['steadyPressureDivergence']) if USE_OLIVEIRA else None
            stokes_blocks = sp.bmat([[A,G],[C,Cp]], format="csr")
            B = np.asarray(laplacian_momentum_quadratic(jnp.zeros_like(U), m['velocity_bc_values'], mesh_data=m))
            if USE_OLIVEIRA:
                fb = jnp.sum(steadyFace(jnp.zeros_like(U), jnp.zeros(n), mesh_data=m)*m['Sf'], axis=1)
            else:
                fb = reconstruct_F(*jnp.zeros_like(U).T, U_bc=m['velocity_bc_values'], mesh_data=m)
            rhs = np.r_[
                (nu*B + np.asarray(pressure_drive) - np.asarray(pressure_gradient(jnp.zeros(n), p_face_bc=m["p_bc"], mesh_data=m))).T.reshape(
                    -1
                ),
                -np.asarray(m['face_divergence'] @ fb)/V
            ]

            def fp(v):
                u, q = fluid(v[:3*n].reshape(3, n).T, v[3*n:])
                return np.r_[u.T.reshape(-1),q]

            modes = np.asarray(m["pressure_modes"])
            left = np.asarray(m["pressure_left_modes"])

            def stokes_apply(v):
                r = stokes_blocks @ v
                r[3*n:] += left @ (modes.T @ v[3*n:])
                return r

            stokes_matrix = spla.LinearOperator(stokes_blocks.shape, matvec=stokes_apply, dtype=np.float64)
            xs, flag = spla.gmres(stokes_matrix, rhs, x0=np.r_[np.asarray(U).T.reshape(-1),np.asarray(p)],
                M=spla.LinearOperator(stokes_blocks.shape, matvec=fp), rtol=1e-8, atol=0.0, restart=80, maxiter=10)
            if flag:
                raise RuntimeError("Steady Stokes initial guess did not converge")
            U = jnp.asarray(xs[:3*n].reshape(3, n).T)
            p = jnp.asarray(xs[3*n:])
        x = problem["pack"](U, p, P)
        r, cache = problem["evaluate"](x, m)
        jax.block_until_ready(r)
        history = []
        shift = None

        def mass(v):
            u, q, P = problem["unpack"](v)
            return problem["pack"](u, jnp.zeros_like(q), P)

        print(f"Steady initial guess ready: {time.perf_counter()-t0:.2f}s", flush=True)
        for it in range(maxiter + 1):
            rnp = np.asarray(r)
            ru, rc, rp = problem["unpack"](r)
            errors = [float(jnp.max(abs(v))) for v in [ru,rc,rp]]
            history.append(dict(iteration=it, errors=errors, seconds=time.perf_counter() - t0))
            if it % STEADY_REPORT_INTERVAL == 0 or max(errors) < tol:
                print(
                    f"Steady {it}: momentum={errors[0]:.3e} continuity={errors[1]:.3e} constitutive={errors[2]:.3e} elapsed={time.perf_counter()-t0:.2f}s",
                    flush=True
                )
            if max(errors) < tol:
                U, p, P, F, G, av, lam, R, tau = cache
                A = problem["matrix"](av)
                Psi = problem["matrix"](P)
                p = normalise_pressure(p, mesh_data=m)
                out = (*U.T, p, F, *Psi.reshape(n, 9).T, tau, A, lam, R, jnp.zeros((n, 3)), state[19], p, jnp.asarray(0.0))
                if USE_OLIVEIRA:
                    out = out + (steadyFace(U, p, mesh_data=m),)
                return out
            if it == maxiter:
                break
            data = problem["prepare"](x, m)
            jax.block_until_ready(data)
            count = [0]
            flag = 0
            if shift is None:
                shift = float(jnp.max(jnp.sum(jnp.abs(data[2]), axis=2))) + 1.0/Wi
            T = transport(cache[3], data[2], shift)

            def precondition(v):
                u, q, P = problem["unpack"](jnp.asarray(v))
                du, dp = fluid(np.asarray(u), np.asarray(q))
                dP = T.solve(np.asarray(P).reshape(-1)).reshape(n, 6)
                return np.r_[du.T.reshape(-1),dp,dP.reshape(-1)]

            def matvec(y):
                value = jnp.asarray(precondition(y))
                return np.array(problem["tangent"](value, data, m) + shift*mass(value), copy=True)

            def cb(v):
                count[0] += 1

            op = spla.LinearOperator((len(x), len(x)), matvec=matvec, dtype=np.float64)
            y, flag = spla.gmres(op, -rnp, rtol=STEADY_LINEAR_TOL, atol=0.0, restart=min(STEADY_KRYLOV_RESTART, len(x)), maxiter=1,
                callback=cb, callback_type="pr_norm")
            dx = jnp.asarray(precondition(y))

            linearResidual = np.asarray(problem["tangent"](dx, data, m) + shift*mass(dx)) + rnp
            linear_relative = np.linalg.norm(linearResidual)/np.linalg.norm(rnp)
            if it % STEADY_REPORT_INTERVAL == 0:
                print(f"  Linear solve: {count[0]} GMRES iterations", flush=True)
            if not np.isfinite(linear_relative) or linear_relative >= 1.0:
                np.savez_compressed("steady_failure.npz", x=np.asarray(x), r=rnp, dx=np.asarray(dx), linearResidual=linearResidual,
                    linear_relative=linear_relative, flag=flag)
                raise RuntimeError(f"Steady Newton linear solve failed: true relative residual {linear_relative:.3e}")
            if (flag or linear_relative > STEADY_LINEAR_TOL) and it % STEADY_REPORT_INTERVAL == 0:
                print(f"  Inexact Newton step: true linear relative residual={linear_relative:.3e}", flush=True)
            old = float(jnp.linalg.norm(r))
            alpha = 1.0
            for ls in range(20):
                trial = x + alpha*dx
                rr, cc = problem["evaluate"](trial, m)
                admissible = bool(jnp.all(jnp.isfinite(rr)) & jnp.all(jnp.sum(cc[6], axis=1) < L**2) & jnp.all(cc[6] > 0))
                if admissible and float(jnp.linalg.norm(rr + alpha*shift*mass(dx))) < old:
                    break
                alpha *= 0.5
            else:
                raise RuntimeError("Steady Newton line search failed")
            shift *= float(jnp.linalg.norm(rr))/old
            x, r, cache = trial, rr, cc
        raise RuntimeError(f"Steady solve did not converge; final residuals {errors}")


    #Build steady face-flux operators for coupled velocity boundaries.
    def build_coupled_steady_flux(mesh):
        n = len(mesh['cell_volumes'])
        nf = len(mesh['owners'])
        sf = np.asarray(mesh['Sf'])
        free = ~np.all(np.asarray(mesh['velocity_dirichlet_faces']), axis=1)
        active = free & ~np.asarray(mesh['slip_faces'] | mesh['symmetry_faces'])
        face_block = np.asarray(mesh['faceBlock'])
        safe = np.where(active[:,None,None], face_block, np.eye(3))
        weight = np.linalg.solve(safe.transpose(0, 2, 1), sf[...,None])[...,0]
        weight *= active[:,None]
        owner = np.asarray(mesh['owners'])
        neighbour = np.asarray(mesh['N_safe'])
        inside = np.asarray(mesh['is_connected'])
        rows = np.arange(nf)
        average = sp.coo_matrix(
            (np.r_[np.where(inside, .5, 1.),np.where(inside, .5, 0.)], (np.r_[rows,rows], np.r_[owner,neighbour])), shape=(nf, n)
        ).tocsr()
        G = [steady_csr(a) for a in mesh['pressure_gradient_matrices']]
        faceG = [average @ g for g in G]
        normal = sum(sp.diags(sf[:,j]) @ faceG[j] for j in range(3))
        d = np.where(inside[:,None], np.asarray(mesh['q_rO']) - np.asarray(mesh['q_rN']), np.asarray(mesh['q_rO']))
        pressure = [faceG[j] + sp.diags(d[:,j]/np.sum(sf*d, axis=1)) @ (steady_csr(mesh['pressure_face_matrix']) - normal) for j in range(3)]
        velocity = [sp.diags(active*sf[:,j]) @ steady_csr(mesh['mass_face_matrices'][j]) for j in range(3)]
        pflux = sp.csr_matrix((nf, n))
        for i in range(3):
            I = steady_csr(mesh['mass_face_matrices'][i])
            weighted = sp.diags(weight[:,i]) @ I
            pflux += weighted @ G[i] - sp.diags(weight[:,i]) @ pressure[i]
        D = steady_csr(mesh['face_divergence'])
        return dict(
            steadyVelocityFlux=tuple(device_csr(a.tocsr()) for a in velocity),
            steadyPressureFlux=device_csr(pflux.tocsr()),
            steadyVelocityDivergence=tuple(device_csr((D @ a).tocsr()) for a in velocity),
            steadyPressureDivergence=device_csr((D @ pflux).tocsr())
        )


    #Assemble the steady Oliveira flux and continuity matrices.
    def buildSteadyFlux(mesh):
        if coupled_boundary:
            return build_coupled_steady_flux(mesh)

        def matrix(a):
            return sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)

        n = len(mesh['cell_volumes'])
        nf = len(mesh['owners'])
        owner = np.asarray(mesh['owners'])
        neighbour = np.asarray(mesh['N_safe'])
        inside = np.asarray(mesh['is_connected'])
        rows = np.arange(nf)
        average = sp.coo_matrix(
            (np.r_[np.where(inside, .5, 1.),np.where(inside, .5, 0.)], (np.r_[rows,rows], np.r_[owner,neighbour])), shape=(nf, n)
        ).tocsr()
        G = [matrix(a) for a in mesh['pressure_gradient_matrices']]
        faceG = [average @ g for g in G]
        sf = np.asarray(mesh['Sf'])
        normal = sum(sp.diags(sf[:,j]) @ faceG[j] for j in range(3))
        d = np.where(inside[:,None], np.asarray(mesh['q_rO']) - np.asarray(mesh['q_rN']), np.asarray(mesh['q_rO']))
        pressure = [faceG[j] + sp.diags(d[:,j]/np.sum(sf*d, axis=1)) @ (matrix(mesh['pressure_face_matrix']) - normal) for j in range(3)]
        diagonal = np.asarray(mesh['momentumDiagonal'])
        faceDiagonal = np.asarray(mesh['faceDiagonal'])
        free = ~np.asarray(mesh['velocity_dirichlet_faces'])
        active = ~np.asarray(mesh['slip_faces'] | mesh['symmetry_faces'])
        if np.any((faceDiagonal <= 0) & free & active[:,None]):
            raise ValueError('Steady Oliveira closure requires positive free-face momentum diagonals.')
        velocity = []
        pflux = sp.csr_matrix((nf, n))
        for j in range(3):
            I = matrix(mesh['mass_face_matrices'][j])
            weight = active*free[:,j]*sf[:,j]/np.where(faceDiagonal[:,j] > 0, faceDiagonal[:,j], 1.)
            velocity.append(sp.diags(active*free[:,j]*sf[:,j]) @ I)
            pflux = pflux + sp.diags(weight) @ (I @ G[j] - pressure[j])
        D = matrix(mesh['face_divergence'])
        return dict(
            steadyVelocityFlux=tuple(device_csr(a.tocsr()) for a in velocity),
            steadyPressureFlux=device_csr(pflux.tocsr()),
            steadyVelocityDivergence=tuple(device_csr((D @ a).tocsr()) for a in velocity),
            steadyPressureDivergence=device_csr((D @ pflux).tocsr())
        )


    return (
        steady_operators, steadyPreconditioner, steady_preconditioner,
        buildSteadyMatrix, initialise_steady, build_coupled_steady_flux,
        buildSteadyFlux,
    )
