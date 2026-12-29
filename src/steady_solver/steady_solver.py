# Numerical functions and setup moved from the supplied solver.

def build_steady(L, Ncells, Nfaces, PSEUDO_2D, Re, USE_OLIVEIRA, Wi, beta, coupled_boundary, div_tau, divergence_advection, fene_stage1,
    gradient, jax, jnp, laplacian_momentum_quadratic, log_stretch_pair, matrix_exp_3x3, np, operators, pressure_drive, pressure_gradient,
    reconstruct_F, sp, steadyFace, tau_stress):
    def steady_csr(a):
        """Convert a stored device sparse operator to SciPy CSR during steady setup."""
        return sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)

    # Build the steady residual and its linearized action.
    def steady_operators(inertia=True):
        """Write the steady residual, its linear action, and tensor/packing operations.

    Each nested function below is a specific equation operation, sharing the
    same mesh and six-component convention. The returned dictionary names
    these operations for the Newton solve; it does not select a new model.
    Momentum contains viscosity, pressure and polymer stress plus optional
    convection. Continuity uses the selected face coupling. The polymer
    residual contains advection, stretching, relaxation and optional diffusion.
    """
        steady_mesh = operators
        cell_count = Ncells
        face_count = Nfaces
        cell_volumes = steady_mesh["cell_volumes"]
        velocity_boundary_values = steady_mesh["velocity_bc_values"]
        polymer_boundary_values = steady_mesh["psi_bc"]
        symmetric_component_indices = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]

        def matrix(log_components):
            Q = jnp.zeros((cell_count, 3, 3))
            for k, (i, j) in enumerate(symmetric_component_indices):
                Q = Q.at[:, i, j].set(log_components[:, k]).at[:, j, i].set(log_components[:, k])
            return Q

        def vector(A):
            return jnp.stack([A[:, i, j] for i, j in symmetric_component_indices], axis=1)

        def pack(cell_velocity, pressure, log_components):
            return jnp.r_[cell_velocity.T.reshape(-1), pressure, log_components.reshape(-1)]

        def unpack(packed_unknowns):
            return (
                packed_unknowns[: 3 * cell_count].reshape(3, cell_count).T,
                packed_unknowns[3 * cell_count : 4 * cell_count],
                packed_unknowns[4 * cell_count :].reshape(cell_count, 6),
            )

        def stretch(lam, R, G):
            M = R.transpose(0, 2, 1) @ G @ R
            W = jnp.zeros_like(G)
            for i, j in [(0, 1), (0, 2), (1, 2)]:
                w = log_stretch_pair(lam[:, i], lam[:, j], M[:, i, j], M[:, j, i])
                W = W.at[:, i, j].set(w).at[:, j, i].set(w)
            W = W.at[:, 0, 0].set(2 * M[:, 0, 0]).at[:, 1, 1].set(2 * M[:, 1, 1]).at[:, 2, 2].set(2 * M[:, 2, 2])
            return R @ W @ R.transpose(0, 2, 1)

        def local(log_components, G):
            mu, R = jnp.linalg.eigh(matrix(log_components))
            lam = jnp.exp(mu)
            A = (R * lam[:, None, :]) @ R.transpose(0, 2, 1)
            f = (L**2 - 3) / (L**2 - jnp.sum(lam, axis=1))
            relax = (R * (1 / lam - f[:, None])[:, None, :]) @ R.transpose(0, 2, 1) / Wi
            return vector(A), vector(stretch(lam, R, G) + relax), lam, R

        def kinematics(cell_velocity, pressure, mesh):
            if USE_OLIVEIRA:
                W = steadyFace(cell_velocity, pressure, mesh_data=mesh)
                F = jnp.sum(W * mesh["Sf"], axis=1)
            else:
                F = reconstruct_F(*cell_velocity.T, U_bc=mesh["velocity_bc_values"], mesh_data=mesh)
            G = gradient(
                cell_velocity,
                mesh["A_inv_velocity"],
                phi_face_bc=mesh["velocity_bc_values"],
                dirichlet_faces=mesh["velocity_dirichlet_faces"],
                neumann_faces=mesh["velocity_neumann_faces"],
                face_flux=F,
                mesh_data=mesh,
            )
            return F, G

        def adv(F, log_components, mesh):
            return divergence_advection(
                F,
                mesh["A_inv_psi"],
                matrix(log_components).reshape(cell_count, 9),
                mesh["psi_bc"],
                mesh["psi_dirichlet_faces"],
                mesh["psi_neumann_faces"],
                mesh_data=mesh,
            ).reshape(cell_count, 3, 3)

        def convection(F, cell_velocity, mesh):
            return divergence_advection(
                F,
                mesh["A_inv_velocity"],
                cell_velocity,
                mesh["velocity_bc_values"],
                mesh["velocity_dirichlet_faces"],
                mesh["velocity_neumann_faces"],
                mesh_data=mesh,
            )

        nu = float(beta / Re)
        sigma = float((1 - beta) / (Re * Wi))

        def evaluate(packed_unknowns, mesh):
            cell_velocity, pressure, log_components = unpack(packed_unknowns)
            F, G = kinematics(cell_velocity, pressure, mesh)
            Psi = matrix(log_components)
            A = jax.vmap(matrix_exp_3x3)(Psi)
            lam, R = jnp.linalg.eigh(A)
            av = vector(A)
            tau = tau_stress(A, L, 0)
            ru = (
                -nu * laplacian_momentum_quadratic(cell_velocity, mesh["velocity_bc_values"], mesh_data=mesh)
                + pressure_gradient(pressure, p_face_bc=mesh["p_bc"], mesh_data=mesh)
                - sigma * jnp.stack(div_tau(Psi, A, mesh_data=mesh), axis=1)
                - pressure_drive
            )
            if inertia:
                ru = ru + convection(F, cell_velocity, mesh)
            modes = mesh["pressure_modes"]
            left = mesh["pressure_left_modes"]
            rc = (mesh["face_divergence"] @ F) / mesh["cell_volumes"] + left @ (modes.T @ pressure)
            # K is the existing spatial RHS; dt=0 performs no time advance.
            K = fene_stage1(
                F,
                *cell_velocity.T,
                *Psi.reshape(cell_count, 9).T,
                A,
                lam,
                R,
                jnp.asarray(0.0),
                Wi,
                L,
                0,
                U_bc=mesh["velocity_bc_values"],
                mesh_data=mesh,
            )[5]
            f = (L**2 - 3) / (L**2 - jnp.sum(lam, axis=1))
            relax = (R * (1 / lam - f[:, None])[:, None, :]) @ R.transpose(0, 2, 1) / Wi
            rp = -vector(K.reshape(cell_count, 3, 3) + relax)
            return pack(ru, rc, rp), (cell_velocity, pressure, log_components, F, G, av, lam, R, tau)

        def prepare(packed_unknowns, mesh):
            _, cache = evaluate(packed_unknowns, mesh)
            cell_velocity, pressure, log_components, F, G, av, lam, R, tau = cache
            da = []
            dn = []
            # Use the existing analytical exponential rule so dA and dPsi stay consistent.
            _, conformation_action = jax.linearize(
                lambda value: jax.vmap(matrix_exp_3x3)(matrix(value)), log_components
            )
            for k in range(6):
                step = np.finfo(float).eps ** (1 / 3) * (1 + jnp.abs(log_components[:, k]))
                d = jnp.zeros_like(log_components).at[:, k].set(step)
                _, reaction_plus, _, _ = local(log_components + d, G)
                _, nm, _, _ = local(log_components - d, G)
                direction = jnp.zeros_like(log_components).at[:, k].set(1.0)
                changeA = conformation_action(direction)
                da.append(vector(changeA))
                dn.append((reaction_plus - nm) / (2 * step[:, None]))
            return cache, jnp.stack(da, axis=2), jnp.stack(dn, axis=2)

        def tangent(v, data, mesh):
            cache, E, J = data
            cell_velocity, pressure, log_components, F, G, av, lam, R, tau = cache
            u, q, Z = unpack(v)
            zero = jnp.zeros((face_count, 3))
            if USE_OLIVEIRA:
                dW = jax.jvp(lambda a, b: steadyFace(a, b, mesh_data=mesh), (cell_velocity, pressure), (u, q))[1]
                dF = jnp.sum(dW * mesh["Sf"], axis=1)
            else:
                dF = reconstruct_F(*u.T, U_bc=zero, mesh_data=mesh)
            dG = gradient(
                u,
                mesh["A_inv_velocity"],
                phi_face_bc=zero,
                dirichlet_faces=mesh["velocity_dirichlet_faces"],
                neumann_faces=mesh["velocity_neumann_faces"],
                face_flux=dF,
                mesh_data=mesh,
            )
            dA = matrix(jnp.einsum("cij,cj->ci", E, Z))
            A = matrix(av)
            Psi = matrix(log_components)
            changePsi = matrix(Z)
            df = jax.jvp(
                lambda psi, conformation: jnp.stack(div_tau(psi, conformation, mesh_data=mesh), axis=1),
                (Psi, A), (changePsi, dA)
            )[1]
            ru = -nu * laplacian_momentum_quadratic(u, zero, mesh_data=mesh) + pressure_gradient(q, mesh_data=mesh) - sigma * df
            if inertia:
                ru = ru + jax.jvp(lambda f, u: convection(f, u, mesh), (F, cell_velocity), (dF, u))[1]
            rc = (mesh["face_divergence"] @ dF) / mesh["cell_volumes"] + mesh["pressure_left_modes"] @ (mesh["pressure_modes"].T @ q)
            rp = (
                vector(jax.jvp(lambda f, pressure: adv(f, pressure, mesh), (F, log_components), (dF, Z))[1])
                - jnp.einsum("cij,cj->ci", J, Z)
                - vector(stretch(lam, R, dG))
            )
            # MAD is lagged in this Newton/Picard Jacobian; its FULL value stays in evaluate.
            return pack(ru, rc, rp)

        return dict(
            evaluate=jax.jit(evaluate),
            prepare=jax.jit(prepare),
            tangent=jax.jit(tangent),
            pack=pack,
            unpack=unpack,
            matrix=matrix,
            vector=vector,
            stretch=jax.jit(stretch),
        )

    def buildSteadyMatrix(problem, mesh, size, batch_size=4):
        """Assemble the existing matrix-free tangent by sparse AD colouring."""
        cell_count = len(mesh["cell_volumes"])
        face_count = len(mesh["owners"])
        fields = problem["unpack"](np.arange(size))
        dofs = np.column_stack(fields)
        nvar = dofs.shape[1]

        def structure(a):
            a = steady_csr(a).copy() if not sp.issparse(a) else a.tocsr().copy()
            a.eliminate_zeros()
            a.data = np.ones(len(a.data), dtype=np.int32)
            return a

        cells = sp.eye(cell_count, format="csr", dtype=np.int32)
        gradients = cells.copy()
        faces = sp.csr_matrix((face_count, cell_count), dtype=np.int32)
        seen = set()
        for op in list(mesh["velocity_operators_gpu"]) + [mesh["polymer_operator_gpu"]]:
            if id(op) in seen:
                continue
            seen.add(id(op))
            for a in op.get("G", ()):
                gradients = gradients + structure(a)
            if "L" in op:
                cells = cells + structure(op["L"])
            for a in op.get("E", ()):
                faces = faces + structure(a)
            if "I" in op:
                faces = faces + structure(op["I"])
        if coupled_boundary:

            def boundary_structure(matrix):
                matrix = steady_csr(matrix).tocoo()
                return sp.coo_matrix(
                    (np.ones(len(matrix.data), dtype=np.int32), (matrix.row // 3, matrix.col // 3)), shape=(matrix.shape[0] // 3, cell_count)
                ).tocsr()

            patch = mesh["velocity_boundary"]
            cells = cells + boundary_structure(patch["L"])
            for j in range(3):
                gradients = gradients + boundary_structure(patch["G" + str(j)])
            for name in ("E0", "E1", "I"):
                faces = faces + boundary_structure(patch[name])
        for a in mesh["mass_face_matrices"]:
            faces = faces + structure(a)
        for a in list(mesh["pressure_gradient_matrices"]) + list(mesh["velocity_divergence_matrices"]):
            cells = cells + structure(a)
        owners = np.asarray(mesh["owners"])
        neighbours = np.asarray(mesh["N_safe"])
        connected = np.asarray(mesh["is_connected"])
        face_ids = np.arange(face_count)
        selector = sp.coo_matrix(
            (
                np.ones(face_count + connected.sum(), dtype=np.int32),
                (np.r_[face_ids, face_ids[connected]], np.r_[owners, neighbours[connected]]),
            ),
            shape=(face_count, cell_count),
        ).tocsr()
        pattern = (cells + gradients + structure(mesh["face_divergence"]) @ (faces + selector @ gradients)).tocsr()
        pattern = (pattern + structure(mesh["face_divergence"]) @ structure(mesh["pressure_face_matrix"])).tocsr()
        pattern = (pattern + pattern @ pattern).tocsr()
        pattern.sum_duplicates()
        pattern.data[:] = 1
        pattern.sort_indices()

        conflicts = (pattern.T @ pattern).tocsr()
        conflicts.setdiag(0)
        conflicts.eliminate_zeros()
        colors = np.full(cell_count, -1, dtype=int)
        last_color = -1
        for cell in np.argsort(-np.diff(conflicts.indptr), kind="stable"):
            neighbours = conflicts.indices[conflicts.indptr[cell] : conflicts.indptr[cell + 1]]
            used = colors[neighbours]
            unavailable = np.zeros(last_color + 2, dtype=bool)
            unavailable[used[used >= 0]] = True
            color = np.flatnonzero(~unavailable)[0]
            colors[cell] = color
            last_color = max(last_color, color)
        rows = np.repeat(np.arange(cell_count), np.diff(pattern.indptr))
        edge_colors = colors[pattern.indices]
        edges = [np.flatnonzero(edge_colors == color) for color in range(last_color + 1)]
        nodes = [np.flatnonzero(colors == color) for color in range(last_color + 1)]
        inverse = np.argsort(dofs.reshape(-1))
        local_mesh = dict(mesh)
        # The known pressure gauge is applied separately; the physical Jacobian is local.
        local_mesh["pressure_left_modes"] = jnp.zeros_like(mesh["pressure_left_modes"])

        @jax.jit
        def responses(directions, data, local_mesh):
            return jax.vmap(lambda direction: problem["tangent"](direction, data, local_mesh))(directions)

        def assemble(data):
            values = np.zeros((pattern.nnz, nvar, nvar))
            directions = np.zeros((batch_size, size))
            for component in range(nvar):
                for start in range(0, last_color + 1, batch_size):
                    directions.fill(0.0)
                    stop = min(start + batch_size, last_color + 1)
                    for k, color in enumerate(range(start, stop)):
                        directions[k, dofs[nodes[color], component]] = 1.0
                    answer = np.asarray(responses(jnp.asarray(directions), data, local_mesh))
                    for k, color in enumerate(range(start, stop)):
                        use = edges[color]
                        values[use, :, component] = answer[k, dofs[rows[use]]]
            matrix = sp.bsr_matrix((values, pattern.indices, pattern.indptr), shape=(size, size)).tocsr()
            matrix.eliminate_zeros()
            return matrix[inverse, :][:, inverse].tocsr()

        return assemble, dict(colors=int(last_color + 1), cell_nonzeros=int(pattern.nnz), directions=int(nvar * (last_color + 1)))

        def diag(v):
            return sp.diags(np.asarray(v, dtype=float))

        steady_mesh = mesh
        cell_count = len(mesh["cell_volumes"])
        face_count = len(mesh["owners"])
        cell_volumes = np.asarray(steady_mesh["cell_volumes"])
        IV = diag(1 / cell_volumes)
        D = steady_csr(steady_mesh["face_divergence"])
        G = [steady_csr(a) for a in steady_mesh["pressure_gradient_matrices"]]
        C = IV @ sp.hstack([steady_csr(a) for a in steady_mesh["velocity_divergence_matrices"]], format="csr")
        cell_velocity, pressure, log_components, F, GradU, av, lam, R, tau = data[0]
        cell_velocity = np.asarray(cell_velocity)
        log_components = np.asarray(log_components)
        F = np.asarray(F)
        A = np.asarray(problem["matrix"](av))
        symmetric_component_indices = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
        select = [
            sp.csr_matrix((np.ones(cell_count), (np.arange(cell_count), 6 * np.arange(cell_count) + q)), shape=(cell_count, 6 * cell_count))
            for q in range(6)
        ]
        owner = np.asarray(steady_mesh["owners"])
        neigh = np.asarray(steady_mesh["N_safe"])
        inside = np.asarray(steady_mesh["is_connected"])
        O = sp.csr_matrix((np.ones(face_count), (np.arange(face_count), owner)), shape=(face_count, cell_count))
        N = sp.csr_matrix((np.ones(face_count), (np.arange(face_count), neigh)), shape=(face_count, cell_count))
        up = (F >= 0) | ~inside
        PO = diag(up) @ O + diag(~up) @ N
        DN = diag(up) @ N + diag(~up) @ O
        d = np.where(
            up[:, None],
            np.asarray(steady_mesh["q_rO"]) - np.asarray(steady_mesh["q_rN"]),
            np.asarray(steady_mesh["q_rN"]) - np.asarray(steady_mesh["q_rO"]),
        )
        rf = np.where(up[:, None], np.asarray(steady_mesh["q_rO"]), np.asarray(steady_mesh["q_rN"]))
        dist2 = (d * d).sum(1)
        frac = np.where(inside, (rf * d).sum(1) / np.where(dist2 > 0, dist2, 1), 0.5)
        distance_fraction = np.where(up, 1.0 - np.asarray(steady_mesh["interp_weight"]), np.asarray(steady_mesh["interp_weight"]))
        frac = np.where(inside & ((frac <= 0.0) | (frac >= 1.0)), distance_fraction, frac)
        skew = rf - frac[:, None] * d
        valid_geo = (dist2 > 0) & (frac > 0) & (frac < 1)
        xf = 0.5 * (1 + frac)
        xf = np.where(valid_geo, xf, 0.75)

        def face_matrix(values, velocity_boundary_values, op, dirichlet):
            gg = [steady_csr(op["G"][j]) for j in range(3)]
            grad = np.column_stack([gg[j] @ values + steady_csr(op["GB"][j]) @ velocity_boundary_values for j in range(3)])
            gp = np.where(up[:, None], grad[owner], grad[neigh])
            gd = np.where(up[:, None], grad[neigh], grad[owner])
            pp = np.where(up, values[owner], values[neigh]) + (gp * skew).sum(1)
            dd = np.where(up, values[neigh], values[owner]) + (gd * skew).sum(1)
            uu = dd - 2 * (gp * d).sum(1)
            difference = dd - uu
            normal = (pp - uu) / np.where(difference != 0, difference, 1)
            valid = (difference != 0) & (normal > 0) & (normal < 1)
            low = normal < 3 / 8
            middle = normal <= xf / (2 * xf - 0.5)
            a = np.where(low, 4 / 3 * xf * (1 + xf), np.where(middle, 4 * xf * (1 - xf), 1 - xf))
            b = np.where(low, 0, np.where(middle, 2 * xf * (xf - 0.5), xf))
            a = np.where(valid, a, 1)
            b = np.where(valid, b, 0)
            H = diag(a) @ PO + diag(1 - a) @ DN
            for j in range(3):
                H = H + diag(skew[:, j]) @ (diag(a) @ PO + diag(1 - a) @ DN) @ gg[j]
                H = H - diag(2 * (1 - a - b) * d[:, j]) @ PO @ gg[j]
            H = diag(valid_geo) @ H + diag(~valid_geo) @ PO
            H = diag(inside) @ H + diag(~inside & ~dirichlet) @ steady_csr(op["E"][0])
            face = pp + (a - 1) * (pp - uu) + b * (dd - uu)
            face = np.where(valid_geo, face, PO @ values)
            wall = np.where(
                dirichlet, velocity_boundary_values, steady_csr(op["E"][0]) @ values + steady_csr(op["EB"][0]) @ velocity_boundary_values
            )
            face = np.where(inside, face, wall)
            H.eliminate_zeros()
            return IV @ D @ diag(F) @ H, IV @ D @ diag(face)

        vel = steady_mesh["velocity_operators_gpu"]
        poly = steady_mesh["polymer_operator_gpu"]
        ubc = np.asarray(steady_mesh["velocity_bc_values"])
        pbc = np.asarray(steady_mesh["psi_bc"])[:, [0, 4, 8, 1, 2, 5]]
        vmask = np.asarray(steady_mesh["velocity_dirichlet_faces"])
        pmask = np.asarray(steady_mesh["psi_dirichlet_faces"])
        if inertia:
            adu = [face_matrix(cell_velocity[:, j], ubc[:, j], vel[j], vmask[:, j]) for j in range(3)]
        adp = [face_matrix(log_components[:, j], pbc[:, j], poly, pmask) for j in range(6)]
        sf = np.asarray(steady_mesh["Sf"])
        not_normal = ~np.asarray(steady_mesh["slip_faces"] | steady_mesh["symmetry_faces"])
        flux = [diag(not_normal * sf[:, j]) @ steady_csr(steady_mesh["mass_face_matrices"][j]) for j in range(3)]
        Avec = []
        for i in range(3):
            row = []
            for k in range(3):
                a = (-float(beta / Re) * steady_csr(vel[i]["L"])) if i == k else sp.csr_matrix((cell_count, cell_count))
                if inertia:
                    a = a + adu[i][1] @ flux[k] + (adu[i][0] if i == k else 0)
                row.append(a)
            Avec.append(row)
        AA = sp.bmat(Avec, format="csr")
        AA.eliminate_zeros()
        if inertia:
            del adu
        del Avec
        # Exactly the Gauss/normal-flux velocity gradient used by the constitutive RHS.
        interp = [steady_csr(vel[j]["I"]) for j in range(3)]
        invarea2 = 1 / (sf * sf).sum(1)
        H = {}
        for i in range(3):
            for k in range(3):
                face = (interp[i] if i == k else sp.csr_matrix((face_count, cell_count))) + diag(sf[:, i] * invarea2) @ (
                    flux[k] - diag(sf[:, k]) @ interp[k]
                )
                for j in range(3):
                    H[i, j, k] = sp.csr_matrix((cell_count, cell_count)) if PSEUDO_2D and j == 2 else IV @ D @ diag(sf[:, j]) @ face
        coeff = []
        for i in range(3):
            for j in range(3):
                basis = jnp.zeros((cell_count, 3, 3)).at[:, i, j].set(1.0)
                coeff.append(np.asarray(problem["vector"](problem["stretch"](lam, R, basis))))
        CU = []
        for k in range(3):
            block = sp.csr_matrix((6 * cell_count, cell_count))
            for a in range(6):
                packed_solution = adp[a][1] @ flux[k]
                for i in range(3):
                    for j in range(3):
                        packed_solution = packed_solution - diag(coeff[3 * i + j][:, a]) @ H[i, j, k]
                block = block + select[a].T @ packed_solution
            CU.append(block)
        CU = sp.hstack(CU, format="csr")
        CU.eliminate_zeros()
        del H, coeff, basis, block, face, interp, invarea2
        J = np.asarray(data[2])
        E = np.asarray(data[1])
        DD = (
            sum(select[j].T @ adp[j][0] @ select[j] for j in range(6))
            - sp.bsr_matrix((J, np.arange(cell_count), np.arange(cell_count + 1)), shape=(6 * cell_count, 6 * cell_count)).tocsr()
        )
        DD.eliminate_zeros()
        del adp, face_matrix, PO, DN, O, N, d, rf, skew, xf, valid_geo, dist2, frac, up, flux
        # Historical unreachable assembly; the active sparse assembly above uses the direct-mapping tangent.
        weight = np.asarray(steady_mesh["interp_weight"])
        Ip = diag(inside) @ (diag(weight) @ steady_csr(poly["E"][0]) + diag(1 - weight) @ steady_csr(poly["E"][1])) + diag(
            ~inside & ~pmask
        ) @ steady_csr(poly["E"][0])
        ab = np.asarray(steady_mesh["A_bc"])
        A9 = A.reshape(cell_count, 9)
        af = weight[:, None] * (steady_csr(poly["E"][0]) @ A9 + steady_csr(poly["EB"][0]) @ ab) + (1 - weight)[:, None] * (
            steady_csr(poly["E"][1]) @ A9 + steady_csr(poly["EB"][1]) @ ab
        )
        af = np.where(inside[:, None], af, np.where(pmask[:, None], ab, steady_csr(poly["E"][0]) @ A9 + steady_csr(poly["EB"][0]) @ ab))
        dA = [np.asarray(IV @ D @ (sf[:, j, None] * af)).reshape(cell_count, 3, 3) for j in range(3)]
        if PSEUDO_2D:
            dA[2] = np.zeros_like(dA[2])
        del af, A9, ab
        HH = [(sp.csr_matrix((cell_count, cell_count)) if PSEUDO_2D and j == 2 else IV @ D @ diag(sf[:, j]) @ Ip) for j in range(3)]
        del Ip
        f = (float(L) ** 2 - 3) / (float(L) ** 2 - np.trace(A, axis1=1, axis2=2))
        fp = f * f / (float(L) ** 2 - 3)
        divA = sum(dA[j][:, :, j] for j in range(3))
        gradT = np.column_stack([np.trace(dA[j], axis1=1, axis2=2) for j in range(3)])
        gradf = fp[:, None] * gradT
        K = [diag(f) @ HH[j] + diag(gradf[:, j]) for j in range(3)]
        Et = sp.bsr_matrix((E, np.arange(cell_count), np.arange(cell_count + 1)), shape=(6 * cell_count, 6 * cell_count)).tocsr()
        Et.eliminate_zeros()
        B = []
        for i in range(3):
            kk = diag(fp * divA[:, i] + np.sum(2 * f[:, None] * fp[:, None] / (float(L) ** 2 - 3) * A[:, i, :] * gradT, axis=1))
            kk = kk + sum(diag(fp * A[:, i, j]) @ HH[j] for j in range(3))
            row = sp.csr_matrix((cell_count, 6 * cell_count))
            for a, (j, k) in enumerate(symmetric_component_indices):
                packed_solution = kk if j == k else sp.csr_matrix((cell_count, cell_count))
                if i == j:
                    packed_solution = packed_solution + K[k]
                if i == k and j != k:
                    packed_solution = packed_solution + K[j]
                row = row + packed_solution @ select[a]
            B.append(-float((1 - beta) / (Re * Wi)) * (row @ Et))
        B = sp.vstack(B, format="csr")
        B.eliminate_zeros()
        del Et, HH, K, select, dA, row, kk, packed_solution
        Jall = sp.bmat([[AA, sp.vstack(G), B], [C, None, None], [CU, None, DD]], format="csr")
        Jall.eliminate_zeros()
        return Jall
    return (buildSteadyMatrix, steady_csr, steady_operators,)


def build_steady_initialisation(L, Ncells, Re, STEADY_KRYLOV_RESTART, STEADY_LINEAR_TOL, STEADY_REPORT_INTERVAL, USE_MOMENTUM_CONVECTION,
    USE_OLIVEIRA, Wi, beta, buildSteadyFlux, coupled_boundary, jax, jnp, laplacian_momentum_quadratic, normalise_pressure, np, operators,
    pressure_drive, pressure_gradient, reconstruct_F, sp, spla, steadyFace, steady_csr, steady_operators, steady_preconditioner, time):
    # Solve the steady initialization without advancing physical time.
    def initialise_steady(state, tol=1e-8, maxiter=30):
        """Solve the coupled steady equations with the existing Newton/Krylov method.

    Build the steady equations and their preconditioners. Optionally form a
    Stokes initial guess, then update velocity, pressure and log-conformation
    together. Preserve the existing admissibility and residual checks.
    The resulting fields initialise the same transient state layout.
    State entries follow the state layout documented at the top of this file.
    """
        inertia = USE_MOMENTUM_CONVECTION
        stokes_start = True
        if Re <= 0.0 or Wi <= 0.0 or L**2 <= 3.0 or not 0.0 <= beta <= 1.0:
            raise ValueError("Steady solve requires Re>0, Wi>0, L^2>3 and 0<=beta<=1.")
        if USE_OLIVEIRA and "steadyVelocityFlux" not in operators:
            operators.update(buildSteadyFlux(operators))
        steady_equations = steady_operators(inertia)
        steady_mesh = operators
        cell_count = Ncells
        t0 = time.perf_counter()
        fluid, transport = steady_preconditioner()
        cell_velocity = jnp.stack(state[:3], axis=1)
        pressure = state[3]
        log_components = steady_equations["vector"](jnp.stack(state[5:14], axis=1).reshape(cell_count, 3, 3))
        if stokes_start and float(jnp.max(abs(log_components))) == 0.0:
            # Exact same steady diffusion, pressure gradient and mass constraint as the PDE.
            nu = 1 / float(Re)
            cell_volumes = np.asarray(steady_mesh["cell_volumes"])
            A = sp.block_diag([-nu * steady_csr(op["L"]) for op in steady_mesh["velocity_operators_gpu"]])
            if coupled_boundary:
                order = np.arange(3 * cell_count).reshape(cell_count, 3).T.ravel()
                A = A - nu * steady_csr(steady_mesh["velocity_boundary"]["L"])[order, :][:, order]
            G = sp.vstack([steady_csr(a) for a in steady_mesh["pressure_gradient_matrices"]])
            C = sp.diags(1 / cell_volumes) @ sp.hstack(
                [
                    steady_csr(a)
                    for a in (steady_mesh["steadyVelocityDivergence"] if USE_OLIVEIRA else steady_mesh["velocity_divergence_matrices"])
                ]
            )
            Cp = sp.diags(1 / cell_volumes) @ steady_csr(steady_mesh["steadyPressureDivergence"]) if USE_OLIVEIRA else None
            stokes_blocks = sp.bmat([[A, G], [C, Cp]], format="csr")
            B = np.asarray(
                laplacian_momentum_quadratic(jnp.zeros_like(cell_velocity), steady_mesh["velocity_bc_values"], mesh_data=steady_mesh)
            )
            if USE_OLIVEIRA:
                fb = jnp.sum(
                    steadyFace(jnp.zeros_like(cell_velocity), jnp.zeros(cell_count), mesh_data=steady_mesh) * steady_mesh["Sf"], axis=1
                )
            else:
                fb = reconstruct_F(*jnp.zeros_like(cell_velocity).T, U_bc=steady_mesh["velocity_bc_values"], mesh_data=steady_mesh)
            rhs = np.r_[
                (
                    nu * B
                    + np.asarray(pressure_drive)
                    - np.asarray(pressure_gradient(jnp.zeros(cell_count), p_face_bc=steady_mesh["p_bc"], mesh_data=steady_mesh))
                ).T.reshape(-1),
                -np.asarray(steady_mesh["face_divergence"] @ fb) / cell_volumes,
            ]

            def fp(v):
                u, q = fluid(v[: 3 * cell_count].reshape(3, cell_count).T, v[3 * cell_count :])
                return np.r_[u.T.reshape(-1), q]

            modes = np.asarray(steady_mesh["pressure_modes"])
            left = np.asarray(steady_mesh["pressure_left_modes"])

            def stokes_apply(v):
                equation_residual = stokes_blocks @ v
                equation_residual[3 * cell_count :] += left @ (modes.T @ v[3 * cell_count :])
                return equation_residual

            stokes_matrix = spla.LinearOperator(stokes_blocks.shape, matvec=stokes_apply, dtype=np.float64)
            xs, flag = spla.gmres(
                stokes_matrix,
                rhs,
                x0=np.r_[np.asarray(cell_velocity).T.reshape(-1), np.asarray(pressure)],
                M=spla.LinearOperator(stokes_blocks.shape, matvec=fp),
                rtol=1e-8,
                atol=0.0,
                restart=80,
                maxiter=10,
            )
            if flag:
                raise RuntimeError("Steady Stokes initial guess did not converge")
            cell_velocity = jnp.asarray(xs[: 3 * cell_count].reshape(3, cell_count).T)
            pressure = jnp.asarray(xs[3 * cell_count :])
        packed_unknowns = steady_equations["pack"](cell_velocity, pressure, log_components)
        equation_residual, cache = steady_equations["evaluate"](packed_unknowns, steady_mesh)
        jax.block_until_ready(equation_residual)
        history = []
        shift = None

        def mass(v):
            u, q, log_components = steady_equations["unpack"](v)
            return steady_equations["pack"](u, jnp.zeros_like(q), log_components)

        print(f"Steady initial guess ready: {time.perf_counter()-t0:.2f}s", flush=True)
        for it in range(maxiter + 1):
            rnp = np.asarray(equation_residual)
            ru, rc, rp = steady_equations["unpack"](equation_residual)
            errors = [float(jnp.max(abs(v))) for v in [ru, rc, rp]]
            history.append(dict(iteration=it, errors=errors, seconds=time.perf_counter() - t0))
            if it % STEADY_REPORT_INTERVAL == 0 or max(errors) < tol:
                print(
                    f"Steady {it}: momentum={errors[0]:.3e} continuity={errors[1]:.3e} constitutive={errors[2]:.3e} elapsed={time.perf_counter()-t0:.2f}s",
                    flush=True,
                )
            if max(errors) < tol:
                cell_velocity, pressure, log_components, F, G, av, lam, R, tau = cache
                A = steady_equations["matrix"](av)
                Psi = steady_equations["matrix"](log_components)
                pressure = normalise_pressure(pressure, mesh_data=steady_mesh)
                out = (
                    *cell_velocity.T,
                    pressure,
                    F,
                    *Psi.reshape(cell_count, 9).T,
                    tau,
                    A,
                    lam,
                    R,
                    jnp.zeros((cell_count, 3)),
                    state[19],
                    pressure,
                    jnp.asarray(0.0),
                )
                if USE_OLIVEIRA:
                    out = out + (steadyFace(cell_velocity, pressure, mesh_data=steady_mesh),)
                return out
            if it == maxiter:
                break
            data = steady_equations["prepare"](packed_unknowns, steady_mesh)
            jax.block_until_ready(data)
            count = [0]
            flag = 0
            if shift is None:
                shift = float(jnp.max(jnp.sum(jnp.abs(data[2]), axis=2))) + 1.0 / Wi
            T = transport(cache[3], data[2], shift)

            def precondition(v):
                u, q, log_components = steady_equations["unpack"](jnp.asarray(v))
                du, dp = fluid(np.asarray(u), np.asarray(q))
                dP = T.solve(np.asarray(log_components).reshape(-1)).reshape(cell_count, 6)
                return np.r_[du.T.reshape(-1), dp, dP.reshape(-1)]

            def matvec(y):
                value = jnp.asarray(precondition(y))
                return np.array(steady_equations["tangent"](value, data, steady_mesh) + shift * mass(value), copy=True)

            def cb(v):
                count[0] += 1

            op = spla.LinearOperator((len(packed_unknowns), len(packed_unknowns)), matvec=matvec, dtype=np.float64)
            y, flag = spla.gmres(
                op,
                -rnp,
                rtol=STEADY_LINEAR_TOL,
                atol=0.0,
                restart=min(STEADY_KRYLOV_RESTART, len(packed_unknowns)),
                maxiter=1,
                callback=cb,
                callback_type="pr_norm",
            )
            dx = jnp.asarray(precondition(y))

            linearResidual = np.asarray(steady_equations["tangent"](dx, data, steady_mesh) + shift * mass(dx)) + rnp
            linear_relative = np.linalg.norm(linearResidual) / np.linalg.norm(rnp)
            if it % STEADY_REPORT_INTERVAL == 0:
                print(f"  Linear solve: {count[0]} GMRES iterations", flush=True)
            if not np.isfinite(linear_relative) or linear_relative >= 1.0:
                np.savez_compressed(
                    "steady_failure.npz",
                    x=np.asarray(packed_unknowns),
                    r=rnp,
                    dx=np.asarray(dx),
                    linearResidual=linearResidual,
                    linear_relative=linear_relative,
                    flag=flag,
                )
                raise RuntimeError(f"Steady Newton linear solve failed: true relative residual {linear_relative:.3e}")
            if (flag or linear_relative > STEADY_LINEAR_TOL) and it % STEADY_REPORT_INTERVAL == 0:
                print(f"  Inexact Newton step: true linear relative residual={linear_relative:.3e}", flush=True)
            old = float(jnp.linalg.norm(equation_residual))
            alpha = 1.0
            for ls in range(20):
                trial = packed_unknowns + alpha * dx
                rr, cc = steady_equations["evaluate"](trial, steady_mesh)
                admissible = bool(jnp.all(jnp.isfinite(rr)) & jnp.all(jnp.sum(cc[6], axis=1) < L**2) & jnp.all(cc[6] > 0))
                if admissible and float(jnp.linalg.norm(rr + alpha * shift * mass(dx))) < old:
                    break
                alpha *= 0.5
            else:
                raise RuntimeError("Steady Newton line search failed")
            shift *= float(jnp.linalg.norm(rr)) / old
            packed_unknowns, equation_residual, cache = trial, rr, cc
        raise RuntimeError(f"Steady solve did not converge; final residuals {errors}")
    return (initialise_steady,)
