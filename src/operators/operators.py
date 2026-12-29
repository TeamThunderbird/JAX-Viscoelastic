# Numerical functions and setup moved from the supplied solver.

def build_face_sum(cell_face_sign, cell_faces, cuda_face_sum, jax, jnp):
    default_cell_face_sign = cell_face_sign
    default_cell_faces = cell_faces
    # ===========================================================================================================================================================
    # Face sums
    # Add face contributions to each cell using its owner/neighbour signs.
    # Unsigned sums are used when both cells need the same positive contribution.
    # ===========================================================================================================================================================
    @jax.jit
    def face_to_cell_sumJAX(face_value, unsigned=False, *, mesh_data=None):
        """Sum incident face values into cells, using orientation signs unless unsigned=True."""
        if mesh_data is None:
            mesh_data = {"cell_face_sign": default_cell_face_sign, "cell_faces": default_cell_faces}
        cell_face_sign = mesh_data["cell_face_sign"]
        cell_faces = mesh_data["cell_faces"]
        sign = jnp.where(unsigned, jnp.abs(cell_face_sign), cell_face_sign)

        if face_value.ndim == 1:
            return jnp.sum(sign * face_value[cell_faces], axis=1)

        elif face_value.ndim == 2:
            return jnp.sum(sign[:, :, None] * face_value[cell_faces], axis=1)

        else:
            return jnp.sum(sign[:, :, None, None] * face_value[cell_faces], axis=1)


    @jax.custom_jvp
    def face_to_cell_sumCUDA(face_value, unsigned=False, mesh_data=None):
        """Sum incident face values into cells, using orientation signs unless unsigned=True."""
        if mesh_data is None:
            mesh_data = {"cell_face_sign": default_cell_face_sign, "cell_faces": default_cell_faces}
        return cuda_face_sum(face_value, unsigned, mesh_data)


    @face_to_cell_sumCUDA.defjvp
    def face_to_cell_sumCUDAJVP(inputs, tangents):
        value = face_to_cell_sumCUDA(*inputs)
        def mathematical_operation(face_value, unsigned, mesh_data):
            return face_to_cell_sumJAX(face_value, unsigned, mesh_data=mesh_data)
        _, change = jax.jvp(mathematical_operation, inputs, tangents)
        return value, change

    @jax.jit
    def face_to_cell_sum(face_value, unsigned=False, *, mesh_data=None):
        return face_to_cell_sumCUDA(face_value, unsigned, mesh_data)


    def vector_face_mask(mask):
        """Add a component axis to a scalar face mask so it broadcasts over vectors."""
        if mask.ndim == 1:
            return mask[:, None]
        return mask
    return (face_to_cell_sum, vector_face_mask,)


def build_operators(ENABLE_DIFFUSION, INLET_RAMP_TIME, N_safe, Ncells, Nfaces, PSEUDO_2D, Sf, USE_OLIVEIRA, USE_PERIODIC_BCS, active_faces,
    alpha, boundary_basis, boundary_normal_basis, cell_boundary_faces, cell_volumes, coupled_boundary, d, face_areas, face_entries,
    face_physical_ids, face_second_moment, impermeable_bc, interp_weight, is_connected, jnp, k, kMAD, la, normals_oriented_unit, np, owners,
    periodic_faces, periodic_master, periodic_partner, plane_tol, pressure_dirichlet_faces, pressure_has_nullspace, pseudo_2d_faces,
    psi_dirichlet_faces, psi_neumann_faces, q_ai, q_bf, q_h, q_ids, q_internal, q_polymer, q_pressure, q_rN, q_rO, q_velocity, quadratic_factor,
    slip_faces, sp, symmetry_faces, tilted_faces, time, topological_connected, u_bc, v_bc, velocity_dirichlet_faces, velocity_neumann_faces,
    w_bc, zero_faces):
    import pyamg
    from src.cuda.cuda_backend import CudaBCSR as BCSR, cuda_jacobian


    # ===========================================================================================================================================================
    # Velocity constraints on tilted slip/symmetry faces
    # Use the local normal and two tangents instead of imposing conditions along Cartesian axes.
    # Store the difference from the componentwise fit for use in the existing operators.
    # ===========================================================================================================================================================
    # Impose slip/symmetry constraints in the local normal and tangential directions.
    def build_velocity_boundary():
        """Impose slip/symmetry constraints in the local normal and tangential directions."""
        tilted = np.asarray(tilted_faces)
        fixed_faces = np.asarray(impermeable_bc)
        cap_faces = np.asarray(pseudo_2d_faces)
        cells = np.unique(np.asarray(owners)[tilted])
        # Only cells touching tilted impermeable faces need the coupled velocity fit.
        count = len(cells)
        lookup = np.full(Ncells, -1, dtype=int)
        lookup[cells] = np.arange(count)
        inverse, lifting = (np.asarray(value[cells]) for value in q_velocity)
        samples = np.asarray(q_ai[cells])
        sample_cells = np.asarray(q_ids[cells])
        lengths = np.asarray(q_h)
        dm = np.asarray(velocity_dirichlet_faces)
        nm = np.asarray(velocity_neumann_faces)
        normal = np.asarray(normals_oriented_unit)
        areas = np.asarray(face_areas)
        old_parts = [[], [], []]
        new_parts = [[], [], []]
        columns = [[], [], []]
        row_parts = [[], [], []]

        for index, cell in enumerate(cells):
            faces = np.asarray(cell_boundary_faces[cell], dtype=int)
            groups = {}
            for slot, face in enumerate(faces):
                if PSEUDO_2D and cap_faces[face]:
                    continue
                parent = face_entries[face].get("parent", tuple(sorted(face_entries[face]["nodes"])))
                key = (parent, int(face_physical_ids[face]))
                if fixed_faces[face]:
                    key += tuple(np.round(normal[face], 12))
                groups.setdefault(key, []).append((slot, face))
            constraints, centre, values, derivatives = [], [], [], []
            for members in groups.values():
                weights = np.asarray([areas[face] for slot, face in members])
                weights /= weights.sum()
                face = members[0][1]
                value_basis = sum(w * boundary_basis[cell, slot] for w, (slot, _) in zip(weights, members))
                normal_basis = sum(w * boundary_normal_basis[cell, slot] for w, (slot, _) in zip(weights, members))
                if fixed_faces[face]:
                    n = normal[face]
                    axis = np.eye(3)[np.argmin(np.abs(n))]
                    tangent = np.cross(n, axis)
                    tangent /= np.linalg.norm(tangent)
                    directions = [(n, True), (tangent, False), (np.cross(n, tangent), False)]
                else:
                    directions = [(np.eye(3)[j], bool(dm[face, j])) for j in range(3) if dm[face, j] or nm[face, j]]
                for direction, fixed in directions:
                    basis = value_basis if fixed else normal_basis
                    constraints.append((direction[:, None] * basis).ravel())
                    centre.append(-direction if fixed else np.zeros(3))
                    boundary_values = np.zeros((len(faces), 3))
                    boundary_derivatives = np.zeros_like(boundary_values)
                    for weight, (slot, face_id) in zip(weights, members):
                        if fixed and not fixed_faces[face]:
                            boundary_values[slot] = weight * direction
                        elif not fixed:
                            boundary_derivatives[slot] = weight * lengths[cell] * direction
                    values.append(boundary_values.ravel())
                    derivatives.append(boundary_derivatives.ravel())

            # Solve the local normal/tangential constraints for all three velocity components together.
            factor = sp.block_diag([quadratic_factor[cell].T] * 3).toarray()
            constraint = np.asarray(constraints) @ factor
            scale = np.linalg.norm(constraint, axis=1)
            if np.any(scale == 0.0) or np.linalg.matrix_rank(constraint / scale[:, None]) != len(scale):
                raise ValueError(f"Cell {cell}: dependent normal/tangential velocity constraints.")
            Q, R = np.linalg.qr((constraint / scale[:, None]).T, mode="complete")
            boundary = factor @ Q[:, : len(scale)] @ la.solve_triangular(R[: len(scale)].T, np.diag(1.0 / scale), lower=True)
            free = factor @ Q[:, len(scale) :] @ Q[:, len(scale) :].T
            old_free = sp.block_diag([inverse[index, j] for j in range(3)]).toarray()
            old_values = np.zeros((27, 3 * len(faces)))
            old_derivatives = np.zeros_like(old_values)
            for j in range(3):
                old_values[9 * j : 9 * j + 9, j::3] = lifting[index, j, :, : len(faces)] * dm[faces, j]
                old_derivatives[9 * j : 9 * j + 9, j::3] = lifting[index, j, :, : len(faces)] * nm[faces, j] * lengths[cell]
            old_centre = -old_values.reshape(27, len(faces), 3).sum(axis=1)
            new_values = boundary @ np.asarray(values)
            new_derivatives = boundary @ np.asarray(derivatives)
            new_centre = boundary @ np.asarray(centre)

            neighbours = sample_cells[index]
            for kind, (new, old) in enumerate([(free, old_free), (new_values, old_values), (new_derivatives, old_derivatives)]):
                if kind == 0:

                    def interior(matrix, centre_term):
                        weights = np.einsum("avk,sk->asv", matrix.reshape(27, 3, 9), samples[index])
                        return np.concatenate((weights, (-weights.sum(axis=1) + centre_term)[:, None]), axis=1).reshape(27, -1)

                    new = interior(new, new_centre)
                    old = interior(old, old_centre)
                    ids = (3 * np.r_[neighbours, cell][:, None] + np.arange(3)).ravel()
                else:
                    ids = (3 * faces[:, None] + np.arange(3)).ravel()
                new_parts[kind].append(new.ravel())
                old_parts[kind].append(old.ravel())
                row_parts[kind].append(np.repeat(27 * index + np.arange(27), len(ids)))
                columns[kind].append(np.tile(ids, 27))

        old, change = [], []
        for kind in range(3):
            shape = (27 * count, 3 * (Ncells if kind == 0 else Nfaces))
            rows, cols = np.concatenate(row_parts[kind]), np.concatenate(columns[kind])
            before = sp.coo_matrix((np.concatenate(old_parts[kind]), (rows, cols)), shape=shape).tocsr()
            after = sp.coo_matrix((np.concatenate(new_parts[kind]), (rows, cols)), shape=shape).tocsr()
            before.eliminate_zeros()
            after.eliminate_zeros()
            old.append(before)
            change.append(after - before)

        # Place each local three-component face block into the global sparse matrix.
        def face_blocks(ids, blocks):
            rows = np.broadcast_to(3 * ids[:, None, None] + np.arange(3)[None, :, None], blocks.shape)
            cols = np.broadcast_to(3 * ids[:, None, None] + np.arange(3)[None, None, :], blocks.shape)
            return sp.coo_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(3 * Nfaces, 3 * Nfaces)).tocsr()

        def stencil(rows, source_cells, basis, size):
            valid = lookup[source_cells] >= 0
            rows, source_cells, basis = rows[valid], source_cells[valid], basis[valid]
            shape = (len(rows), 3, 9)
            row = np.broadcast_to(3 * rows[:, None, None] + np.arange(3)[None, :, None], shape)
            col = np.broadcast_to(27 * lookup[source_cells, None, None] + 9 * np.arange(3)[None, :, None] + np.arange(9)[None, None, :], shape)
            data = np.broadcast_to(basis[:, None, :], shape)
            return sp.coo_matrix((data.ravel(), (row.ravel(), col.ravel())), shape=(3 * size, 27 * count)).tocsr()

        # Select the existing componentwise face rows so their old contribution can be subtracted.
        def selected_base(key):
            rows, cols, data = [], [], []
            selected = np.flatnonzero(tilted)
            for j in range(3):
                part = velocity_operators_cpu[j][key][selected].tocoo()
                rows.append(3 * selected[part.row] + j)
                cols.append(3 * part.col + j)
                data.append(part.data)
            return sp.coo_matrix(
                (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * Nfaces, 3 * (Ncells if key == "I" else Nfaces))
            ).tocsr()

        result = dict(cells=jnp.asarray(cells))
        for name, matrices in [("coefficients", change)]:
            for suffix, matrix in zip(("", "B", "N"), matrices):
                result[name + suffix] = matrix
        for j in range(3):
            basis = np.zeros((count, 9))
            basis[:, j] = 1.0 / lengths[cells]
            derivative = stencil(cells, cells, basis, Ncells)
            for suffix, matrix in zip(("", "B", "N"), change):
                result["G" + str(j) + suffix] = derivative @ matrix

        owner = np.asarray(owners)
        neighbour = np.asarray(N_safe)
        inside = np.asarray(is_connected)
        affected = np.flatnonzero((lookup[owner] >= 0) | (inside & (lookup[neighbour] >= 0)))
        ro, rn = np.asarray(q_rO)[affected], np.asarray(q_rN)[affected]
        oo, nn = owner[affected], neighbour[affected]
        sides = []
        for side, cell, offset in [(0, oo, ro), (1, nn, rn)]:
            ell = np.column_stack(
                (offset / lengths[cell, None], 0.5 * (hessian_pair(offset, offset) + face_second_moment[affected]) / lengths[cell, None] ** 2)
            )
            if side:
                ell *= inside[affected, None]
            evaluation = stencil(affected, cell, ell, Nfaces)
            sides.append(evaluation)
            for suffix, matrix in zip(("", "B", "N"), change):
                result["E" + str(side) + suffix] = evaluation @ matrix

        selected = np.flatnonzero(tilted)
        normals = normal[selected]
        normal_projection = face_blocks(selected, normals[:, :, None] * normals[:, None, :])
        free = sp.diags((~dm).ravel().astype(float)) - normal_projection
        w = np.where(inside, np.asarray(interp_weight), 1.0)
        average = sp.diags(np.repeat(w, 3)) @ sides[0] + sp.diags(np.repeat(1.0 - w, 3)) @ sides[1]
        for suffix, matrix, key in zip(("", "B", "N"), change, ("I", "IB", "IN")):
            result["I" + suffix] = free @ average @ matrix - normal_projection @ selected_base(key)

        ww = np.where(inside[affected], np.asarray(interp_weight)[affected], 1.0)
        al, kv = np.asarray(alpha)[affected], np.asarray(k)[affected]
        lo = np.column_stack(
            (
                ww[:, None] * kv / lengths[oo, None],
                (
                    ww[:, None] * hessian_pair(kv, ro)
                    + 0.5 * al[:, None] * (hessian_pair(ro, ro) - face_second_moment[affected] * (~inside[affected])[:, None])
                )
                / lengths[oo, None] ** 2,
            )
        )
        ln = np.column_stack(
            (
                (1.0 - ww)[:, None] * kv / lengths[nn, None],
                ((1.0 - ww)[:, None] * hessian_pair(kv, rn) - 0.5 * al[:, None] * (hessian_pair(rn, rn))) / lengths[nn, None] ** 2,
            )
        )
        ln *= inside[affected, None]
        flux = stencil(affected, oo, lo, Nfaces) + stencil(affected, nn, ln, Nfaces)
        active = sp.diags((inside[:, None] | dm).ravel().astype(float)) + normal_projection
        source = sp.coo_matrix(
            (np.ones(3 * len(selected)), ((3 * selected[:, None] + np.arange(3)).ravel(), (3 * owner[selected, None] + np.arange(3)).ravel())),
            shape=(3 * Nfaces, 3 * Ncells),
        ).tocsr()
        divergence = sp.kron(sp.diags(1.0 / np.asarray(cell_volumes)) @ divergence_cpu, sp.eye(3), format="csr")
        interior_flux_rows = sp.diags(np.repeat(inside, 3).astype(float))
        normal_flux = assemble_quadratic(q_internal, impermeable_bc)["J"]
        normal_flux = sp.kron(normal_flux, sp.eye(3), format="csr")
        result["boundary_L"] = divergence @ normal_projection @ normal_flux
        result["boundary_LB"] = sp.csr_matrix((3 * Ncells, 3 * Nfaces))
        result["boundary_LN"] = sp.csr_matrix((3 * Ncells, 3 * Nfaces))
        # Apply exactly the existing coupled WLS coefficient change to K too.
        sf = np.asarray(Sf)[affected]
        ko = np.column_stack((0.5 * sf / lengths[oo, None], 0.5 * hessian_pair(sf, ro) / lengths[oo, None] ** 2)) * inside[affected, None]
        kn = np.column_stack((0.5 * sf / lengths[nn, None], 0.5 * hessian_pair(sf, rn) / lengths[nn, None] ** 2)) * inside[affected, None]
        point_flux = stencil(affected, oo, ko, Nfaces) + stencil(affected, nn, kn, Nfaces)
        for suffix, matrix in zip(("", "B", "N"), change):
            result["K" + suffix] = divergence @ point_flux @ matrix + result["boundary_L" + suffix]
        for suffix, matrix, base in zip(("", "B", "N"), change, old):
            correction = interior_flux_rows @ flux @ matrix
            if suffix == "":
                correction += normal_projection @ normal_flux
            result["L" + suffix] = divergence @ correction
        if USE_PERIODIC_BCS:
            for suffix in ("", "B", "N"):
                owner_values, neighbour_values = result["E0" + suffix], result["E1" + suffix]
                result["E0" + suffix] = periodic_rows(owner_values, neighbour_values)
                result["E1" + suffix] = periodic_rows(neighbour_values, owner_values)
                result["I" + suffix] = periodic_rows(result["I" + suffix])
        for key, matrix in result.items():
            if sp.issparse(matrix):
                matrix.eliminate_zeros()
        return result


    # ===========================================================================================================================================================
    # Hessian products and periodic sparse rows
    # Store symmetric quadratic products in the same six-component order as the Hessian.
    # ===========================================================================================================================================================
    def hessian_pair(a, b):
        """Select the stored quadratic coefficient associated with coordinate directions a,b."""
        return np.column_stack(
            (
                a[:, 0] * b[:, 0],
                a[:, 1] * b[:, 1],
                a[:, 2] * b[:, 2],
                a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0],
                a[:, 0] * b[:, 2] + a[:, 2] * b[:, 0],
                a[:, 1] * b[:, 2] + a[:, 2] * b[:, 1],
            )
        )


    # Copy the partner rows with the required periodic orientation.
    def periodic_rows(matrix, source=None, sign=1.0):
        """Copy the partner rows with the required periodic orientation."""
        source = matrix if source is None else source
        slave = np.flatnonzero(np.asarray(periodic_faces & ~periodic_master))
        width = matrix.shape[0] // Nfaces
        rows = (width * slave[:, None] + np.arange(width)).ravel()
        partners = (width * np.asarray(periodic_partner)[slave, None] + np.arange(width)).ravel()
        values = source[partners].tocoo()
        copy = sp.coo_matrix((sign * values.data, (rows[values.row], values.col)), shape=matrix.shape).tocsr()
        keep = sp.diags(np.repeat(~np.asarray(periodic_faces & ~periodic_master), width).astype(float))
        return (keep @ matrix + copy).tocsr()


    # ===========================================================================================================================================================
    # Neumann boundary contributions
    # Store how prescribed normal derivatives contribute to gradients and reconstructed face values.
    # ===========================================================================================================================================================
    # Add prescribed normal derivatives to the reconstruction operators.
    def add_neumann_lift(op, q_operator, nmask, component=0, dmask=None):
        """Add prescribed normal derivatives to the reconstruction operators."""
        qi, ql = (np.asarray(a) for a in q_operator)
        ql = ql[:, min(component, ql.shape[1] - 1)]
        bf, hc = np.asarray(q_bf), np.asarray(q_h)
        nm = np.asarray(nmask, dtype=bool)
        lift = ql * nm[bf][:, None, :] * hc[:, None, None]
        nb = bf.shape[1]
        rows = np.repeat(np.arange(Ncells), nb)
        op["GN"] = [
            sp.coo_matrix(((lift[:, j, :] / hc[:, None]).ravel(), (rows, bf.ravel())), shape=(Ncells, Nfaces)).tocsr() for j in range(3)
        ]
        o, n = np.asarray(owners), np.asarray(N_safe)
        inside = np.asarray(is_connected)
        en = []
        for side, cc, dx in [(0, o, np.asarray(q_rO)), (1, n, np.asarray(q_rN))]:
            parts = []
            for begin in range(0, Nfaces, 8000):
                sl = slice(begin, min(begin + 8000, Nfaces))
                c = cc[sl]
                r = dx[sl]
                ell = np.column_stack((r / hc[c, None], 0.5 * (hessian_pair(r, r) + face_second_moment[sl]) / hc[c, None] ** 2))
                values = np.einsum("fi,fib->fb", ell, lift[c])
                if side:
                    values *= inside[sl, None]
                a = sp.coo_matrix((values.ravel(), (np.repeat(np.arange(len(c)), nb), bf[c].ravel())), shape=(len(c), Nfaces)).tocsr()
                a.eliminate_zeros()
                parts.append(a)
            en.append(sp.vstack(parts, format="csr"))
        if USE_PERIODIC_BCS:
            en = [periodic_rows(en[0], en[1]), periodic_rows(en[1], en[0])]
        op["EN"] = en
        free = ~np.asarray(dmask, dtype=bool)
        w = np.where(inside, np.asarray(interp_weight), 1.0)
        op["IN"] = sp.diags(free * w) @ en[0] + sp.diags(free * (1 - w)) @ en[1]
        return op


    # ===========================================================================================================================================================
    # Assemble the quadratic sparse operators
    # G gives cell gradients; E gives owner/neighbour face values; I interpolates face values.
    # J gives the integrated face-normal diffusion flux.
    # A B suffix stores the prescribed boundary-value contribution; N stores the normal-derivative contribution.
    # ===========================================================================================================================================================
    # Assemble sparse gradients, face values and integrated normal diffusion fluxes.
    def assemble_quadratic(q_operator, dmask, component=0, pressure=False, gradients_only=False):
        """Exact homogeneous operator and Dirichlet lift; Neumann data here are zero."""
        qi, ql = (np.asarray(a) for a in q_operator)
        qi = qi[:, min(component, qi.shape[1] - 1)]
        ql = ql[:, min(component, ql.shape[1] - 1)]
        ids, ai, bf, hc = (np.asarray(a) for a in (q_ids, q_ai, q_bf, q_h))
        o, n = np.asarray(owners), np.asarray(N_safe)
        inside = np.asarray(is_connected)
        ro, rn = np.asarray(q_rO), np.asarray(q_rN)
        aa, kk = np.asarray(alpha), np.asarray(k)
        weight = np.asarray(interp_weight)
        dm = np.asarray(dmask, dtype=bool)
        ns, nb = ids.shape[1], bf.shape[1]
        cols = np.column_stack((ids, np.arange(Ncells)))
        t = np.einsum("cij,csj->csi", qi, ai, optimize=True)
        lift = ql * dm[bf][:, None, :]
        center = -t.sum(axis=1) - lift.sum(axis=2)
        t = np.concatenate((t, center[:, None, :]), axis=1)
        rows = np.repeat(np.arange(Ncells), ns + 1)
        grows = np.repeat(np.arange(Ncells), nb)
        grad, grad_bc = [], []
        for j in range(3):
            grad.append(sp.coo_matrix(((t[:, :, j] / hc[:, None]).ravel(), (rows, cols.ravel())), shape=(Ncells, Ncells)).tocsr())
            grad_bc.append(sp.coo_matrix(((lift[:, j, :] / hc[:, None]).ravel(), (grows, bf.ravel())), shape=(Ncells, Nfaces)).tocsr())
        if gradients_only:
            return dict(G=grad, GB=grad_bc)
        eval_parts = [[], []]
        eval_bc_parts = [[], []]
        flux_parts, flux_bc_parts = [], []
        tensor_flux_parts, tensor_flux_bc_parts = [], []
        tensor_flux = (not pressure) and (q_operator is q_polymer) and kMAD != 0.0 and bool(np.any(np.asarray(symmetry_faces)))
        # Assemble the existing quadratic point-gradient flux, unchanged, once.
        # KJ stores the interior point-gradient flux used by the polymer-viscosity coupling.
        viscosity_fit = q_operator is q_velocity
        viscosity_flux, viscosity_lift = [], []
        for begin in range(0, Nfaces, 8000):
            sl = slice(begin, min(begin + 8000, Nfaces))
            oo, nn, inn = o[sl], n[sl], inside[sl]
            m = len(oo)
            rr = np.repeat(np.arange(m), ns + 1)
            br = np.repeat(np.arange(m), nb)
            if viscosity_fit:
                sf = np.asarray(Sf)[sl]
                ko = np.column_stack((0.5 * sf / hc[oo, None], 0.5 * hessian_pair(sf, ro[sl]) / hc[oo, None] ** 2)) * inn[:, None]
                kn = np.column_stack((0.5 * sf / hc[nn, None], 0.5 * hessian_pair(sf, rn[sl]) / hc[nn, None] ** 2)) * inn[:, None]
                vo = np.einsum("fi,fsi->fs", ko, t[oo])
                vn = np.einsum("fi,fsi->fs", kn, t[nn])
                viscosity_flux.append(
                    sp.coo_matrix(
                        (np.r_[vo.ravel(), vn.ravel()], (np.r_[rr, rr], np.r_[cols[oo].ravel(), cols[nn].ravel()])), shape=(m, Ncells)
                    ).tocsr()
                )
                bo = np.einsum("fi,fib->fb", ko, lift[oo])
                bn = np.einsum("fi,fib->fb", kn, lift[nn])
                viscosity_lift.append(
                    sp.coo_matrix(
                        (np.r_[bo.ravel(), bn.ravel()], (np.r_[br, br], np.r_[bf[oo].ravel(), bf[nn].ravel()])), shape=(m, Nfaces)
                    ).tocsr()
                )
            if not pressure:
                for side, cc, dx in ((0, oo, ro[sl]), (1, nn, rn[sl])):
                    ell = np.column_stack((dx / hc[cc, None], 0.5 * (hessian_pair(dx, dx) + face_second_moment[sl]) / hc[cc, None] ** 2))
                    val = np.einsum("fi,fsi->fs", ell, t[cc])
                    val[:, -1] += 1
                    active = np.ones(m, bool) if side == 0 else inn
                    val *= active[:, None]
                    a = sp.coo_matrix((val.ravel(), (rr, cols[cc].ravel())), shape=(m, Ncells)).tocsr()
                    a.eliminate_zeros()
                    eval_parts[side].append(a)
                    val = np.einsum("fi,fib->fb", ell, lift[cc]) * active[:, None]
                    a = sp.coo_matrix((val.ravel(), (br, bf[cc].ravel())), shape=(m, Nfaces)).tocsr()
                    a.eliminate_zeros()
                    eval_bc_parts[side].append(a)
            ww = np.where(inn, 0.5 if pressure else weight[sl], 1.0)
            al, kv, xo, xn = aa[sl], kk[sl], ro[sl], rn[sl]
            lo = np.column_stack(
                (
                    ww[:, None] * kv / hc[oo, None],
                    (ww[:, None] * hessian_pair(kv, xo) + 0.5 * al[:, None] * (hessian_pair(xo, xo) - face_second_moment[sl] * (~inn)[:, None]))
                    / hc[oo, None] ** 2,
                )
            )
            ln = np.column_stack(
                (
                    (1 - ww)[:, None] * kv / hc[nn, None],
                    ((1 - ww)[:, None] * hessian_pair(kv, xn) - 0.5 * al[:, None] * (hessian_pair(xn, xn))) / hc[nn, None] ** 2,
                )
            )
            vo = np.einsum("fi,fsi->fs", lo, t[oo])
            vo[:, -1] -= al
            vn = np.einsum("fi,fsi->fs", ln, t[nn])
            vn[:, -1] += al
            if tensor_flux:
                sym = np.asarray(symmetry_faces)[sl]
                a = sp.coo_matrix(((vo * sym[:, None]).ravel(), (rr, cols[oo].ravel())), shape=(m, Ncells)).tocsr()
                a.eliminate_zeros()
                tensor_flux_parts.append(a)
                values = np.einsum("fi,fib->fb", lo, lift[oo]) * sym[:, None]
                a = sp.coo_matrix((values.ravel(), (br, bf[oo].ravel())), shape=(m, Nfaces)).tocsr()
                a.eliminate_zeros()
                tensor_flux_bc_parts.append(a)
            active = inn | dm[sl]
            vo *= active[:, None]
            vn *= (active & inn)[:, None]
            a = sp.coo_matrix(
                (np.r_[vo.ravel(), vn.ravel()], (np.r_[rr, rr], np.r_[cols[oo].ravel(), cols[nn].ravel()])), shape=(m, Ncells)
            ).tocsr()
            a.eliminate_zeros()
            flux_parts.append(a)
            bo = np.einsum("fi,fib->fb", lo, lift[oo]) * active[:, None]
            bn = np.einsum("fi,fib->fb", ln, lift[nn]) * inn[:, None]
            a = sp.coo_matrix(
                (
                    np.r_[bo.ravel(), bn.ravel(), al * dm[sl]],
                    (np.r_[br, br, np.arange(m)], np.r_[bf[oo].ravel(), bf[nn].ravel(), np.arange(begin, begin + m)]),
                ),
                shape=(m, Nfaces),
            ).tocsr()
            a.eliminate_zeros()
            flux_bc_parts.append(a)
        result = dict(G=grad, GB=grad_bc, J=sp.vstack(flux_parts, format="csr"), JB=sp.vstack(flux_bc_parts, format="csr"))
        if tensor_flux:
            result["JS"] = sp.vstack(tensor_flux_parts, format="csr")
            result["JSB"] = sp.vstack(tensor_flux_bc_parts, format="csr")
        if viscosity_fit:
            # Keep this point-gradient flux separate from the normal diffusion flux J.
            result["KJ"] = sp.vstack(viscosity_flux, format="csr")
            result["KJB"] = sp.vstack(viscosity_lift, format="csr")
        if not pressure:
            result["E"] = [sp.vstack(a, format="csr") for a in eval_parts]
            result["EB"] = [sp.vstack(a, format="csr") for a in eval_bc_parts]
            w = np.where(inside, weight, 1.0)
            result["I"] = sp.diags((~dm) * w) @ result["E"][0] + sp.diags((~dm) * (1 - w)) @ result["E"][1]
            result["IB"] = sp.diags((~dm) * w) @ result["EB"][0] + sp.diags((~dm) * (1 - w)) @ result["EB"][1] + sp.diags(dm.astype(float))
        if USE_PERIODIC_BCS:
            result["J"] = periodic_rows(result["J"], sign=-1.0)
            result["JB"] = periodic_rows(result["JB"], sign=-1.0)
            if viscosity_fit:
                result["KJ"] = periodic_rows(result["KJ"], sign=-1.0)
                result["KJB"] = periodic_rows(result["KJB"], sign=-1.0)
            if not pressure:
                eo, en = result["E"]
                bo, bn = result["EB"]
                result["E"] = [periodic_rows(eo, en), periodic_rows(en, eo)]
                result["EB"] = [periodic_rows(bo, bn), periodic_rows(bn, bo)]
                result["I"] = periodic_rows(result["I"])
                result["IB"] = periodic_rows(result["IB"])
        return result


    # ===========================================================================================================================================================
    # Cell-face incidence and velocity operators
    # The incidence matrix adds each internal flux to the owner and subtracts it from the neighbour.
    # Dividing by cell volume gives the finite-volume divergence or Laplacian.
    # ===========================================================================================================================================================
    setup_t0 = time.perf_counter()
    owner_ids, neighbour_ids = np.asarray(owners), np.asarray(N_safe)
    connected_faces = np.asarray(is_connected)
    face_numbers = np.arange(Nfaces)
    active_np = np.asarray(active_faces)
    topology_np = np.asarray(topological_connected)
    divergence_cpu = sp.coo_matrix(
        (
            np.r_[np.ones(np.count_nonzero(active_np)), -np.ones(np.count_nonzero(topology_np))],
            (np.r_[owner_ids[active_np], neighbour_ids[topology_np]], np.r_[face_numbers[active_np], face_numbers[topology_np]]),
        ),
        shape=(Ncells, Nfaces),
    ).tocsr()
    volume_matrix = sp.diags(np.asarray(cell_volumes)).tocsr()
    velocity_bc_values = jnp.stack((u_bc, v_bc, w_bc), axis=1)
    velocity_operators_cpu = []
    for component_id in range(3):
        dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:, component_id]
        matching_operator = next(
            (
                i
                for i in range(component_id)
                if np.array_equal(dirichlet_mask, np.asarray(velocity_dirichlet_faces)[:, i])
                and np.array_equal(np.asarray(velocity_neumann_faces)[:, component_id], np.asarray(velocity_neumann_faces)[:, i])
            ),
            None,
        )
        if matching_operator is not None:
            velocity_operators_cpu.append(velocity_operators_cpu[matching_operator])
        else:
            current_operator = assemble_quadratic(q_velocity, dirichlet_mask, component_id)
            add_neumann_lift(current_operator, q_velocity, np.asarray(velocity_neumann_faces)[:, component_id], component_id, dirichlet_mask)
            # Quadratic Dirichlet flux: impose boundary values through the
            # two-point term; use the existing free bulk fit for its curvature.
            # Neumann fluxes and all interior reconstruction rows are unchanged.
            # Use the free bulk curvature for the Dirichlet diffusion rows; retain the prescribed face value.
            wall_operator = assemble_quadratic(q_internal, dirichlet_mask)
            wall_rows = sp.diags((dirichlet_mask & ~np.asarray(is_connected)).astype(float))
            keep_rows = sp.eye(Nfaces, format="csr") - wall_rows
            current_operator["J"] = (keep_rows @ current_operator["J"] + wall_rows @ wall_operator["J"]).tocsr()
            current_operator["JB"] = (keep_rows @ current_operator["JB"] + wall_rows @ wall_operator["JB"]).tocsr()
            del wall_operator
            # Added/subtracted polymer viscosity uses the same physical boundary flux.
            # L and K share the same boundary flux. Their difference therefore has no unmatched boundary term.
            boundary_sum = sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags((~np.asarray(is_connected)).astype(float))
            current_operator["boundary_L"] = (boundary_sum @ current_operator["J"]).tocsr()
            current_operator["boundary_LB"] = (boundary_sum @ current_operator["JB"]).tocsr()
            current_operator["L"] = sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ current_operator["J"]
            current_operator["LB"] = sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ current_operator["JB"]
            current_operator["K"] = (
                sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ current_operator.pop("KJ") + current_operator["boundary_L"]
            ).tocsr()
            current_operator["KB"] = (
                sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ current_operator.pop("KJB") + current_operator["boundary_LB"]
            ).tocsr()
            del current_operator["J"], current_operator["JB"]
            normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0.0, np.asarray(Sf)[:, component_id])
            current_operator["C" + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ current_operator["I"]
            velocity_operators_cpu.append(current_operator)
        # C differs by Cartesian component even when the scalar WLS operator is shared.
        normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0.0, np.asarray(Sf)[:, component_id])
        velocity_operators_cpu[-1]["C" + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ velocity_operators_cpu[-1]["I"]
    velocity_boundary_cpu = build_velocity_boundary() if coupled_boundary else {}

    # ===========================================================================================================================================================
    # Mass-flux interpolation
    # Build the face interpolation used by continuity and pressure coupling.
    # Correct for face centres that are offset from the line joining cell centres.
    # ===========================================================================================================================================================
    normal_o = np.sum(np.asarray(q_rO) * np.asarray(Sf), axis=1)
    normal_n = -np.sum(np.asarray(q_rN) * np.asarray(Sf), axis=1)
    ham_face_weight = np.where(connected_faces, normal_n / np.where(connected_faces, normal_o + normal_n, 1.0), 1.0)
    mass_face_cpu = []
    mass_face_bc_cpu = []
    coefficient_face_cpu = []
    mass_gradient = assemble_quadratic(q_internal, zero_faces, gradients_only=True)
    mass_average = sp.coo_matrix(
        (np.r_[ham_face_weight, 1.0 - ham_face_weight], (np.r_[face_numbers, face_numbers], np.r_[owner_ids, neighbour_ids])),
        shape=(Nfaces, Ncells),
    ).tocsr()
    mass_skew = ham_face_weight[:, None] * np.asarray(q_rO) + (1.0 - ham_face_weight[:, None]) * np.asarray(q_rN)
    mass_normal = np.asarray(normals_oriented_unit)
    boundary_skew = np.asarray(q_rO) - mass_normal * np.sum(np.asarray(q_rO) * mass_normal, axis=1)[:, None]
    mass_skew = np.where(connected_faces[:, None], mass_skew, boundary_skew)
    mass_skew[np.linalg.norm(mass_skew, axis=1) <= plane_tol] = 0.0
    mass_correction = sp.csr_matrix((Nfaces, Ncells))
    for component_id in range(3):
        mass_correction += sp.diags(mass_skew[:, component_id]) @ mass_average @ mass_gradient["G"][component_id]
    for component_id in range(3):
        dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:, component_id]
        free_faces = sp.diags((~dirichlet_mask).astype(float))
        coefficient_average = free_faces @ mass_average
        face_average = coefficient_average + free_faces @ mass_correction
        face_bc = sp.diags(dirichlet_mask.astype(float)).tocsr()
        if USE_PERIODIC_BCS:
            coefficient_average = periodic_rows(coefficient_average)
            face_average = periodic_rows(face_average)
            face_bc = periodic_rows(face_bc)
        coefficient_face_cpu.append(coefficient_average.tocsr())
        mass_face_cpu.append(face_average.tocsr())
        mass_face_bc_cpu.append(face_bc)
        normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0.0, np.asarray(Sf)[:, component_id])
        velocity_operators_cpu[component_id]["C" + str(component_id)] = divergence_cpu @ sp.diags(normal_area) @ face_average
    del (mass_gradient, mass_average, mass_skew, mass_normal, boundary_skew, mass_correction, coefficient_average)

    # ===========================================================================================================================================================
    # Initial continuity projection
    # For an instantaneous inlet, prepare a velocity field consistent with the prescribed boundary flux.
    # This is a one-off initial projection, not a physical timestep.
    # ===========================================================================================================================================================
    initial_U_cpu = np.zeros((Ncells, 3))
    if INLET_RAMP_TIME <= 0.0 and np.any(np.asarray(velocity_bc_values) != 0.0):
        initial_volumes = np.asarray(cell_volumes)
        initial_continuity_matrices = [velocity_operators_cpu[j]["C" + str(j)] for j in range(3)]
        initial_boundary_values = np.asarray(velocity_bc_values)
        initial_boundary_flux = sum(np.asarray(Sf)[:, j] * (mass_face_bc_cpu[j] @ initial_boundary_values[:, j]) for j in range(3))
        initial_boundary_flux = np.where(np.asarray(slip_faces | symmetry_faces), 0.0, initial_boundary_flux)
        # The cell velocity flux must cancel the divergence of the prescribed boundary flux.
        initial_projection_rhs = -divergence_cpu @ initial_boundary_flux
        initial_gauss_matrices = []
        for component_id in range(3):
            initial_dirichlet_mask = np.asarray(velocity_dirichlet_faces)[:, component_id]
            initial_face_average = sp.coo_matrix(
                (
                    np.r_[np.where(~initial_dirichlet_mask, np.where(connected_faces, 0.5, 1.0), 0.0), 0.5 * connected_faces],
                    (np.r_[face_numbers, face_numbers], np.r_[owner_ids, neighbour_ids]),
                ),
                shape=(Nfaces, Ncells),
            ).tocsr()
            initial_normal_area = np.where(np.asarray(slip_faces | symmetry_faces), 0.0, np.asarray(Sf)[:, component_id])
            initial_gauss_matrices.append(divergence_cpu @ sp.diags(initial_normal_area) @ initial_face_average)
        initial_amg_matrix = sum(c @ sp.diags(1 / initial_volumes) @ c.T for c in initial_gauss_matrices).tocsr()
        initial_amg = pyamg.smoothed_aggregation_solver(
            initial_amg_matrix, symmetry="symmetric", strength=("symmetric", {"theta": 0.0}), max_coarse=100
        )
        initial_gradient = lambda x: np.column_stack([(c.T @ x) / initial_volumes for c in initial_continuity_matrices])
        initial_projection_operator = sp.linalg.LinearOperator(
            (Ncells, Ncells), matvec=lambda x: sum(c @ ((c.T @ x) / initial_volumes) for c in initial_continuity_matrices), dtype=np.float64
        )
        initial_potential, initial_solver_status = sp.linalg.cg(
            initial_projection_operator, initial_projection_rhs, M=initial_amg.aspreconditioner(), rtol=1e-11, atol=0.0, maxiter=2000
        )
        # Initialization fails explicitly if its constraint cannot be prepared.
        # No per-step residual assertion is added to the production loop.
        if np.linalg.norm(initial_projection_operator @ initial_potential - initial_projection_rhs) > 1e-8 * max(
            np.linalg.norm(initial_projection_rhs), 1e-30
        ):
            raise RuntimeError("Initial cell/face constraint projection did not converge.")
        initial_U_cpu = initial_gradient(initial_potential)
        del (
            initial_continuity_matrices,
            initial_boundary_values,
            initial_boundary_flux,
            initial_projection_rhs,
            initial_gauss_matrices,
            initial_face_average,
            initial_normal_area,
            initial_amg_matrix,
            initial_amg,
            initial_gradient,
            initial_projection_operator,
            initial_potential,
        )

    # ===========================================================================================================================================================
    # Polymer reconstruction and pressure assembly
    # The polymer fit supplies reconstructed conformation at faces and its cell gradients.
    # ===========================================================================================================================================================
    polymer_operator_cpu = assemble_quadratic(q_polymer, psi_dirichlet_faces)
    add_neumann_lift(polymer_operator_cpu, q_polymer, psi_neumann_faces, 0, psi_dirichlet_faces)
    if ENABLE_DIFFUSION:
        # Assemble the same fixed quadratic flux; keep tensor reflection as a face operation.
        diffusion_sum = sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags((~np.asarray(symmetry_faces)).astype(float))
        polymer_operator_cpu["L"] = (diffusion_sum @ polymer_operator_cpu["J"]).tocsr()
        polymer_operator_cpu["LB"] = (diffusion_sum @ polymer_operator_cpu["JB"]).tocsr()
        del diffusion_sum
    del (polymer_operator_cpu["J"], polymer_operator_cpu["JB"], polymer_operator_cpu["I"], polymer_operator_cpu["IB"])
    pressure_operator_cpu = {}
    area_vectors_cpu = np.asarray(Sf)
    owner_normal_distance = np.sum(np.asarray(q_rO) * area_vectors_cpu, axis=1)
    neighbour_normal_distance = -np.sum(np.asarray(q_rN) * area_vectors_cpu, axis=1)
    pressure_owner_weight = np.where(
        connected_faces, neighbour_normal_distance / np.where(connected_faces, owner_normal_distance + neighbour_normal_distance, 1.0), 1.0
    )
    face_o = sp.coo_matrix((np.ones(Nfaces), (face_numbers, owner_ids)), shape=(Nfaces, Ncells)).tocsr()
    face_n = sp.coo_matrix((np.ones(Nfaces), (face_numbers, neighbour_ids)), shape=(Nfaces, Ncells)).tocsr()
    pressure_average = sp.diags(pressure_owner_weight) @ face_o + sp.diags(1 - pressure_owner_weight) @ face_n
    pressure_skew = pressure_owner_weight[:, None] * np.asarray(q_rO) + (1.0 - pressure_owner_weight[:, None]) * np.asarray(q_rN)
    boundary_skew = (
        np.asarray(q_rO) - np.asarray(normals_oriented_unit) * np.sum(np.asarray(q_rO) * np.asarray(normals_oriented_unit), axis=1)[:, None]
    )
    pressure_skew = np.where(connected_faces[:, None], pressure_skew, boundary_skew)
    pressure_skew[np.linalg.norm(pressure_skew, axis=1) <= plane_tol] = 0.0
    pressure_boundary_values = sp.diags(np.asarray(pressure_dirichlet_faces, dtype=float)).tocsr()
    pressure_skew_bc = sp.csr_matrix((Nfaces, Nfaces))
    if np.any(pressure_skew):
        pressure_reconstruction = assemble_quadratic(q_pressure, pressure_dirichlet_faces, gradients_only=True)
        average_gradient = pressure_average.copy()
        for component_id in range(3):
            pressure_average += sp.diags(pressure_skew[:, component_id]) @ average_gradient @ pressure_reconstruction["G"][component_id]
            pressure_skew_bc += sp.diags(pressure_skew[:, component_id]) @ average_gradient @ pressure_reconstruction["GB"][component_id]
        del pressure_reconstruction, average_gradient
    pressure_free = sp.diags((~np.asarray(pressure_dirichlet_faces)).astype(float))
    pressure_values = pressure_free @ pressure_average
    pressure_boundary_values += pressure_free @ pressure_skew_bc
    if USE_PERIODIC_BCS:
        pressure_values = periodic_rows(pressure_values)
        pressure_boundary_values = periodic_rows(pressure_boundary_values)
    pressure_gradient_cpu = [
        (sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags(area_vectors_cpu[:, j]) @ pressure_values).tocsr() for j in range(3)
    ]
    pressure_gradient_bc_cpu = [
        (sp.diags(1 / np.asarray(cell_volumes)) @ divergence_cpu @ sp.diags(area_vectors_cpu[:, j]) @ pressure_boundary_values).tocsr()
        for j in range(3)
    ]
    # Split the pressure face flux into a centre-to-centre part and a nonorthogonal correction.
    pressure_distance_vectors = np.asarray(d)
    alpha_pressure = np.sum(area_vectors_cpu * pressure_distance_vectors, axis=1) / np.sum(
        pressure_distance_vectors * pressure_distance_vectors, axis=1
    )
    k_pressure = area_vectors_cpu - alpha_pressure[:, None] * pressure_distance_vectors
    pressure_active = connected_faces | np.asarray(pressure_dirichlet_faces)
    pressure_face_cpu = sp.diags(alpha_pressure * pressure_active) @ (sp.diags(connected_faces.astype(float)) @ face_n - face_o)
    # The normal derivative uses Ham's adjacent-cell average of the SAME gradient.
    gradient_average = sp.diags(np.where(connected_faces, 0.5, 1.0)) @ face_o + sp.diags(np.where(connected_faces, 0.5, 0.0)) @ face_n
    for component_id in range(3):
        pressure_face_cpu += sp.diags(k_pressure[:, component_id] * pressure_active) @ gradient_average @ pressure_gradient_cpu[component_id]
    if USE_PERIODIC_BCS:
        pressure_face_cpu = periodic_rows(pressure_face_cpu, sign=-1.0)
    pressure_operator_cpu["J"] = pressure_face_cpu.tocsr()
    pressure_face_bc_cpu = sp.diags(alpha_pressure * np.asarray(pressure_dirichlet_faces)).tocsr()
    for component_id in range(3):
        gradient_boundary_cpu = pressure_gradient_bc_cpu[component_id]
        pressure_face_bc_cpu += sp.diags(k_pressure[:, component_id] * pressure_active) @ gradient_average @ gradient_boundary_cpu
    if USE_PERIODIC_BCS:
        pressure_face_bc_cpu = periodic_rows(pressure_face_bc_cpu, sign=-1.0)
    del pressure_face_cpu, pressure_values, pressure_average, gradient_average, face_o, face_n
    del pressure_skew, boundary_skew, pressure_skew_bc, pressure_boundary_values, pressure_free
    # The pressure matrix is minus the divergence of the pressure face flux.
    pressure_poisson_cpu = (-divergence_cpu @ pressure_operator_cpu["J"]).tocsr()
    if pressure_has_nullspace:
        pressure_poisson_cpu = pressure_poisson_cpu + sp.coo_matrix(([1.0], ([0], [0])), shape=pressure_poisson_cpu.shape).tocsr()

    # Keep pressure gradients in difference form: large absolute pressures must not
    # cancel inside CSR products. This is the uploaded WLS formula contracted once.
    pressure_fit, pressure_lift = (np.asarray(a) for a in q_pressure)
    pressure_weights = jnp.asarray(
        np.einsum("cij,csj->csi", pressure_fit[:, 0, :3, :], np.asarray(q_ai), optimize=True) / np.asarray(q_h)[:, None, None]
    )
    pressure_boundary = jnp.asarray(
        -np.einsum("cib,cb->ci", pressure_lift[:, 0, :3, :], np.asarray(pressure_dirichlet_faces)[np.asarray(q_bf)], optimize=True)
        / np.asarray(q_h)[:, None]
    )


    # ===========================================================================================================================================================
    # Transfer sparse operators to JAX
    # Combine repeated entries and remove explicit zeros before moving each CSR matrix to the device.
    # ===========================================================================================================================================================
    # Transfer a compressed sparse matrix to JAX.
    def device_csr(a):
        """Transfer a compressed sparse matrix to JAX."""
        a = a.tocsr()
        a.sum_duplicates()
        a.sort_indices()
        a.eliminate_zeros()
        return BCSR.from_scipy_sparse(a)


    def transfer_operator(op):
        """Transfer an assembled operator dictionary to its device representation."""
        return {
            key: (tuple(device_csr(a) for a in value) if isinstance(value, list) else device_csr(value))
            for key, value in op.items()
            if key not in ("J", "JB") and not key.startswith("C")
        }


    # ===========================================================================================================================================================
    # Device copies of velocity, polymer and pressure operators
    # Reuse the same matrix object when velocity components have identical boundary conditions.
    # ===========================================================================================================================================================
    velocity_operators_gpu = []
    for component_id, current_operator in enumerate(velocity_operators_cpu):
        matching_operator = next((i for i in range(component_id) if current_operator is velocity_operators_cpu[i]), None)
        velocity_operators_gpu.append(velocity_operators_gpu[matching_operator] if matching_operator is not None else transfer_operator(current_operator))
    same_velocity_operator = all(op is velocity_operators_gpu[0] for op in velocity_operators_gpu)
    velocity_boundary = {name: device_csr(value) if sp.issparse(value) else value for name, value in velocity_boundary_cpu.items()}
    polymer_operator_gpu = transfer_operator({key: value for key, value in polymer_operator_cpu.items() if key in ("G", "GB", "GN", "E", "EB", "EN", "L", "LB", "JS", "JSB")})
    mass_face_matrices = tuple(device_csr(a) for a in mass_face_cpu)
    coefficient_face_matrices = tuple(device_csr(a) for a in coefficient_face_cpu)
    mass_face_transpose = tuple(device_csr(a.T) for a in mass_face_cpu)
    mass_face_boundary = tuple(device_csr(a) for a in mass_face_bc_cpu)
    del mass_face_cpu, mass_face_bc_cpu, coefficient_face_cpu
    pressure_face_matrix = device_csr(pressure_operator_cpu["J"])
    pressure_poisson_matrix = device_csr(pressure_poisson_cpu)
    face_divergence = device_csr(divergence_cpu)
    velocity_divergence_matrices = tuple(device_csr(velocity_operators_cpu[j]["C" + str(j)]) for j in range(3))
    pressure_gradient_matrices = tuple(device_csr(g) for g in pressure_gradient_cpu)
    pressure_gradient_boundary = tuple(device_csr(g) for g in pressure_gradient_bc_cpu)
    from scipy.sparse.linalg import lsmr, splu, LinearOperator, onenormest


    # ===========================================================================================================================================================
    # Pressure nullspace checks
    # Find pressure components that the gradient cannot determine.
    # Closed domains include an arbitrary constant pressure; the reference removes this freedom.
    # ===========================================================================================================================================================
    # Find pressure components that the discrete gradient cannot determine.
    def pressure_nullspace(gradients, volumes, closed):
        """Find pressure components that the discrete gradient cannot determine."""
        ncells = gradients[0].shape[1]
        precision = np.finfo(float).eps
        rank_precision = precision * 3 * ncells

        if not closed:
            # An invertible row combination proves full column rank. This cheap
            # test avoids a slow smallest-singular-value search on large open meshes.
            # Random directions are used ONLY for the algebraic rank test; they
            # never enter a physical operator or the timestep calculation.
            directions = np.random.default_rng(107).normal(size=(ncells, 3))
            directions /= np.linalg.norm(directions, axis=1)[:, None]
            rank_test = sum(sp.diags(directions[:, j] * np.sqrt(volumes)) @ gradients[j] for j in range(3)).tocsc()
            factor = None
            inverse = None
            try:
                factor = splu(rank_test)
                inverse = LinearOperator((ncells, ncells), matvec=factor.solve, rmatvec=lambda q: factor.solve(q, "T"), dtype=float)
                condition = sp.linalg.norm(rank_test, 1) * onenormest(inverse)
                if 1.0 / condition > rank_precision:
                    return np.zeros((ncells, 0))
            except RuntimeError:
                pass
            del factor, inverse, rank_test, directions

        gradient = sp.vstack(gradients, format="csr")
        gradient_bound = np.sqrt(np.max(np.asarray(abs(gradient).sum(axis=0))) * np.max(np.asarray(abs(gradient).sum(axis=1))))
        rank_tolerance = rank_precision * gradient_bound

        # A zero-start minimum-norm least-squares solve gives G^+ G times each
        # trial vector. Subtracting it leaves only the pressure nullspace.
        # Several independent trials recover repeated modes reliably; no geometric
        # checkerboard shape is assumed. All iterations happen once at setup.
        count = min(6, ncells)
        rng = np.random.default_rng(107)
        while True:
            vectors = []
            for _ in range(count):
                vector = rng.normal(size=ncells)
                for _ in range(2):
                    correction = lsmr(
                        gradient, gradient @ vector, atol=rank_precision, btol=rank_precision, conlim=1.0 / rank_precision, maxiter=10000
                    )[0]
                    vector = vector - correction
                vectors.append(vector)
            modes, singular_values, _ = np.linalg.svd(np.column_stack(vectors), full_matrices=False)
            keep = singular_values > np.sqrt(rank_precision) * max(1.0, singular_values[0])
            modes = modes[:, keep]
            if modes.shape[1] < count:
                break
            if count == ncells:
                raise ValueError("Pressure gradient is rank deficient across the mesh.")
            count = min(2 * count, ncells)
        if modes.shape[1] == 0:
            if closed:
                raise RuntimeError("Pressure rank calculation missed the constant-pressure nullspace.")
            return np.zeros((ncells, 0))
        if np.max(np.linalg.norm(gradient @ modes, axis=0)) > rank_tolerance:
            raise RuntimeError("Pressure nullspace calculation did not reach numerical-rank precision.")
        return modes


    # ===========================================================================================================================================================
    # Pressure reference and continuity compatibility
    # Build the reference rows and the left nullspace used to check solvability.
    # ===========================================================================================================================================================
    # Build compatible pressure reference and solvability constraints.
    def build_pressure_reference(gradients, poisson, volumes, closed, divergence=None, return_left=False):
        """Build compatible pressure reference and solvability constraints."""
        modes = pressure_nullspace(gradients, volumes, closed)
        left = modes if divergence is None else pressure_nullspace([-sp.diags(1 / volumes) @ c.T for c in divergence], volumes, closed)
        if modes.shape[1] != left.shape[1]:
            raise ValueError("Pressure gradient and continuity have incompatible nullity.")
        rows = (poisson.T @ left).T
        rows = np.linalg.solve(rows @ modes, rows) if modes.shape[1] else rows
        result = (modes, rows)
        return result + (left,) if return_left else result


    if USE_OLIVEIRA:
        pressure_modes_cpu = np.ones((Ncells, 1)) / np.sqrt(Ncells) if pressure_has_nullspace else np.zeros((Ncells, 0))
        pressure_rows_cpu = pressure_modes_cpu.T
        pressure_left_cpu = pressure_modes_cpu.copy()
    else:
        pressure_modes_cpu, pressure_rows_cpu, pressure_left_cpu = build_pressure_reference(
            pressure_gradient_cpu,
            pressure_poisson_cpu,
            np.asarray(cell_volumes),
            pressure_has_nullspace,
            divergence=[velocity_operators_cpu[j]["C" + str(j)] for j in range(3)],
            return_left=True,
        )
    pressure_left_modes = jnp.asarray(pressure_left_cpu)
    pressure_modes = jnp.asarray(pressure_modes_cpu)
    pressure_gauge_rows = jnp.asarray(pressure_rows_cpu)
    print("Pressure nullspace constraints:", pressure_modes_cpu.shape[1], flush=True)
    del pressure_modes_cpu, pressure_rows_cpu, pressure_left_cpu
    # The existing prescribed pressure and correction boundary values are zero.

    divergence_transpose = device_csr(divergence_cpu.T)
    interpolation_transposes = []
    for component_id in range(3):
        matching_operator = next((i for i in range(component_id) if velocity_operators_cpu[component_id] is velocity_operators_cpu[i]), None)
        interpolation_transposes.append(
            interpolation_transposes[matching_operator]
            if matching_operator is not None
            else device_csr(velocity_operators_cpu[component_id]["I"].T)
        )
    interpolation_transpose = tuple(interpolation_transposes)
    del interpolation_transposes
    return (BCSR, coefficient_face_matrices, cuda_jacobian, current_operator, device_csr, divergence_cpu, divergence_transpose, face_divergence,
            initial_U_cpu, interpolation_transpose, mass_face_boundary, mass_face_matrices, mass_face_transpose, neighbour_ids, owner_ids,
            polymer_operator_cpu, polymer_operator_gpu, pressure_boundary, pressure_face_bc_cpu, pressure_face_matrix, pressure_gauge_rows,
            pressure_gradient_bc_cpu, pressure_gradient_boundary, pressure_gradient_cpu, pressure_gradient_matrices, pressure_left_modes,
            pressure_modes, pressure_operator_cpu, pressure_poisson_cpu, pressure_poisson_matrix, pressure_weights, pyamg,
            same_velocity_operator, setup_t0, topology_np, velocity_bc_values, velocity_boundary, velocity_boundary_cpu,
            velocity_divergence_matrices, velocity_operators_cpu, velocity_operators_gpu, volume_matrix,)


def build_operator_data(A_bc, A_inv_psi, A_inv_velocity, N_safe, Re, Sf, active_faces, alpha, amg_prolongation, amg_restriction, cell_centroids,
    cell_face_sign, cell_faces, cell_pressure_amg, cell_volumes, coefficient_face_matrices, device_csr, divergence_transpose, face_areas,
    face_centroids, face_covariance, face_divergence, impermeable_bc, inlet_faces, inlet_profile, interp_weight, interpolation_transpose,
    is_connected, jax, jnp, k, lid_faces, lid_profile, limiter_volumes, mass_face_boundary, mass_face_matrices, mass_face_transpose,
    normals_oriented_unit, np, owners, p_bc, parameters, periodic_faces, polymer_operator_gpu, pressure_boundary, pressure_coarse_inverse,
    pressure_dirichlet_faces, pressure_face_bc_cpu, pressure_face_matrix, pressure_gauge_rows, pressure_gradient_boundary,
    pressure_gradient_matrices, pressure_left_modes, pressure_level_damping, pressure_level_diagonals, pressure_levels_gpu, pressure_modes,
    pressure_poisson_matrix, pressure_weights, pseudo_2d_faces, psi_bc, psi_dirichlet_faces, psi_neumann_faces, q_ai, q_bf, q_h, q_ids,
    q_internal, q_polymer, q_pressure, q_rN, q_rO, q_velocity, slip_faces, symmetry_faces, tensor_symmetry_odd, u_bc, v_bc, velocity_bc_values,
    velocity_boundary, velocity_dirichlet_faces, velocity_divergence_matrices, velocity_neumann_faces, velocity_operators_gpu,
    viscous_hierarchies, w_bc, xN):
    from functools import wraps


    def mesh_jit(function):
        # Create the compiled function here; each call then supplies the mesh data explicitly.
        """Compile a numerical kernel while passing mesh arrays as explicit inputs.

    Calls may omit mesh_data to use the assembled operators. Keeping arrays
    as arguments avoids capturing the entire mesh as compilation constants.
    This wrapper does not change the discretisation or perform a mesh solve.
    """
        compiled = jax.jit(function)

        @wraps(function)
        def call(*args, **kwargs):
            if kwargs.get("mesh_data") is None:
                kwargs["mesh_data"] = operators
            return compiled(*args, **kwargs)

        return call


    row_scale = cell_volumes ** (-2.0 / 3.0)
    # Collect the arrays and matrices used by the solver functions. The dictionary is passed as mesh_data.
    operators = {
        "N_safe": N_safe,
        "Sf": Sf,
        "pressure_poisson_matrix": pressure_poisson_matrix,
        "velocity_bc_values": velocity_bc_values,
        "velocity_divergence_matrices": velocity_divergence_matrices,
        "face_divergence": face_divergence,
        "pressure_face_matrix": pressure_face_matrix,
        "amg_prolongation": amg_prolongation,
        "amg_restriction": amg_restriction,
        "viscous_hierarchies": viscous_hierarchies,
        "pressure_coarse_inverse": pressure_coarse_inverse,
        "pressure_level_damping": pressure_level_damping,
        "pressure_level_diagonals": pressure_level_diagonals,
        "pressure_levels_gpu": pressure_levels_gpu,
        "polymer_operator_gpu": polymer_operator_gpu,
        "pressure_boundary": pressure_boundary,
        "pressure_weights": pressure_weights,
        "row_scale": row_scale,
        "velocity_operators_gpu": velocity_operators_gpu,
        "alpha": alpha,
        "cell_volumes": cell_volumes,
        "interp_weight": interp_weight,
        "is_connected": is_connected,
        "k": k,
        "owners": owners,
        "pressure_dirichlet_faces": pressure_dirichlet_faces,
        "q_ids": q_ids,
        "q_rN": q_rN,
        "q_rO": q_rO,
        "slip_faces": slip_faces,
        "symmetry_faces": symmetry_faces,
    }
    operators["parameters"] = parameters
    operators["reference_Re"] = Re
    operators.update(
        A_inv_velocity=A_inv_velocity,
        A_inv_psi=A_inv_psi,
        velocity_dirichlet_faces=velocity_dirichlet_faces,
        velocity_neumann_faces=velocity_neumann_faces,
        psi_dirichlet_faces=psi_dirichlet_faces,
        psi_neumann_faces=psi_neumann_faces,
        inlet_faces=inlet_faces,
        u_bc=u_bc,
        v_bc=v_bc,
        w_bc=w_bc,
        cell_face_sign=cell_face_sign,
        cell_faces=cell_faces,
    )
    operators.update(periodic_faces=periodic_faces, active_faces=active_faces)
    operators.update(pseudo_2d_faces=pseudo_2d_faces, limiter_volumes=limiter_volumes)
    operators.update(
        pressure_gradient_matrices=pressure_gradient_matrices,
        pressure_gradient_boundary=pressure_gradient_boundary,
        divergence_transpose=divergence_transpose,
        interpolation_transpose=interpolation_transpose,
        cell_pressure_amg=cell_pressure_amg,
        mass_face_matrices=mass_face_matrices,
        mass_face_transpose=mass_face_transpose,
        mass_face_boundary=mass_face_boundary,
        coefficient_face_matrices=coefficient_face_matrices,
    )
    operators.update(pressure_modes=pressure_modes, pressure_gauge_rows=pressure_gauge_rows)
    operators.update(
        psi_bc=psi_bc,
        A_bc=A_bc,
        velocity_boundary=velocity_boundary,
        normals_oriented_unit=normals_oriented_unit,
        symmetry_rows=jnp.asarray(np.flatnonzero(np.asarray(symmetry_faces))),
        symmetry_normals=normals_oriented_unit[symmetry_faces],
    )
    operators.update(inlet_profile=inlet_profile, tensor_symmetry_odd=tensor_symmetry_odd)

    operators.update(pressure_left_modes=pressure_left_modes)
    operators.update(
        face_covariance=jnp.asarray(face_covariance),
        q_internal=q_internal,
        q_velocity=q_velocity,
        q_polymer=q_polymer,
        cell_centroids=cell_centroids,
        face_centroids=face_centroids,
        xN=xN,
        normals_oriented_unit=normals_oriented_unit,
        face_areas=face_areas,
        impermeable_bc=impermeable_bc,
    )
    operators.update(
        p_bc=p_bc, pressure_face_boundary=device_csr(pressure_face_bc_cpu), q_pressure=q_pressure, q_ai=q_ai, q_ids=q_ids, q_bf=q_bf, q_h=q_h
    )
    operators.update(lid_faces=lid_faces, lid_profile=lid_profile)
    return (mesh_jit, operators,)


def build_runtime_operators(Ncells, Nfaces, STOKES_FLOW, coupled_boundary, jnp, mesh_jit):
    # ===========================================================================================================================================================
    # Apply the stored boundary contributions
    # These helpers add the coupled normal/tangential constraints where required.
    # ===========================================================================================================================================================
    def velocity_boundary_value(U, Ubc, name, neumann_bc=None, *, mesh_data=None):
        """Evaluate the stored boundary contribution for a velocity operator."""
        matrices = mesh_data["velocity_boundary"]
        value = matrices[name] @ U.ravel() + matrices[name + "B"] @ Ubc.ravel()
        if neumann_bc is not None:
            value = value + matrices[name + "N"] @ neumann_bc.ravel()
        return value

    def velocity_face_values(U, Ubc, side, neumann_bc=None, *, mesh_data=None):
        """Reconstruct velocity on the requested side of a face, including boundary data."""
        value = jnp.stack(
            [
                mesh_data["velocity_operators_gpu"][j]["E"][side] @ U[:, j]
                + mesh_data["velocity_operators_gpu"][j]["EB"][side] @ Ubc[:, j]
                + (0.0 if neumann_bc is None else mesh_data["velocity_operators_gpu"][j]["EN"][side] @ neumann_bc[:, j])
                for j in range(3)
            ],
            axis=1,
        )
        if coupled_boundary:
            value = value + velocity_boundary_value(U, Ubc, "E" + str(side), neumann_bc, mesh_data=mesh_data).reshape(Nfaces, 3)
        return value

    @mesh_jit
    def tensor_boundary(value, *, mesh_data=None):
        """Apply the existing coupled boundary transformation to tensor components."""
        rows = mesh_data["symmetry_rows"]
        normal = mesh_data["symmetry_normals"]
        matrix = value[rows].reshape(-1, 3, 3)
        reflection = jnp.eye(3) - 2.0 * normal[:, :, None] * normal[:, None, :]
        reflected = reflection @ matrix @ reflection
        return value.at[rows].set((0.5 * (matrix + reflected)).reshape(-1, 9), indices_are_sorted=True, unique_indices=True)

    @mesh_jit
    def face_solve(value, diagonal_scale, identity_scale, *, mesh_data=None):
        """Invert the scaled local face momentum blocks, enforcing slip/symmetry constraints."""
        scale = mesh_data["reference_Re"] / mesh_data["parameters"][2]
        if not coupled_boundary:
            diagonal = identity_scale + diagonal_scale * (scale * mesh_data["faceDiagonal"])
            if STOKES_FLOW:
                diagonal = jnp.where(mesh_data["velocity_dirichlet_faces"], 1.0, diagonal)
            return value / diagonal
        rows = mesh_data["blockFaces"]
        diagonal = identity_scale + diagonal_scale * (scale * mesh_data["faceDiagonal"])
        diagonal = jnp.where(mesh_data["velocity_dirichlet_faces"], 1.0, diagonal)
        diagonal = diagonal.at[rows].set(1.0, indices_are_sorted=True, unique_indices=True)
        result = value / diagonal
        matrix = identity_scale * jnp.eye(3) + diagonal_scale * (scale * mesh_data["faceBlock"])[rows]
        normal = mesh_data["normals_oriented_unit"][rows]
        fixed = (mesh_data["slip_faces"] | mesh_data["symmetry_faces"])[rows]
        normal_part = normal[:, :, None] * normal[:, None, :]
        tangent = jnp.eye(3) - normal_part
        constrained = tangent @ matrix @ tangent + normal_part
        right_hand_side = jnp.einsum("fij,fj->fi", tangent, value[rows])
        matrix = jnp.where(fixed[:, None, None], constrained, matrix)
        right_hand_side = jnp.where(fixed[:, None], right_hand_side, value[rows])
        answer = jnp.linalg.solve(matrix, right_hand_side[..., None])[..., 0]
        return result.at[rows].set(answer, indices_are_sorted=True, unique_indices=True)

    @mesh_jit
    def face_drag(W, *, mesh_data=None):
        """Apply the Reynolds-scaled local face momentum drag matrix to face velocity W."""
        scale = mesh_data["reference_Re"] / mesh_data["parameters"][2]
        if coupled_boundary:
            return jnp.einsum("fij,fj->fi", (scale * mesh_data["faceBlock"]), W)
        return (scale * mesh_data["faceDiagonal"]) * W

    # ===========================================================================================================================================================
    # Momentum-pressure vectors
    # Pack velocity and pressure for the coupled linear solve, then unpack the result.
    # ===========================================================================================================================================================
    def pack_state(v, p):
        """Flatten a three-component cell field, then append pressure for the coupled solve.
    This is a Krylov vector, not the full transient state tuple.
    """
        return jnp.concatenate((v.reshape(-1), p))

    def unpack_state(x):
        """Recover the three-component cell field and pressure from a coupled Krylov vector."""
        return (x[: 3 * Ncells].reshape(Ncells, 3), x[3 * Ncells :])

    # Remove the undetermined pressure components.
    @mesh_jit
    def normalise_pressure(p, *, mesh_data=None):
        """Remove the undetermined pressure components."""
        return p - mesh_data["pressure_modes"] @ (mesh_data["pressure_gauge_rows"] @ p)

    # Apply the assembled pressure gradient and prescribed boundary contribution.
    @mesh_jit
    def pressure_gradient(p, p_face_bc=None, *, mesh_data=None):
        """Apply the assembled pressure gradient and prescribed boundary contribution."""
        result = jnp.stack([g @ p for g in mesh_data["pressure_gradient_matrices"]], axis=1)
        if p_face_bc is not None:
            boundary = jnp.where(mesh_data["pressure_dirichlet_faces"], p_face_bc, 0.0)
            result = result + jnp.stack([g @ boundary for g in mesh_data["pressure_gradient_boundary"]], axis=1)
        return result

    # Reconstruct the linear part of the conservative velocity flux.
    @mesh_jit
    def velocity_flux_linear(U, *, mesh_data=None):
        """Reconstruct the linear part of the conservative velocity flux."""
        uf = jnp.stack([mesh_data["mass_face_matrices"][j] @ U[:, j] for j in range(3)], axis=1)
        return jnp.where(mesh_data["slip_faces"] | mesh_data["symmetry_faces"], 0.0, jnp.sum(uf * mesh_data["Sf"], axis=1))

    # Apply the continuity divergence to the reconstructed velocity flux.
    @mesh_jit
    def divergence_velocity_flux(U, *, mesh_data=None):
        """Apply the continuity divergence to the reconstructed velocity flux."""
        velocity_divergence_matrices = mesh_data["velocity_divergence_matrices"]
        return sum((velocity_divergence_matrices[j] @ U[:, j] for j in range(3)))
    return (divergence_velocity_flux, face_drag, face_solve, normalise_pressure, pack_state, pressure_gradient, tensor_boundary, unpack_state,
            velocity_boundary_value, velocity_face_values, velocity_flux_linear,)


def build_steady_flux_operators(coupled_boundary, device_csr, np, sp, steady_csr):
    # Build the steady face-flux operators for coupled velocity boundaries.
    def build_coupled_steady_flux(mesh):
        """Build the steady face-flux operators for coupled velocity boundaries."""
        cell_count = len(mesh["cell_volumes"])
        face_count = len(mesh["owners"])
        sf = np.asarray(mesh["Sf"])
        free = ~np.all(np.asarray(mesh["velocity_dirichlet_faces"]), axis=1)
        active = free & ~np.asarray(mesh["slip_faces"] | mesh["symmetry_faces"])
        face_block = np.asarray(mesh["faceBlock"])
        safe = np.where(active[:, None, None], face_block, np.eye(3))
        weight = np.linalg.solve(safe.transpose(0, 2, 1), sf[..., None])[..., 0]
        weight *= active[:, None]
        owner = np.asarray(mesh["owners"])
        neighbour = np.asarray(mesh["N_safe"])
        inside = np.asarray(mesh["is_connected"])
        rows = np.arange(face_count)
        average = sp.coo_matrix(
            (np.r_[np.where(inside, 0.5, 1.0), np.where(inside, 0.5, 0.0)], (np.r_[rows, rows], np.r_[owner, neighbour])),
            shape=(face_count, cell_count),
        ).tocsr()
        G = [steady_csr(a) for a in mesh["pressure_gradient_matrices"]]
        faceG = [average @ g for g in G]
        normal = sum(sp.diags(sf[:, j]) @ faceG[j] for j in range(3))
        d = np.where(inside[:, None], np.asarray(mesh["q_rO"]) - np.asarray(mesh["q_rN"]), np.asarray(mesh["q_rO"]))
        pressure = [
            faceG[j] + sp.diags(d[:, j] / np.sum(sf * d, axis=1)) @ (steady_csr(mesh["pressure_face_matrix"]) - normal) for j in range(3)
        ]
        velocity = [sp.diags(active * sf[:, j]) @ steady_csr(mesh["mass_face_matrices"][j]) for j in range(3)]
        pflux = sp.csr_matrix((face_count, cell_count))
        for i in range(3):
            I = steady_csr(mesh["mass_face_matrices"][i])
            weighted = sp.diags(weight[:, i]) @ I
            pflux += weighted @ G[i] - sp.diags(weight[:, i]) @ pressure[i]
        D = steady_csr(mesh["face_divergence"])
        return dict(
            steadyVelocityFlux=tuple(device_csr(a.tocsr()) for a in velocity),
            steadyPressureFlux=device_csr(pflux.tocsr()),
            steadyVelocityDivergence=tuple(device_csr((D @ a).tocsr()) for a in velocity),
            steadyPressureDivergence=device_csr((D @ pflux).tocsr()),
        )

    # Assemble the steady Oliveira velocity and pressure flux contributions.
    def buildSteadyFlux(mesh):
        """Assemble the steady Oliveira velocity and pressure flux contributions."""
        if coupled_boundary:
            return build_coupled_steady_flux(mesh)

        def matrix(a):
            return sp.csr_matrix((np.asarray(a.data), np.asarray(a.indices), np.asarray(a.indptr)), shape=a.shape)

        cell_count = len(mesh["cell_volumes"])
        face_count = len(mesh["owners"])
        owner = np.asarray(mesh["owners"])
        neighbour = np.asarray(mesh["N_safe"])
        inside = np.asarray(mesh["is_connected"])
        rows = np.arange(face_count)
        average = sp.coo_matrix(
            (np.r_[np.where(inside, 0.5, 1.0), np.where(inside, 0.5, 0.0)], (np.r_[rows, rows], np.r_[owner, neighbour])),
            shape=(face_count, cell_count),
        ).tocsr()
        G = [matrix(a) for a in mesh["pressure_gradient_matrices"]]
        faceG = [average @ g for g in G]
        sf = np.asarray(mesh["Sf"])
        normal = sum(sp.diags(sf[:, j]) @ faceG[j] for j in range(3))
        d = np.where(inside[:, None], np.asarray(mesh["q_rO"]) - np.asarray(mesh["q_rN"]), np.asarray(mesh["q_rO"]))
        pressure = [faceG[j] + sp.diags(d[:, j] / np.sum(sf * d, axis=1)) @ (matrix(mesh["pressure_face_matrix"]) - normal) for j in range(3)]
        diagonal = np.asarray(mesh["momentumDiagonal"])
        faceDiagonal = np.asarray(mesh["faceDiagonal"])
        free = ~np.asarray(mesh["velocity_dirichlet_faces"])
        active = ~np.asarray(mesh["slip_faces"] | mesh["symmetry_faces"])
        if np.any((faceDiagonal <= 0) & free & active[:, None]):
            raise ValueError("Steady Oliveira closure requires positive free-face momentum diagonals.")
        velocity = []
        pflux = sp.csr_matrix((face_count, cell_count))
        for j in range(3):
            I = matrix(mesh["mass_face_matrices"][j])
            weight = active * free[:, j] * sf[:, j] / np.where(faceDiagonal[:, j] > 0, faceDiagonal[:, j], 1.0)
            velocity.append(sp.diags(active * free[:, j] * sf[:, j]) @ I)
            pflux = pflux + sp.diags(weight) @ (I @ G[j] - pressure[j])
        D = matrix(mesh["face_divergence"])
        return dict(
            steadyVelocityFlux=tuple(device_csr(a.tocsr()) for a in velocity),
            steadyPressureFlux=device_csr(pflux.tocsr()),
            steadyVelocityDivergence=tuple(device_csr((D @ a).tocsr()) for a in velocity),
            steadyPressureDivergence=device_csr((D @ pflux).tocsr()),
        )
    return (buildSteadyFlux, build_coupled_steady_flux,)
