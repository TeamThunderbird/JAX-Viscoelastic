# Numerical functions and setup moved from the supplied solver.

def build_wls(N_safe, Ncells, PSEUDO_2D, Sf, USE_PERIODIC_BCS, alpha, cell_centroids, cell_volumes, d, face_areas, face_centroids, face_entries,
    face_physical_ids, face_second_moment, is_connected, is_internal, jnp, k, la, neighbours, normals_oriented_unit, np, outlet_faces, owners,
    periodic_shift, periodic_t, pressure_dirichlet_faces, pressure_neumann_faces, pseudo_2d_faces, psi_dirichlet_faces, psi_neumann_faces,
    tau_dirichlet_faces, tau_neumann_faces, velocity_dirichlet_faces, velocity_neumann_faces, weight, xN):
    face_data = (owners, N_safe, d, weight, is_internal, outlet_faces, normals_oriented_unit)
    face_ids = jnp.arange(len(owners))

    dummy = jnp.zeros(Ncells)

    gradient_face_data = (owners, neighbours, N_safe, d, weight, is_internal)

    div_face_data = (owners, neighbours, N_safe, is_internal)

    lap_face_data = (owners, neighbours, N_safe, is_internal, alpha, k)

    boundary_mask = (~is_connected).astype(jnp.float64)

    # ===========================================================================================================================================================
    # Linear WLS gradients
    # Build the small geometry matrices once for each set of boundary conditions.
    # Dirichlet rows use boundary values; Neumann rows use normal derivatives.
    # ===========================================================================================================================================================

    A_inv_pressure = None
    A_inv_velocity = None
    zero_faces = jnp.zeros_like(is_internal)
    A_inv_internal = None
    A_inv_psi = None
    A_inv_tau = None

    # ===========================================================================================================================================================
    # ============================================================
    # QUADRATIC WLS GEOMETRY — PRECOMPUTED ONCE
    # ============================================================

    cell_positions_cpu = np.asarray(cell_centroids)
    face_positions_cpu = np.asarray(face_centroids)
    face_vectors_cpu = np.asarray(Sf)
    owner_cells_cpu = np.asarray(owners, dtype=np.int32)
    neighbour_cells_cpu = np.asarray(N_safe, dtype=np.int32)
    connected_faces = np.asarray(is_connected, dtype=bool)
    velocity_dirichlet_mask = np.asarray(velocity_dirichlet_faces, dtype=bool)
    velocity_neumann_mask = np.asarray(velocity_neumann_faces, dtype=bool)

    cell_count = len(cell_positions_cpu)
    face_count = len(face_positions_cpu)
    cell_lengths = np.cbrt(np.asarray(cell_volumes))
    face_normals_cpu = face_vectors_cpu / np.maximum(np.linalg.norm(face_vectors_cpu, axis=1, keepdims=True), 1e-30)


    # ===========================================================================================================================================================
    # Quadratic basis
    # The nine entries represent x, y, z, xx, yy, zz, xy, xz and yz.
    # Distances are scaled by the cell length to improve conditioning.
    # ===========================================================================================================================================================
    # Polynomial basis in cell-scaled coordinates.
    def quadratic_basis(r):
        """Polynomial basis in cell-scaled coordinates."""
        x, y, z = r.T
        return np.column_stack((x, y, z, 0.5 * x * x, 0.5 * y * y, 0.5 * z * z, x * y, x * z, y * z))


    # Normal derivative of the scaled polynomial basis.
    def quadratic_normal_derivative(r, n):
        """Normal derivative of the scaled polynomial basis."""
        x, y, z = r.T
        nx, ny, nz = n.T
        return np.column_stack((nx, ny, nz, x * nx, y * ny, z * nz, y * nx + x * ny, z * nx + x * nz, z * ny + y * nz))


    cell_neighbours = [set() for _ in range(cell_count)]
    cell_boundary_faces = [[] for _ in range(cell_count)]
    period_vector = np.asarray(periodic_shift, dtype=float) if USE_PERIODIC_BCS else np.zeros(3)
    period_length2 = float(period_vector @ period_vector)
    for f in range(face_count):
        o = int(owner_cells_cpu[f])
        if connected_faces[f]:
            n = int(neighbour_cells_cpu[f])
            shift = np.asarray(periodic_t)[f] if USE_PERIODIC_BCS else np.zeros(3)
            winding = int(np.rint(shift @ period_vector / period_length2)) if period_length2 > 0.0 else 0
            cell_neighbours[o].add((n, winding))
            cell_neighbours[n].add((o, -winding))
        else:
            cell_boundary_faces[o].append(f)
    quad_basis = np.array([0, 1, 3, 4, 6] if PSEUDO_2D else range(9))
    quad_components = set()


    # ===========================================================================================================================================================
    # Quadratic stencil checks
    # Check that the neighbouring cell positions can determine the required coefficients.
    # Pseudo-2D only needs x, y, xx, yy and xy.
    # ===========================================================================================================================================================
    # Check that the stencil determines every required polynomial coefficient.
    def quadratic_stencil_rank(c, images):
        """Check that the stencil determines every required polynomial coefficient."""
        if len(images) < len(quad_basis):
            return False
        ordered = sorted(images)
        position = np.asarray([cell_positions_cpu[n] + k * period_vector for n, k in ordered])
        r = (position - cell_positions_cpu[c]) / cell_lengths[c]
        basis = quadratic_basis(r)
        weight = 1.0 / np.maximum(np.linalg.norm(r, axis=1), 1e-10)
        a = basis[:, quad_basis] * weight[:, None]
        scale = np.linalg.norm(a, axis=0)
        if not np.all(np.isfinite(scale) & (scale > 0.0)):
            return False
        # A roundoff-only monomial must not become an apparent independent column
        # merely because it is normalized. Account for subtraction in each axis,
        # polynomial evaluation and the distance weight, using working precision.
        precision = np.finfo(float).eps
        delta = (
            precision
            * (np.asarray([np.abs(cell_positions_cpu[n]) + np.abs(k * period_vector) for n, k in ordered]) + np.abs(cell_positions_cpu[c]))
            / cell_lengths[c]
        )
        basis_error = quadratic_normal_derivative(np.abs(r), delta) + quadratic_basis(delta)
        error = (
            basis_error * weight[:, None]
            + np.abs(basis) * weight[:, None] ** 2 * np.linalg.norm(delta, axis=1)[:, None]
            + precision * np.abs(basis * weight[:, None])
        )[:, quad_basis]
        if np.any(scale <= max(a.shape) * np.linalg.norm(error, axis=0)):
            return False
        singular = np.linalg.svd(a / scale, compute_uv=False)
        tolerance = max(a.shape) * (precision * singular[0] + np.linalg.norm(error / scale))
        return singular[-1] > tolerance


    # ===========================================================================================================================================================
    # Check the connected mesh region
    # If a local stencil is too small, check that the wider region can support a quadratic fit.
    # ===========================================================================================================================================================
    # Check the wider connected region before expanding an insufficient stencil.
    def check_quadratic_component(c):
        # Diagnose a genuinely unidentifiable cell-centre basis before an expensive
        # expansion across a thin/undersized component. No coefficients are dropped.
        """Check the wider connected region before expanding an insufficient stencil."""
        if c in quad_components:
            return
        import math

        phase = {c: 0}
        queue = [c]
        period = 0
        for o in queue:
            for n, k in cell_neighbours[o]:
                target = phase[o] + k
                if n not in phase:
                    phase[n] = target
                    queue.append(n)
                else:
                    period = math.gcd(period, abs(target - phase[n]))
        samples = []
        for k in ((-period, 0, period) if period else (0,)):
            samples.append(np.asarray([cell_positions_cpu[n] + (phase[n] + k) * period_vector for n in queue]))
        sample = np.vstack(samples)
        centre = np.mean(sample, axis=0)
        scale = np.ptp(sample, axis=0)
        scale = np.where(scale > 0.0, scale, 1.0)
        R = np.empty((0, len(quad_basis) + 1))
        for begin in range(0, len(sample), 8000):
            r = (sample[begin : begin + 8000] - centre) / scale
            design = np.column_stack((np.ones(len(r)), quadratic_basis(r)[:, quad_basis]))
            R = np.linalg.qr(np.vstack((R, design)), mode="r")
        column = np.linalg.norm(R, axis=0)
        singular = np.linalg.svd(R / np.where(column > 0.0, column, 1.0), compute_uv=False)
        rank = int(np.count_nonzero(singular > np.finfo(float).eps * max(len(sample), R.shape[1]) * singular[0]))
        if rank < len(quad_basis) + 1:
            dimension = "in-plane" if PSEUDO_2D else "3-D"
            raise ValueError(
                f"Cell {c}: connected cell-centre samples cannot determine the {dimension} quadratic basis (rank {rank}, need {len(quad_basis)+1}). Check dimensionality and the number of independent cell-centre planes; no pseudoinverse or lower-order fallback is applied."
            )
        quad_components.update(queue)


    # ===========================================================================================================================================================
    # Build the quadratic stencils
    # Start with two rings of neighbours and expand only where the fit needs more points.
    # Periodic neighbours include their translated positions.
    # ===========================================================================================================================================================
    stencils = []
    stencil_offsets = [] if USE_PERIODIC_BCS else None
    stencil_extra_rings = np.zeros(cell_count, dtype=np.int32)
    for c in range(cell_count):
        seen = {(c, 0)}
        frontier = {(c, 0)}
        for _ in range(2):
            following = {(n, k + shift) for o, k in frontier for n, shift in cell_neighbours[o]} - seen
            seen.update(following)
            frontier = following
        images = seen - {(c, 0)}
        while len(images) < 2 * len(quad_basis) or not quadratic_stencil_rank(c, images):
            check_quadratic_component(c)
            following = {(n, k + shift) for o, k in frontier for n, shift in cell_neighbours[o]} - seen
            if not following:
                if quadratic_stencil_rank(c, images):
                    break
                raise ValueError(
                    f"Cell {c}: quadratic reconstruction needs at least {2*len(quad_basis)} connected samples with full numerical rank."
                )
            seen.update(following)
            frontier = following
            images = seen - {(c, 0)}
            stencil_extra_rings[c] += 1
        ordered = sorted(images)
        stencils.append([n for n, k in ordered])
        if USE_PERIODIC_BCS:
            stencil_offsets.append(np.asarray([cell_positions_cpu[n] + k * period_vector - cell_positions_cpu[c] for n, k in ordered]))

    stencil_size = max(map(len, stencils))
    boundary_size = max(1, max(map(len, cell_boundary_faces)))

    # ============================================================
    # UNIVERSAL QUADRATIC WLS PREPROCESSING
    # ============================================================

    stencil_cells = np.zeros((cell_count, stencil_size), dtype=np.int32)
    sample_weights = np.zeros((cell_count, stencil_size, 9))

    boundary_face_ids = np.zeros((cell_count, boundary_size), dtype=np.int32)

    # Geometry shared by every field
    quadratic_factor = np.zeros((cell_count, 9, 9))
    boundary_basis = np.zeros((cell_count, boundary_size, 9))
    boundary_normal_basis = np.zeros((cell_count, boundary_size, 9))

    for c in range(cell_count):

        ids = np.asarray(stencils[c], dtype=np.int32)

        r = ((cell_positions_cpu[ids] - cell_positions_cpu[c]) if stencil_offsets is None else stencil_offsets[c]) / cell_lengths[c]
        a = quadratic_basis(r)

        w = 1.0 / np.maximum(np.linalg.norm(r, axis=1), 1e-10)

        stencil_cells[c, : len(ids)] = ids
        sample_weights[c, : len(ids)] = a * w[:, None] ** 2

        aw = a * w[:, None]
        design = aw[:, quad_basis]
        scale = np.linalg.norm(design, axis=0)
        Q, R = np.linalg.qr(design / scale, mode="reduced")
        # Whiten the RHS too, avoiding normal-equation cancellation.
        sample_weights[c, : len(ids)][:, quad_basis] = Q * w[:, None]
        quadratic_factor[c][np.ix_(quad_basis, quad_basis)] = la.solve_triangular(R.T, np.diag(1.0 / scale), lower=True)

        bids = np.asarray(cell_boundary_faces[c], dtype=np.int32)
        b = len(bids)

        if b:
            rb = (face_positions_cpu[bids] - cell_positions_cpu[c]) / cell_lengths[c]

            boundary_face_ids[c, :b] = bids
            boundary_basis[c, :b] = quadratic_basis(rb)
            # Use the same face-average Dirichlet value as the finite-volume flux.
            boundary_basis[c, :b, 3:] += 0.5 * face_second_moment[bids] / cell_lengths[c] ** 2
            boundary_normal_basis[c, :b] = quadratic_normal_derivative(rb, face_normals_cpu[bids])


    # ===========================================================================================================================================================
    # Quadratic boundary constraints
    # Build the fit for each field using its own Dirichlet and Neumann masks.
    # The free part uses neighbouring cells; the lifting part adds prescribed boundary data.
    # ===========================================================================================================================================================
    # Build the free fit and the contribution from prescribed boundary data.
    def quadratic_wls_fit(dirichlet_faces, neumann_faces, basis):
        """Build the free fit and the contribution from prescribed boundary data."""
        dmask = np.asarray(dirichlet_faces, dtype=bool)
        nmask = np.asarray(neumann_faces, dtype=bool)
        if dmask.ndim == 1:
            dmask = dmask[:, None]
        if nmask.ndim == 1:
            nmask = nmask[:, None]
        nvar = max(dmask.shape[1], nmask.shape[1])
        dmask = np.broadcast_to(dmask, (face_count, nvar))
        nmask = np.broadcast_to(nmask, (face_count, nvar))
        if np.any(dmask & nmask):
            raise ValueError("Dirichlet and Neumann masks overlap.")
        inverse = np.zeros((cell_count, nvar, 9, 9))
        lifting = np.zeros((cell_count, nvar, 9, boundary_size))
        caps = np.asarray(pseudo_2d_faces)
        areas = np.asarray(face_areas)
        for c in range(cell_count):
            if len(basis) != len(quad_basis):
                raise ValueError("Select PSEUDO_2D before constructing the mesh operators.")
            # Cached geometry factor remains available after stencil temporaries are freed.
            B = quadratic_factor[c][np.ix_(basis, basis)]
            bids = np.asarray(cell_boundary_faces[c], dtype=np.int32)
            for v in range(nvar):
                rows = []
                slots = []
                groups = {}
                for j, f in enumerate(bids):
                    if PSEUDO_2D and caps[f]:
                        continue
                    kind = "d" if dmask[f, v] else "n" if nmask[f, v] else None
                    if kind is None:
                        continue
                    parent = face_entries[f].get("parent", tuple(sorted(face_entries[f]["nodes"])))
                    key = (parent, kind, int(face_physical_ids[f]))
                    groups.setdefault(key, []).append((j, f))
                for (_, kind, _), members in groups.items():
                    weights = np.asarray([areas[f] for j, f in members])
                    weights /= weights.sum()
                    data = boundary_basis if kind == "d" else boundary_normal_basis
                    rows.append(sum(weight * data[c, j, basis] for weight, (j, f) in zip(weights, members)))
                    slots.append([(j, weight) for weight, (j, f) in zip(weights, members)])
                if rows:
                    W = np.asarray(rows) @ B.T
                    scale_bc = np.linalg.norm(W, axis=1)
                    if np.any(scale_bc == 0.0) or len(rows) > len(basis):
                        raise ValueError(f"Cell {c}, component {v}: invalid quadratic boundary constraints.")
                    W = W / scale_bc[:, None]
                    if np.linalg.matrix_rank(W) != len(rows):
                        raise ValueError(f"Cell {c}, component {v}: dependent quadratic boundary constraints.")
                    Qc, Rc = np.linalg.qr(W.T, mode="complete")
                    Qboundary = Qc[:, : len(rows)]
                    Qfree = Qc[:, len(rows) :]
                    P = B.T @ Qfree @ Qfree.T
                    lift = B.T @ Qboundary @ la.solve_triangular(Rc[: len(rows), :].T, np.diag(1.0 / scale_bc), lower=True)
                    for j, members in enumerate(slots):
                        for slot, weight in members:
                            lifting[c, v, basis, slot] = weight * lift[:, j]
                else:
                    P = B.T
                inverse[c, v][np.ix_(basis, basis)] = P
        return jnp.asarray(inverse), jnp.asarray(lifting)


    # ===========================================================================================================================================================
    # Select the 2D or 3D fit
    # Both use the same coefficient storage; pseudo-2D solves only the in-plane terms.
    # ===========================================================================================================================================================
    # Use the in-plane quadratic terms with the existing coefficient storage.
    def build_quadratic_wls_2d(dirichlet_faces, neumann_faces):
        """Use the in-plane quadratic terms with the existing coefficient storage."""
        return quadratic_wls_fit(dirichlet_faces, neumann_faces, np.array([0, 1, 3, 4, 6]))


    # Select the in-plane or full 3D fit.
    def build_quadratic_wls(dirichlet_faces, neumann_faces):
        """Select the in-plane or full 3D fit."""
        if PSEUDO_2D:
            return build_quadratic_wls_2d(dirichlet_faces, neumann_faces)
        return quadratic_wls_fit(dirichlet_faces, neumann_faces, np.arange(9))


    # Shared quadratic geometry
    q_ids = jnp.asarray(stencil_cells)
    q_ai = jnp.asarray(sample_weights)
    q_bf = jnp.asarray(boundary_face_ids)
    q_h = jnp.asarray(cell_lengths)

    q_rO = face_centroids - cell_centroids[owners]
    q_rN = face_centroids - xN

    # Separate BC operators, shared quadratic mathematics
    q_pressure = build_quadratic_wls(pressure_dirichlet_faces, pressure_neumann_faces)

    q_velocity = build_quadratic_wls(velocity_dirichlet_faces, velocity_neumann_faces)

    q_polymer = build_quadratic_wls(psi_dirichlet_faces, psi_neumann_faces)

    q_internal = build_quadratic_wls(zero_faces, zero_faces)
    # Stress and Psi share their inlet Dirichlet / other-face Neumann conditions.
    if not (
        np.array_equal(np.asarray(tau_dirichlet_faces), np.asarray(psi_dirichlet_faces))
        and np.array_equal(np.asarray(tau_neumann_faces), np.asarray(psi_neumann_faces))
    ):
        raise ValueError("Stress/Psi boundary masks must match for this sparse stress kernel.")
    q_tau = q_polymer
    return (A_inv_psi, A_inv_velocity, boundary_basis, boundary_normal_basis, cell_boundary_faces, q_ai, q_bf, q_h, q_ids, q_internal, q_polymer,
            q_pressure, q_rN, q_rO, q_velocity, quadratic_factor, w, zero_faces,)
