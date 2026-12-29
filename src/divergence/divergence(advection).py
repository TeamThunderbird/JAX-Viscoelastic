# Numerical functions and setup moved from the supplied solver.

def build_divergence(
    Nfaces,
    PSEUDO_2D,
    USE_CUBISTA,
    USE_MUSCL,
    USE_SOU,
    USE_VENKATAKRISHNAN_LIMITER,
    coupled_boundary,
    face_to_cell_sum,
    gradient,
    jax,
    jnp,
    mesh_jit,
    quadratic_wls_coefficients,
    same_velocity_operator,
    theta,
    vector_face_mask,
    velocity_face_values,
):
    # ===========================================================================================================================================================


    # ===========================================================================================================================================================
    # Advection terms
    #
    # Find the local minimum and maximum from connected cells and prescribed boundary values.
    @mesh_jit
    def neighbour_bounds(phi, phi_face_bc=None, dirichlet_faces=None, *, mesh_data=None):
        """Find the local minimum and maximum from connected cells and prescribed boundary values."""
        owners = mesh_data["owners"]
        neighbours = mesh_data["N_safe"]
        connected = mesh_data["is_connected"]
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        bc = (
            jnp.zeros((Nfaces, values.shape[1]), dtype=phi.dtype)
            if phi_face_bc is None
            else (phi_face_bc[:, None] if phi_face_bc.ndim == 1 else phi_face_bc)
        )
        dm = jnp.zeros_like(bc, dtype=bool) if dirichlet_faces is None else vector_face_mask(dirichlet_faces)
        adjacent = jnp.where(connected[:, None], values[neighbours], jnp.where(dm, bc, values[owners]))
        lower = values.at[owners].min(adjacent)
        upper = values.at[owners].max(adjacent)
        # Boundary N_safe is a placeholder, never a real neighbour of cell zero.
        lower = lower.at[neighbours].min(jnp.where(connected[:, None], values[owners], jnp.inf))
        upper = upper.at[neighbours].max(jnp.where(connected[:, None], values[owners], -jnp.inf))
        return (lower[:, 0], upper[:, 0]) if scalar else (lower, upper)

    # Compute the Venkat limiter for each face correction.
    # The mesh-dependent epsilon keeps the limiter smooth for small differences.
    @jax.jit
    def venkatakrishnan_limiter(delta_HO, delta_lim, V_U, K=0.1):
        """Compute the Venkat limiter for each face correction. The mesh-dependent epsilon keeps the limiter smooth for small differences."""
        h_U = V_U ** (1.0 / 3.0)
        eps2 = (K * h_U) ** 3
        if delta_HO.ndim > 1:
            eps2 = eps2[:, None]
        numerator = delta_lim**2 + 2.0 * delta_lim * delta_HO + eps2
        denominator = delta_lim**2 + delta_lim * delta_HO + 2.0 * delta_HO**2 + eps2
        safe_denominator = jnp.where(denominator > 0.0, denominator, 1.0)
        return jnp.where(delta_HO == 0.0, 1.0, numerator / safe_denominator)

    # Upwind reconstruction using the cell gradient and Hessian.
    # The covariance term converts the reconstructed point value into a face average.
    # Apply the existing Venkat option to the complete high-order correction.
    @mesh_jit
    def divergence_SOU(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces=None, neumann_bc=None, *, mesh_data=None):
        """Upwind reconstruction using the cell gradient and Hessian. The covariance term converts the reconstructed point value into a face average. Apply the existing Venkat option to the complete high-order correction."""
        q_pressure, q_velocity, q_polymer = (mesh_data[k] for k in ("q_pressure", "q_velocity", "q_polymer"))
        owners, N_safe, is_connected = (mesh_data[k] for k in ("owners", "N_safe", "is_connected"))
        cell_centroids, face_centroids, xN = (mesh_data[k] for k in ("cell_centroids", "face_centroids", "xN"))
        cell_volumes, covariance = mesh_data["cell_volumes"], mesh_data["face_covariance"]
        dir_mask = vector_face_mask(dirichlet_faces)

        if phi.ndim == 1:
            q_operator = q_pressure if phi.ndim == 1 else q_velocity if phi.shape[1] == 3 else q_polymer
            grad_phi, H = quadratic_wls_coefficients(
                phi,
                q_operator,
                phi_face_bc=phi_face_bc,
                dirichlet_faces=dirichlet_faces,
                neumann_faces=neumann_faces,
                neumann_bc=neumann_bc,
                mesh_data=mesh_data,
            )
            # Choose the upwind cell from the sign of the conservative face flux.
            use_owner = (F >= 0.0) | (~is_connected)
            phi_U = jnp.where(use_owner, phi[owners], phi[N_safe])
            grad_U = jnp.where(use_owner[:, None], grad_phi[owners], grad_phi[N_safe])
            x_U = jnp.where(use_owner[:, None], cell_centroids[owners], xN)
            dx = face_centroids - x_U
            H_U = jnp.where(use_owner[:, None, None], H[owners], H[N_safe])
            phi_f_internal = (
                phi_U
                + jnp.sum(grad_U * dx, axis=1)
                + 0.5 * jnp.einsum("fi,fij,fj->f", dx, H_U, dx)
                + 0.5 * jnp.einsum("fij,fij->f", H_U, covariance)
            )
            dx_b = face_centroids - cell_centroids[owners]
            phi_b_reconstructed = (
                phi[owners]
                + jnp.sum(grad_phi[owners] * dx_b, axis=1)
                + 0.5 * jnp.einsum("fi,fij,fj->f", dx_b, H[owners], dx_b)
                + 0.5 * jnp.einsum("fij,fij->f", H[owners], covariance)
            )
            # Limit both sides of each face before choosing the upwind correction.
            if USE_VENKATAKRISHNAN_LIMITER:
                lower, upper = neighbour_bounds(phi, phi_face_bc, dirichlet_faces, mesh_data=mesh_data)
                dx_N = face_centroids - xN
                phi_N_reconstructed = (
                    phi[N_safe]
                    + jnp.sum(grad_phi[N_safe] * dx_N, axis=1)
                    + 0.5 * jnp.einsum("fi,fij,fj->f", dx_N, H[N_safe], dx_N)
                    + 0.5 * jnp.einsum("fij,fij->f", H[N_safe], covariance)
                )
                corr_O = phi_b_reconstructed - phi[owners]
                corr_N = phi_N_reconstructed - phi[N_safe]
                lim_O = jnp.where(corr_O > 0.0, upper[owners] - phi[owners], lower[owners] - phi[owners])
                lim_N = jnp.where(corr_N > 0.0, upper[N_safe] - phi[N_safe], lower[N_safe] - phi[N_safe])
                limiter_V = mesh_data["limiter_volumes"] if PSEUDO_2D else cell_volumes
                alpha_O = venkatakrishnan_limiter(corr_O, lim_O, limiter_V[owners])
                alpha_N = venkatakrishnan_limiter(corr_N, lim_N, limiter_V[N_safe])
                alpha_O = jnp.where(is_connected | ~dirichlet_faces, alpha_O, 1.0)
                alpha_N = jnp.where(is_connected, alpha_N, 1.0)
                if PSEUDO_2D:
                    alpha_O = jnp.where(mesh_data["pseudo_2d_faces"], 1.0, alpha_O)
                # Use the smallest face limiter for each cell and field component.
                alpha_cell = jnp.ones_like(phi).at[owners].min(alpha_O)
                alpha_cell = alpha_cell.at[N_safe].min(alpha_N)
                alpha_upwind = jnp.where(use_owner, alpha_cell[owners], alpha_cell[N_safe])
                phi_f_internal = phi_U + alpha_upwind * (phi_f_internal - phi_U)
                phi_b_reconstructed = phi[owners] + alpha_cell[owners] * (phi_b_reconstructed - phi[owners])
            # Prescribed Dirichlet values are kept exactly; other boundaries use the owner reconstruction.
            phi_f_boundary = jnp.where(dirichlet_faces, phi_face_bc, phi_b_reconstructed)
            phi_f = jnp.where(is_connected, phi_f_internal, phi_f_boundary)
            face_flux = F * phi_f
            result = face_to_cell_sum(face_flux, mesh_data=mesh_data)
            return result / cell_volumes

        else:
            q_operator = q_pressure if phi.ndim == 1 else q_velocity if phi.shape[1] == 3 else q_polymer
            grad_phi, H = quadratic_wls_coefficients(
                phi,
                q_operator,
                phi_face_bc=phi_face_bc,
                dirichlet_faces=dirichlet_faces,
                neumann_faces=neumann_faces,
                neumann_bc=neumann_bc,
                mesh_data=mesh_data,
            )
            # Choose the upwind cell from the sign of the conservative face flux.
            use_owner = (F >= 0.0) | (~is_connected)
            phi_U = jnp.where(use_owner[:, None], phi[owners], phi[N_safe])
            grad_U = jnp.where(use_owner[:, None, None], grad_phi[owners], grad_phi[N_safe])
            x_U = jnp.where(use_owner[:, None], cell_centroids[owners], xN)
            dx = face_centroids - x_U
            H_U = jnp.where(use_owner[:, None, None, None], H[owners], H[N_safe])
            phi_f_internal = (
                phi_U
                + jnp.sum(grad_U * dx[:, None, :], axis=2)
                + 0.5 * jnp.einsum("fi,fvij,fj->fv", dx, H_U, dx)
                + 0.5 * jnp.einsum("fvij,fij->fv", H_U, covariance)
            )
            dx_b = face_centroids - cell_centroids[owners]
            phi_b_reconstructed = (
                phi[owners]
                + jnp.einsum("fvi,fi->fv", grad_phi[owners], dx_b)
                + 0.5 * jnp.einsum("fi,fvij,fj->fv", dx_b, H[owners], dx_b)
                + 0.5 * jnp.einsum("fvij,fij->fv", H[owners], covariance)
            )
            # Limit both sides of each face before choosing the upwind correction.
            if USE_VENKATAKRISHNAN_LIMITER:
                lower, upper = neighbour_bounds(phi, phi_face_bc, dirichlet_faces, mesh_data=mesh_data)
                dx_N = face_centroids - xN
                phi_N_reconstructed = (
                    phi[N_safe]
                    + jnp.einsum("fvi,fi->fv", grad_phi[N_safe], dx_N)
                    + 0.5 * jnp.einsum("fi,fvij,fj->fv", dx_N, H[N_safe], dx_N)
                    + 0.5 * jnp.einsum("fvij,fij->fv", H[N_safe], covariance)
                )
                corr_O = phi_b_reconstructed - phi[owners]
                corr_N = phi_N_reconstructed - phi[N_safe]
                lim_O = jnp.where(corr_O > 0.0, upper[owners] - phi[owners], lower[owners] - phi[owners])
                lim_N = jnp.where(corr_N > 0.0, upper[N_safe] - phi[N_safe], lower[N_safe] - phi[N_safe])
                limiter_V = mesh_data["limiter_volumes"] if PSEUDO_2D else cell_volumes
                alpha_O = venkatakrishnan_limiter(corr_O, lim_O, limiter_V[owners])
                alpha_N = venkatakrishnan_limiter(corr_N, lim_N, limiter_V[N_safe])
                alpha_O = jnp.where(is_connected[:, None] | ~dir_mask, alpha_O, 1.0)
                alpha_N = jnp.where(is_connected[:, None], alpha_N, 1.0)
                if PSEUDO_2D:
                    alpha_O = jnp.where(mesh_data["pseudo_2d_faces"][:, None], 1.0, alpha_O)
                # Use the smallest face limiter for each cell and field component.
                alpha_cell = jnp.ones_like(phi).at[owners].min(alpha_O)
                alpha_cell = alpha_cell.at[N_safe].min(alpha_N)
                alpha_upwind = jnp.where(use_owner[:, None], alpha_cell[owners], alpha_cell[N_safe])
                phi_f_internal = phi_U + alpha_upwind * (phi_f_internal - phi_U)
                phi_b_reconstructed = phi[owners] + alpha_cell[owners] * (phi_b_reconstructed - phi[owners])
            # Prescribed Dirichlet values are kept exactly; other boundaries use the owner reconstruction.
            phi_f_boundary = jnp.where(dir_mask, phi_face_bc, phi_b_reconstructed)
            phi_f = jnp.where(is_connected[:, None], phi_f_internal, phi_f_boundary)
            face_flux = F[:, None] * phi_f
            result = face_to_cell_sum(face_flux, mesh_data=mesh_data)
            return result / cell_volumes[:, None]

    # Blend the central and upwind face reconstructions using theta.
    # Optionally limit the correction using the same neighbouring-cell bounds.
    @mesh_jit
    def divergence_muscl(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces=None, neumann_bc=None, *, mesh_data=None):
        """Blend the central and upwind face reconstructions using theta. Optionally limit the correction using the same neighbouring-cell bounds."""
        velocity_operators_gpu = mesh_data["velocity_operators_gpu"]
        polymer_operator_gpu = mesh_data["polymer_operator_gpu"]
        face_divergence = mesh_data["face_divergence"]
        cell_volumes = mesh_data["cell_volumes"]
        is_connected = mesh_data["is_connected"]
        interp_weight = mesh_data["interp_weight"]
        if phi.shape[1] == 3 and (not same_velocity_operator):
            po = jnp.stack(
                [velocity_operators_gpu[j]["E"][0] @ phi[:, j] + velocity_operators_gpu[j]["EB"][0] @ phi_face_bc[:, j] for j in range(3)],
                axis=1,
            )
            pn = jnp.stack(
                [velocity_operators_gpu[j]["E"][1] @ phi[:, j] + velocity_operators_gpu[j]["EB"][1] @ phi_face_bc[:, j] for j in range(3)],
                axis=1,
            )

        else:
            op = velocity_operators_gpu[0] if phi.shape[1] == 3 else polymer_operator_gpu
            po = op["E"][0] @ phi + op["EB"][0] @ phi_face_bc
            pn = op["E"][1] @ phi + op["EB"][1] @ phi_face_bc

        if coupled_boundary and phi.shape[1] == 3:
            po = velocity_face_values(phi, phi_face_bc, 0, neumann_bc, mesh_data=mesh_data)
            pn = velocity_face_values(phi, phi_face_bc, 1, neumann_bc, mesh_data=mesh_data)
        use_owner = (F >= 0.0) | ~is_connected
        a = theta * interp_weight + (1.0 - theta) * use_owner
        b = theta * (1.0 - interp_weight) + (1.0 - theta) * ~use_owner
        dm = vector_face_mask(dirichlet_faces)
        high_order = a[:, None] * po + b[:, None] * pn
        # Limit both sides of each face before choosing the upwind correction.
        if USE_VENKATAKRISHNAN_LIMITER:
            owners = mesh_data["owners"]
            neighbours = mesh_data["N_safe"]
            lower, upper = neighbour_bounds(phi, phi_face_bc, dirichlet_faces, mesh_data=mesh_data)
            central = interp_weight[:, None] * po + (1.0 - interp_weight[:, None]) * pn
            high_O = theta * central + (1.0 - theta) * po
            high_N = theta * central + (1.0 - theta) * pn
            corr_O = jnp.where(is_connected[:, None], high_O, po) - phi[owners]
            corr_N = high_N - phi[neighbours]
            lim_O = jnp.where(corr_O > 0.0, upper[owners] - phi[owners], lower[owners] - phi[owners])
            lim_N = jnp.where(corr_N > 0.0, upper[neighbours] - phi[neighbours], lower[neighbours] - phi[neighbours])
            limiter_V = mesh_data["limiter_volumes"] if PSEUDO_2D else cell_volumes
            alpha_O = venkatakrishnan_limiter(corr_O, lim_O, limiter_V[owners])
            alpha_N = venkatakrishnan_limiter(corr_N, lim_N, limiter_V[neighbours])
            alpha_O = jnp.where(is_connected[:, None] | ~dm, alpha_O, 1.0)
            alpha_N = jnp.where(is_connected[:, None], alpha_N, 1.0)
            if PSEUDO_2D:
                alpha_O = jnp.where(mesh_data["pseudo_2d_faces"][:, None], 1.0, alpha_O)
            # Use the smallest face limiter for each cell and field component.
            alpha_cell = jnp.ones_like(phi).at[owners].min(alpha_O)
            alpha_cell = alpha_cell.at[neighbours].min(alpha_N)
            alpha_upwind = jnp.where(use_owner[:, None], alpha_cell[owners], alpha_cell[neighbours])
            upwind = jnp.where(use_owner[:, None], phi[owners], phi[neighbours])
            internal_value = upwind + alpha_upwind * (high_order - upwind)
            boundary_value = jnp.where(dm, phi_face_bc, phi[owners] + alpha_cell[owners] * (po - phi[owners]))
            ff = jnp.where(is_connected[:, None], internal_value, boundary_value)
        else:
            ff = jnp.where(is_connected[:, None], high_order, jnp.where(dm, phi_face_bc, po))
        return face_divergence @ (F[:, None] * ff) / cell_volumes[:, None]

    # CUBISTA advection with a reconstructed upstream point.
    # Use the face geometry in the nonuniform-mesh interpolation; no extra Venkat limiter is applied.
    @mesh_jit
    def divergence_cubista(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces=None, neumann_bc=None, *, mesh_data=None):
        """CUBISTA advection with a reconstructed upstream point. Use the face geometry in the nonuniform-mesh interpolation; no extra Venkat limiter is applied."""
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        bc = phi_face_bc[:, None] if scalar else phi_face_bc
        nbc = None if neumann_bc is None else neumann_bc[:, None] if scalar else neumann_bc
        owners = mesh_data["owners"]
        neighbours = mesh_data["N_safe"]
        connected = mesh_data["is_connected"]
        use_owner = (F >= 0.0) | ~connected

        grad_phi = gradient(
            values, A_inv, phi_face_bc=bc, dirichlet_faces=dirichlet_faces, neumann_faces=neumann_faces, neumann_bc=nbc, mesh_data=mesh_data
        )
        phi_P = jnp.where(use_owner[:, None], values[owners], values[neighbours])
        phi_D = jnp.where(use_owner[:, None], values[neighbours], values[owners])
        grad_P = jnp.where(use_owner[:, None, None], grad_phi[owners], grad_phi[neighbours])
        grad_D = jnp.where(use_owner[:, None, None], grad_phi[neighbours], grad_phi[owners])
        d_PD = jnp.where(use_owner[:, None], mesh_data["q_rO"] - mesh_data["q_rN"], mesh_data["q_rN"] - mesh_data["q_rO"])
        r_Pf = jnp.where(use_owner[:, None], mesh_data["q_rO"], mesh_data["q_rN"])
        distance2 = jnp.sum(d_PD * d_PD, axis=1)
        safe_distance2 = jnp.where(distance2 > 0.0, distance2, 1.0)
        face_fraction = jnp.where(connected, jnp.sum(r_Pf * d_PD, axis=1) / safe_distance2, 0.5)
        distance_fraction = jnp.where(use_owner, 1.0 - mesh_data["interp_weight"], mesh_data["interp_weight"])
        face_fraction = jnp.where(connected & ((face_fraction <= 0.0) | (face_fraction >= 1.0)), distance_fraction, face_fraction)

        # Shift the stencil onto the line through the actual face. This retains
        # affine accuracy on skew faces; on orthogonal faces the shift is zero.
        skew = r_Pf - face_fraction[:, None] * d_PD
        phi_P_shift = phi_P + jnp.einsum("fvi,fi->fv", grad_P, skew)
        phi_D_shift = phi_D + jnp.einsum("fvi,fi->fv", grad_D, skew)
        phi_U = phi_D_shift - 2.0 * jnp.einsum("fvi,fi->fv", grad_P, d_PD)
        difference = phi_D_shift - phi_U
        safe_difference = jnp.where(difference != 0.0, difference, 1.0)
        phi_normal = (phi_P_shift - phi_U) / safe_difference

        # Normalised face position for the virtual stencil, whose central point is at 0.5.
        x_f = 0.5 * (1.0 + face_fraction)
        # Safe geometry for unused boundary/invalid-stencil calculations.
        valid_geometry = (distance2 > 0.0) & (face_fraction > 0.0) & (face_fraction < 1.0)
        x_f = jnp.where(valid_geometry, x_f, 0.75)[:, None]
        upper = x_f / (2.0 * x_f - 0.5)
        # The three nonuniform CUBISTA branches reduce to the usual coefficients on a uniform stencil.
        low_value = (4.0 / 3.0) * x_f * (1.0 + x_f) * phi_normal
        middle_value = 4.0 * x_f * (1.0 - x_f) * phi_normal + 2.0 * x_f * (x_f - 0.5)
        high_value = x_f + (1.0 - x_f) * phi_normal
        face_normal = jnp.where(phi_normal < 3.0 / 8.0, low_value, jnp.where(phi_normal <= upper, middle_value, high_value))
        # Outside the valid normalised range, retain the shifted upwind value.
        valid_value = (difference != 0.0) & (phi_normal > 0.0) & (phi_normal < 1.0)
        internal_value = phi_P_shift + jnp.where(valid_value, difference * (face_normal - phi_normal), 0.0)
        internal_value = jnp.where(valid_geometry[:, None], internal_value, phi_P)

        if values.shape[1] == 3 and not same_velocity_operator:
            phi_O = jnp.stack(
                [
                    mesh_data["velocity_operators_gpu"][j]["E"][0] @ values[:, j]
                    + mesh_data["velocity_operators_gpu"][j]["EB"][0] @ bc[:, j]
                    + (0.0 if nbc is None else mesh_data["velocity_operators_gpu"][j]["EN"][0] @ nbc[:, j])
                    for j in range(3)
                ],
                axis=1,
            )
        else:
            op = mesh_data["velocity_operators_gpu"][0] if values.shape[1] == 3 else mesh_data["polymer_operator_gpu"]
            phi_O = op["E"][0] @ values + op["EB"][0] @ bc + (0.0 if nbc is None else op["EN"][0] @ nbc)
        if coupled_boundary and values.shape[1] == 3:
            phi_O = velocity_face_values(values, bc, 0, nbc, mesh_data=mesh_data)
        boundary_value = jnp.where(vector_face_mask(dirichlet_faces), bc, phi_O)
        phi_f = jnp.where(connected[:, None], internal_value, boundary_value)
        result = (mesh_data["face_divergence"] @ (F[:, None] * phi_f)) / mesh_data["cell_volumes"][:, None]
        return result[:, 0] if scalar else result

    # First-order upwind advection.
    # Use the donor cell value internally and the prescribed value on Dirichlet boundaries.
    @mesh_jit
    def divergence_upwind(F, phi, phi_face_bc, dirichlet_faces, *, mesh_data=None):
        """First-order upwind advection. Use the donor cell value internally and the prescribed value on Dirichlet boundaries."""
        owners, N_safe, is_connected = (mesh_data[k] for k in ("owners", "N_safe", "is_connected"))
        cell_volumes = mesh_data["cell_volumes"]
        dir_mask = vector_face_mask(dirichlet_faces)
        use_owner = (F >= 0.0) | (~is_connected)
        if phi.ndim == 1:
            phi_f_internal = jnp.where(use_owner, phi[owners], phi[N_safe])
            phi_f_boundary = jnp.where(dirichlet_faces, phi_face_bc, phi[owners])
            phi_f = jnp.where(is_connected, phi_f_internal, phi_f_boundary)
            face_flux = F * phi_f
            result = face_to_cell_sum(face_flux, mesh_data=mesh_data)
            return result / cell_volumes
        else:
            phi_f_internal = jnp.where(use_owner[:, None], phi[owners], phi[N_safe])
            phi_f_boundary = jnp.where(dir_mask, phi_face_bc, phi[owners])
            phi_f = jnp.where(is_connected[:, None], phi_f_internal, phi_f_boundary)
            face_flux = F[:, None] * phi_f
            result = face_to_cell_sum(face_flux, mesh_data=mesh_data)
            return result / cell_volumes[:, None]

    # Use the selected scheme without changing the transport call signatures.
    @mesh_jit
    def divergence_advection(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces=None, neumann_bc=None, *, mesh_data=None):
        """Use the selected scheme without changing the transport call signatures."""
        if USE_CUBISTA:
            return divergence_cubista(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data)
        if USE_SOU:
            return divergence_SOU(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data)
        if USE_MUSCL:
            return divergence_muscl(F, A_inv, phi, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data)
        return divergence_upwind(F, phi, phi_face_bc, dirichlet_faces, mesh_data=mesh_data)
    return (
        divergence_SOU,
        divergence_advection,
        divergence_cubista,
        divergence_muscl,
        divergence_upwind,
        neighbour_bounds,
        venkatakrishnan_limiter,
    )


def build_stress_divergence(
    Ncells,
    Nfaces,
    PSEUDO_2D,
    coupled_boundary,
    jnp,
    mesh_jit,
    tau_stress,
    tensor_boundary,
):
    @mesh_jit
    def div_tau(Psi, A, *, mesh_data=None):
        """Conservative divergence of linearly interpolated physical polymer stress."""
        L = mesh_data["parameters"][1]
        cell_stress = tau_stress(A, L, 0).reshape(Ncells, 9)
        boundary_stress = tau_stress(mesh_data["A_bc"].reshape(Nfaces, 3, 3), L, 0).reshape(Nfaces, 9)
        owner_stress = cell_stress[mesh_data["owners"]]
        neighbour_stress = cell_stress[mesh_data["N_safe"]]
        weight = mesh_data["interp_weight"][:, None]
        boundary_stress = jnp.where(mesh_data["psi_dirichlet_faces"][:, None], boundary_stress, owner_stress)
        boundary_stress = (
            tensor_boundary(boundary_stress, mesh_data=mesh_data)
            if coupled_boundary
            else jnp.where(mesh_data["tensor_symmetry_odd"], 0.0, boundary_stress)
        )
        face_stress = jnp.where(
            mesh_data["is_connected"][:, None],
            weight * owner_stress + (1.0 - weight) * neighbour_stress,
            boundary_stress,
        ).reshape(Nfaces, 3, 3)
        face_area_vectors = mesh_data["Sf"]
        if PSEUDO_2D:
            face_area_vectors = face_area_vectors.at[:, 2].set(0.0)
        integrated_face_traction = jnp.einsum("fij,fj->fi", face_stress, face_area_vectors)
        cell_stress_divergence = (mesh_data["face_divergence"] @ integrated_face_traction) / mesh_data["cell_volumes"][:, None]
        return cell_stress_divergence[:, 0], cell_stress_divergence[:, 1], cell_stress_divergence[:, 2]
    return (
        div_tau,
    )
