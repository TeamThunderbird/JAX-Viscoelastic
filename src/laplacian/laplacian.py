# Numerical functions and setup moved from the supplied solver.

def build_laplacian(Ncells, Nfaces, coupled_boundary, cuda_diffusion, face_to_cell_sum, jax, jnp, mesh_jit, quadratic_wls_coefficients,
    same_velocity_operator, tensor_boundary, velocity_boundary_value):
    # ===========================================================================================================================================================


    # ===========================================================================================================================================================
    # Laplacian terms
    #
    # Apply the assembled momentum Laplacian and its prescribed boundary-value contribution.
    # Use separate component matrices or coupled boundary corrections where required.
    @mesh_jit
    def laplacian_momentum_quadratic(U, U_bc, *, mesh_data=None):
        """Apply the assembled momentum Laplacian and its prescribed boundary-value contribution. Use separate component matrices or coupled boundary corrections where required."""
        velocity_operators_gpu = mesh_data["velocity_operators_gpu"]
        if coupled_boundary:
            result = jnp.stack(
                [velocity_operators_gpu[j]["L"] @ U[:, j] + velocity_operators_gpu[j]["LB"] @ U_bc[:, j] for j in range(3)], axis=1
            )
            return result + velocity_boundary_value(U, U_bc, "L", mesh_data=mesh_data).reshape(Ncells, 3)
        if same_velocity_operator:
            return velocity_operators_gpu[0]["L"] @ U + velocity_operators_gpu[0]["LB"] @ U_bc
        return jnp.stack([velocity_operators_gpu[j]["L"] @ U[:, j] + velocity_operators_gpu[j]["LB"] @ U_bc[:, j] for j in range(3)], axis=1)

    # Evaluate the quadratic diffusion flux directly from the reconstructed gradients and Hessians.
    # Include the prescribed value/normal derivative and the slip or tensor-symmetry conditions.
    @mesh_jit
    def laplacian_quadraticJAX(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, *, mesh_data=None):
        """Evaluate the quadratic diffusion flux directly from the reconstructed gradients and Hessians. Include the prescribed value/normal derivative and the slip or tensor-symmetry conditions."""
        owners, N_safe, is_connected = (mesh_data[k] for k in ("owners", "N_safe", "is_connected"))
        q_rO, q_rN, k, alpha = (mesh_data[key] for key in ("q_rO", "q_rN", "k", "alpha"))
        interp_weight, cell_volumes = mesh_data["interp_weight"], mesh_data["cell_volumes"]
        face_areas, normals_oriented_unit = mesh_data["face_areas"], mesh_data["normals_oriented_unit"]
        symmetry_faces, impermeable_bc = mesh_data["symmetry_faces"], mesh_data["impermeable_bc"]
        covariance = mesh_data["face_covariance"]
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        bc = phi_bc[:, None] if scalar else phi_bc
        nbc = neumann_bc[:, None] if scalar else neumann_bc
        nvar = values.shape[1]
        dmask = jnp.broadcast_to(dirichlet_faces[:, None] if dirichlet_faces.ndim == 1 else dirichlet_faces, (Nfaces, nvar))
        nmask = jnp.broadcast_to(neumann_faces[:, None] if neumann_faces.ndim == 1 else neumann_faces, (Nfaces, nvar))

        G, H = quadratic_wls_coefficients(
            phi,
            q_operator,
            phi_face_bc=phi_bc,
            dirichlet_faces=dirichlet_faces,
            neumann_faces=neumann_faces,
            neumann_bc=neumann_bc,
            mesh_data=mesh_data,
        )
        if scalar:
            G = G[:, None, :]
            H = H[:, None, :, :]

        # Match the assembled velocity boundary flux without changing interior fits.
        boundary_G, boundary_H = G[owners], H[owners]
        if nvar == 3:
            bulk_G, bulk_H = quadratic_wls_coefficients(phi, mesh_data["q_internal"], mesh_data=mesh_data)
            boundary_G = jnp.where(is_connected[:, None, None], boundary_G, bulk_G[owners])
            boundary_H = jnp.where(is_connected[:, None, None, None], boundary_H, bulk_H[owners])

        # Reconstruct gradients at face centroids.
        GO = boundary_G + jnp.einsum("fvij,fj->fvi", boundary_H, q_rO)
        GN = G[N_safe] + jnp.einsum("fvij,fj->fvi", H[N_safe], q_rN)
        Gf = jnp.where(is_connected[:, None, None], interp_weight[:, None, None] * GO + (1.0 - interp_weight[:, None, None]) * GN, GO)

        # Quadratic curvature correction.
        qO = jnp.einsum("fi,fvij,fj->fv", q_rO, boundary_H, q_rO) - jnp.where(
            is_connected[:, None], 0.0, jnp.einsum("fvij,fij->fv", boundary_H, covariance)
        )
        qN = jnp.einsum("fi,fvij,fj->fv", q_rN, H[N_safe], q_rN)
        curvature = jnp.where(is_connected[:, None], 0.5 * (qN - qO), -0.5 * qO)
        phi_N = jnp.where(is_connected[:, None], values[N_safe], bc)

        # Orthogonal + curvature + nonorthogonal flux.
        flux = alpha[:, None] * (phi_N - values[owners] - curvature) + jnp.einsum("fvi,fi->fv", Gf, k)

        # At symmetry planes, retain only tensor flux components allowed by reflection symmetry.
        if nvar == 9:
            homogeneous = flux - alpha[:, None] * bc
            symmetry_flux = homogeneous - tensor_boundary(homogeneous, mesh_data=mesh_data)
        if coupled_boundary and nvar == 3 and q_operator[0].shape[1] == 3:
            normal = normals_oriented_unit
            normal_flux = jnp.sum((flux - alpha[:, None] * bc) * normal, axis=1)[:, None] * normal
            prescribed = nbc * face_areas[:, None]
            tangent_flux = prescribed - jnp.sum(prescribed * normal, axis=1)[:, None] * normal
            slip_flux = normal_flux + tangent_flux
        flux = jnp.where(is_connected[:, None] | dmask, flux, jnp.where(nmask, nbc * face_areas[:, None], 0.0))
        if nvar == 9:
            flux = jnp.where(symmetry_faces[:, None], symmetry_flux, flux)
        if coupled_boundary and nvar == 3 and q_operator[0].shape[1] == 3:
            flux = jnp.where(impermeable_bc[:, None], slip_flux, flux)

        # Sum the signed shared-face fluxes and divide by cell volume.
        result = face_to_cell_sum(flux, mesh_data=mesh_data) / cell_volumes[:, None]
        return result[:, 0] if scalar else result

    @jax.custom_jvp
    def laplacian_quadraticCUDA(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=None):
        """Evaluate the quadratic diffusion flux directly from the reconstructed gradients and Hessians. Include the prescribed value/normal derivative and the slip or tensor-symmetry conditions."""
        owners, N_safe, is_connected = (mesh_data[k] for k in ("owners", "N_safe", "is_connected"))
        q_rO, q_rN, k, alpha = (mesh_data[key] for key in ("q_rO", "q_rN", "k", "alpha"))
        interp_weight, cell_volumes = mesh_data["interp_weight"], mesh_data["cell_volumes"]
        face_areas, normals_oriented_unit = mesh_data["face_areas"], mesh_data["normals_oriented_unit"]
        symmetry_faces, impermeable_bc = mesh_data["symmetry_faces"], mesh_data["impermeable_bc"]
        covariance = mesh_data["face_covariance"]
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        bc = phi_bc[:, None] if scalar else phi_bc
        nbc = neumann_bc[:, None] if scalar else neumann_bc
        nvar = values.shape[1]
        dmask = jnp.broadcast_to(dirichlet_faces[:, None] if dirichlet_faces.ndim == 1 else dirichlet_faces, (Nfaces, nvar))
        nmask = jnp.broadcast_to(neumann_faces[:, None] if neumann_faces.ndim == 1 else neumann_faces, (Nfaces, nvar))

        G, H = quadratic_wls_coefficients(
            phi,
            q_operator,
            phi_face_bc=phi_bc,
            dirichlet_faces=dirichlet_faces,
            neumann_faces=neumann_faces,
            neumann_bc=neumann_bc,
            mesh_data=mesh_data,
        )
        if scalar:
            G = G[:, None, :]
            H = H[:, None, :, :]

        bulk_G, bulk_H = G, H
        if nvar == 3:
            bulk_G, bulk_H = quadratic_wls_coefficients(phi, mesh_data['q_internal'], mesh_data=mesh_data)
        flux = cuda_diffusion(values, G, H, bulk_G, bulk_H, bc, nbc, dmask, nmask,
                              mesh_data, coupled_boundary and nvar == 3 and q_operator[0].shape[1] == 3)

        # Sum the signed shared-face fluxes and divide by cell volume.
        result = face_to_cell_sum(flux, mesh_data=mesh_data) / cell_volumes[:, None]
        return result[:, 0] if scalar else result

    @mesh_jit
    def laplacian_quadratic(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, *, mesh_data=None):
        return laplacian_quadraticCUDA(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data)

    # Reshape conformation into nine components, apply the quadratic Laplacian and restore tensor storage.
    @mesh_jit
    def laplacian_A(A, *, mesh_data=None):
        """Reshape conformation into nine components, apply the quadratic Laplacian and restore tensor storage."""
        A_vec = A.reshape(Ncells, 9)
        op = mesh_data["polymer_operator_gpu"]
        if "L" in op:
            result = op["L"] @ A_vec + op["LB"] @ mesh_data["A_bc"]
            if "JS" in op:
                flux = op["JS"] @ A_vec + op["JSB"] @ mesh_data["A_bc"]
                flux = flux - tensor_boundary(flux, mesh_data=mesh_data)
                result = result + (mesh_data["face_divergence"] @ flux) / mesh_data["cell_volumes"][:, None]
            return result.reshape(Ncells, 3, 3)
        A_bc = mesh_data["A_bc"].reshape(Nfaces, 3, 3)
        lapA_vec = laplacian_quadratic(
            A_vec,
            mesh_data["q_polymer"],
            A_bc.reshape(Nfaces, 9),
            mesh_data["psi_dirichlet_faces"],
            mesh_data["psi_neumann_faces"],
            jnp.zeros((Nfaces, 9), dtype=A.dtype),
            mesh_data=mesh_data,
        )
        return lapA_vec.reshape(Ncells, 3, 3)
    return (laplacian_A, laplacian_momentum_quadratic, laplacian_quadratic, laplacian_quadraticCUDA, laplacian_quadraticJAX,)
