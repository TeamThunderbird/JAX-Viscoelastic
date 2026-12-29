# Numerical functions and setup moved from the supplied solver.

def build_gradient(Ncells, Nfaces, PSEUDO_2D, coupled_boundary, cuda_gauss, cuda_gradient_hessian, cuda_wls, jax, jnp, mesh_jit,
    pressure_gradient, same_velocity_operator, velocity_boundary_value):
    # ===========================================================================================================================================================
    # Evaluate the quadratic reconstruction
    # Combine cell differences and boundary data using the precomputed fit.
    # Return the physical cell gradients and Hessians.
    # ===========================================================================================================================================================
    # Recover physical gradients and Hessians from the precomputed quadratic fit.
    @mesh_jit
    def quadratic_wls_coefficientsJAX(
        phi, q_operator, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, *, mesh_data=None
    ):
        """Recover physical gradients and Hessians from the precomputed quadratic fit."""
        q_ai, q_ids, q_bf, q_h = (mesh_data[name] for name in ("q_ai", "q_ids", "q_bf", "q_h"))
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        nvar = values.shape[1]

        q_inverse, q_lifting = q_operator

        if phi_face_bc is None:
            bc = jnp.zeros((Nfaces, nvar), dtype=values.dtype)
        else:
            bc = phi_face_bc[:, None] if scalar else phi_face_bc

        if neumann_bc is None:
            nbc = jnp.zeros((Nfaces, nvar), dtype=values.dtype)
        else:
            nbc = neumann_bc[:, None] if scalar else neumann_bc

        if dirichlet_faces is None:
            dmask = jnp.zeros((Nfaces, nvar), dtype=bool)
        else:
            dmask = jnp.broadcast_to(dirichlet_faces[:, None] if dirichlet_faces.ndim == 1 else dirichlet_faces, (Nfaces, nvar))

        if neumann_faces is None:
            nmask = jnp.zeros((Nfaces, nvar), dtype=bool)
        else:
            nmask = jnp.broadcast_to(neumann_faces[:, None] if neumann_faces.ndim == 1 else neumann_faces, (Nfaces, nvar))

        # Build the fit from differences between each cell and its stencil neighbours.
        right_hand_side = jnp.einsum("csi,csv->cvi", q_ai, values[q_ids] - values[:, None, :])

        # Boundary constraints
        face_dir = dmask[q_bf]
        face_neu = nmask[q_bf]

        dir_rhs = bc[q_bf] - values[:, None, :]

        # quadratic_normal_derivative is defined in scaled coordinates:
        # physical normal derivative must be multiplied by h.
        neu_rhs = q_h[:, None, None] * nbc[q_bf]

        # Use value differences for Dirichlet rows and scaled normal derivatives for Neumann rows.
        boundary_rhs = jnp.where(face_dir, dir_rhs, jnp.where(face_neu, neu_rhs, 0.0))

        # Broadcast single-operator BC matrices across components
        qi = jnp.broadcast_to(q_inverse, (Ncells, nvar, 9, 9))

        ql = jnp.broadcast_to(q_lifting, (Ncells, nvar, 9, q_bf.shape[1]))

        coefficients = jnp.einsum("cvij,cvj->cvi", qi, right_hand_side) + jnp.einsum("cvib,cbv->cvi", ql, boundary_rhs)

        if coupled_boundary and nvar == 3 and q_inverse.shape[1] == 3:
            rows = mesh_data["velocity_boundary"]["cells"]
            delta = velocity_boundary_value(values, bc, "coefficients", nbc, mesh_data=mesh_data)
            coefficients = coefficients.at[rows].add(delta.reshape(-1, 3, 9), indices_are_sorted=True, unique_indices=True)

        # Divide by h for physical gradients; Hessians below are divided by h squared.
        G = coefficients[:, :, :3] / q_h[:, None, None]

        # Hessian components
        H = jnp.zeros((Ncells, nvar, 3, 3), dtype=values.dtype)

        H = H.at[:, :, 0, 0].set(coefficients[:, :, 3])
        H = H.at[:, :, 1, 1].set(coefficients[:, :, 4])
        H = H.at[:, :, 2, 2].set(coefficients[:, :, 5])

        H = H.at[:, :, 0, 1].set(coefficients[:, :, 6])
        H = H.at[:, :, 1, 0].set(coefficients[:, :, 6])

        H = H.at[:, :, 0, 2].set(coefficients[:, :, 7])
        H = H.at[:, :, 2, 0].set(coefficients[:, :, 7])

        H = H.at[:, :, 1, 2].set(coefficients[:, :, 8])
        H = H.at[:, :, 2, 1].set(coefficients[:, :, 8])

        H = H / q_h[:, None, None, None] ** 2

        if scalar:
            return G[:, 0, :], H[:, 0, :, :]

        return G, H

    @jax.custom_jvp
    def quadratic_wls_coefficientsCUDA(
        phi, q_operator, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, mesh_data=None
    ):
        """Recover physical gradients and Hessians from the precomputed quadratic fit."""
        q_ai, q_ids, q_bf, q_h = (mesh_data[name] for name in ("q_ai", "q_ids", "q_bf", "q_h"))
        scalar = phi.ndim == 1
        values = phi[:, None] if scalar else phi
        nvar = values.shape[1]

        q_inverse, q_lifting = q_operator

        if phi_face_bc is None:
            bc = jnp.zeros((Nfaces, nvar), dtype=values.dtype)
        else:
            bc = phi_face_bc[:, None] if scalar else phi_face_bc

        if neumann_bc is None:
            nbc = jnp.zeros((Nfaces, nvar), dtype=values.dtype)
        else:
            nbc = neumann_bc[:, None] if scalar else neumann_bc

        if dirichlet_faces is None:
            dmask = jnp.zeros((Nfaces, nvar), dtype=bool)
        else:
            dmask = jnp.broadcast_to(dirichlet_faces[:, None] if dirichlet_faces.ndim == 1 else dirichlet_faces, (Nfaces, nvar))

        if neumann_faces is None:
            nmask = jnp.zeros((Nfaces, nvar), dtype=bool)
        else:
            nmask = jnp.broadcast_to(neumann_faces[:, None] if neumann_faces.ndim == 1 else neumann_faces, (Nfaces, nvar))

        coefficients = cuda_wls(values, q_operator, bc, nbc, dmask, nmask, mesh_data)

        if coupled_boundary and nvar == 3 and q_inverse.shape[1] == 3:
            rows = mesh_data["velocity_boundary"]["cells"]
            delta = velocity_boundary_value(values, bc, "coefficients", nbc, mesh_data=mesh_data)
            coefficients = coefficients.at[rows].add(delta.reshape(-1, 3, 9), indices_are_sorted=True, unique_indices=True)

        G, H = cuda_gradient_hessian(coefficients, q_h)

        if scalar:
            return G[:, 0, :], H[:, 0, :, :]

        return G, H

    @mesh_jit
    def quadratic_wls_coefficients(
        phi, q_operator, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, *, mesh_data=None
    ):
        return quadratic_wls_coefficientsCUDA(phi, q_operator, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data)

    # ===========================================================================================================================================================
    # Compute cell-centred gradients using preassembled WLS operators. Scalar fields use the pressure reconstruction; vector fields use
    # velocity/polymer operators with the appropriate boundary contributions.
    # When face fluxes are supplied, correct reconstructed face velocities
    # to match those fluxes and evaluate GradU using Gauss's theorem.
    @mesh_jit
    def gradientJAX(phi, A_inv, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, face_flux=None, *, mesh_data=None):
        """Compute cell-centred gradients using preassembled WLS operators. Scalar fields use the pressure reconstruction; vector fields use velocity/polymer operators with the appropriate boundary contributions. When face fluxes are supplied, correct reconstructed face velocities to match those fluxes and evaluate GradU using Gauss's theorem."""
        velocity_operators_gpu = mesh_data["velocity_operators_gpu"]
        polymer_operator_gpu = mesh_data["polymer_operator_gpu"]
        if phi.ndim == 1:
            if phi_face_bc is None and dirichlet_faces is None and neumann_faces is None and neumann_bc is None:
                return pressure_gradient(phi, mesh_data=mesh_data)
            return quadratic_wls_coefficients(
                phi, mesh_data["q_pressure"], phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data
            )[0]
        if phi_face_bc is None:
            phi_face_bc = jnp.zeros((Nfaces, phi.shape[1]), dtype=phi.dtype)
        nbc = jnp.zeros_like(phi_face_bc) if neumann_bc is None else neumann_bc
        if phi.shape[1] == 3 and face_flux is not None:
            if same_velocity_operator:
                Uf = (
                    velocity_operators_gpu[0]["I"] @ phi + velocity_operators_gpu[0]["IB"] @ phi_face_bc + velocity_operators_gpu[0]["IN"] @ nbc
                )
            else:
                Uf = jnp.stack(
                    [
                        velocity_operators_gpu[j]["I"] @ phi[:, j]
                        + velocity_operators_gpu[j]["IB"] @ phi_face_bc[:, j]
                        + velocity_operators_gpu[j]["IN"] @ nbc[:, j]
                        for j in range(3)
                    ],
                    axis=1,
                )
            if coupled_boundary:
                Uf = Uf + velocity_boundary_value(phi, phi_face_bc, "I", nbc, mesh_data=mesh_data).reshape(Nfaces, 3)
            face_area_vectors = mesh_data["Sf"]
            Uf = (
                Uf
                + ((face_flux - jnp.sum(Uf * face_area_vectors, axis=1)) / jnp.sum(face_area_vectors * face_area_vectors, axis=1))[:, None]
                * face_area_vectors
            )
            # Gauss: (GradU)_ij = (1/V) sum_faces U_face_i * Sf_j.
            # Therefore trace(GradU) = (D@F)/V, including the prescribed boundary faces.
            result = jnp.stack(
                [(mesh_data["face_divergence"] @ (Uf * face_area_vectors[:, j, None])) / mesh_data["cell_volumes"][:, None] for j in range(3)],
                axis=2,
            )
            if PSEUDO_2D:
                result = result.at[:, :, 2].set(0.0)  # derivative definition in the planar model
            return result
        if coupled_boundary and phi.shape[1] == 3:
            result = jnp.stack(
                [
                    jnp.stack(
                        [
                            velocity_operators_gpu[cached_velocity_correction]["G"][j] @ phi[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GB"][j] @ phi_face_bc[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GN"][j] @ nbc[:, cached_velocity_correction]
                            for j in range(3)
                        ],
                        axis=1,
                    )
                    for cached_velocity_correction in range(3)
                ],
                axis=1,
            )
            return result + jnp.stack(
                [velocity_boundary_value(phi, phi_face_bc, "G" + str(j), nbc, mesh_data=mesh_data).reshape(Ncells, 3) for j in range(3)], axis=2
            )
        if phi.shape[1] == 3 and (not same_velocity_operator):
            return jnp.stack(
                [
                    jnp.stack(
                        [
                            velocity_operators_gpu[cached_velocity_correction]["G"][j] @ phi[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GB"][j] @ phi_face_bc[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GN"][j] @ nbc[:, cached_velocity_correction]
                            for j in range(3)
                        ],
                        axis=1,
                    )
                    for cached_velocity_correction in range(3)
                ],
                axis=1,
            )
        op = velocity_operators_gpu[0] if phi.shape[1] == 3 else polymer_operator_gpu
        return jnp.stack([op["G"][j] @ phi + op["GB"][j] @ phi_face_bc + op["GN"][j] @ nbc for j in range(3)], axis=2)

    @jax.custom_jvp
    def gradientCUDA(phi, A_inv, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, face_flux=None, mesh_data=None):
        """Compute cell-centred gradients using preassembled WLS operators. Scalar fields use the pressure reconstruction; vector fields use velocity/polymer operators with the appropriate boundary contributions. When face fluxes are supplied, correct reconstructed face velocities to match those fluxes and evaluate GradU using Gauss's theorem."""
        velocity_operators_gpu = mesh_data["velocity_operators_gpu"]
        polymer_operator_gpu = mesh_data["polymer_operator_gpu"]
        if phi.ndim == 1:
            if phi_face_bc is None and dirichlet_faces is None and neumann_faces is None and neumann_bc is None:
                return pressure_gradient(phi, mesh_data=mesh_data)
            return quadratic_wls_coefficients(
                phi, mesh_data["q_pressure"], phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data
            )[0]
        if phi_face_bc is None:
            phi_face_bc = jnp.zeros((Nfaces, phi.shape[1]), dtype=phi.dtype)
        nbc = jnp.zeros_like(phi_face_bc) if neumann_bc is None else neumann_bc
        if phi.shape[1] == 3 and face_flux is not None:
            if same_velocity_operator:
                Uf = (
                    velocity_operators_gpu[0]["I"] @ phi + velocity_operators_gpu[0]["IB"] @ phi_face_bc + velocity_operators_gpu[0]["IN"] @ nbc
                )
            else:
                Uf = jnp.stack(
                    [
                        velocity_operators_gpu[j]["I"] @ phi[:, j]
                        + velocity_operators_gpu[j]["IB"] @ phi_face_bc[:, j]
                        + velocity_operators_gpu[j]["IN"] @ nbc[:, j]
                        for j in range(3)
                    ],
                    axis=1,
                )
            if coupled_boundary:
                Uf = Uf + velocity_boundary_value(phi, phi_face_bc, "I", nbc, mesh_data=mesh_data).reshape(Nfaces, 3)
            return cuda_gauss(Uf, mesh_data['Sf'], face_flux, mesh_data, PSEUDO_2D)
        if coupled_boundary and phi.shape[1] == 3:
            result = jnp.stack(
                [
                    jnp.stack(
                        [
                            velocity_operators_gpu[cached_velocity_correction]["G"][j] @ phi[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GB"][j] @ phi_face_bc[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GN"][j] @ nbc[:, cached_velocity_correction]
                            for j in range(3)
                        ],
                        axis=1,
                    )
                    for cached_velocity_correction in range(3)
                ],
                axis=1,
            )
            return result + jnp.stack(
                [velocity_boundary_value(phi, phi_face_bc, "G" + str(j), nbc, mesh_data=mesh_data).reshape(Ncells, 3) for j in range(3)], axis=2
            )
        if phi.shape[1] == 3 and (not same_velocity_operator):
            return jnp.stack(
                [
                    jnp.stack(
                        [
                            velocity_operators_gpu[cached_velocity_correction]["G"][j] @ phi[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GB"][j] @ phi_face_bc[:, cached_velocity_correction]
                            + velocity_operators_gpu[cached_velocity_correction]["GN"][j] @ nbc[:, cached_velocity_correction]
                            for j in range(3)
                        ],
                        axis=1,
                    )
                    for cached_velocity_correction in range(3)
                ],
                axis=1,
            )
        op = velocity_operators_gpu[0] if phi.shape[1] == 3 else polymer_operator_gpu
        return jnp.stack([op["G"][j] @ phi + op["GB"][j] @ phi_face_bc + op["GN"][j] @ nbc for j in range(3)], axis=2)

    @mesh_jit
    def gradient(phi, A_inv, phi_face_bc=None, dirichlet_faces=None, neumann_faces=None, neumann_bc=None, face_flux=None, *, mesh_data=None):
        return gradientCUDA(phi, A_inv, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, face_flux, mesh_data)
    return (gradient, gradientCUDA, gradientJAX, quadratic_wls_coefficients, quadratic_wls_coefficientsCUDA, quadratic_wls_coefficientsJAX,)
