def build_initial_derivative_rules(STOKES_FLOW, adjoint_pressure_preconditioner, compactPressureNative, gmres, gradientCUDA, gradientJAX, jax,
    jnp, mesh_jit, normalise_pressure, pressure_gradient, pressure_poisson, quadratic_wls_coefficientsCUDA, quadratic_wls_coefficientsJAX,
    reconstruct_F, unpack_state, velocity_flux_linear):
    @quadratic_wls_coefficientsCUDA.defjvp
    def quadratic_wls_coefficientsCUDAJVP(inputs, tangents):
        value = quadratic_wls_coefficientsCUDA(*inputs)
        def mathematical_operation(phi, q_operator, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data):
            return quadratic_wls_coefficientsJAX(phi, q_operator, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data)
        _, change = jax.jvp(mathematical_operation, inputs, tangents)
        return value, change

    @gradientCUDA.defjvp
    def gradientCUDAJVP(inputs, tangents):
        value = gradientCUDA(*inputs)
        def mathematical_operation(phi, A_inv, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, face_flux, mesh_data):
            return gradientJAX(phi, A_inv, phi_face_bc, dirichlet_faces, neumann_faces, neumann_bc, face_flux, mesh_data=mesh_data)
        _, change = jax.jvp(mathematical_operation, inputs, tangents)
        return value, change

    # The existing output equations, used only to propagate backward sensitivities.
    @mesh_jit
    def coupledPressureCorrectionValues(z, x, *, mesh_data=None):
        """The existing output equations, used only to propagate backward sensitivities."""
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        p_guess = normalise_pressure(p_guess, mesh_data=mesh_data)
        dU_viscous, pressure_correction = unpack_state(z)
        F_pred = reconstruct_F(U_pred[:, 0], U_pred[:, 1], U_pred[:, 2], U_bc=U_bc_pred, mesh_data=mesh_data)
        grad_phi = pressure_gradient(pressure_correction, mesh_data=mesh_data)
        stage_scale = 1.0 if STOKES_FLOW else h
        pressure_scale = 1.0 if STOKES_FLOW else h / pressure_dt
        U_new = U_pred + stage_scale * (dU_viscous - grad_phi)
        F_new = reconstruct_F(U_pred[:, 0], U_pred[:, 1], U_pred[:, 2], phi=pressure_correction, h=stage_scale,
                               F_pred=F_pred + stage_scale * velocity_flux_linear(dU_viscous, mesh_data=mesh_data), mesh_data=mesh_data,)
        p_new = normalise_pressure(p_guess + pressure_scale * pressure_correction, mesh_data=mesh_data)
        Gp_new = pressure_gradient(p_new, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        return U_new, p_new, F_new, Gp_new, dU_viscous

    # ===========================================================================================================================================================
    # Autodiff functions
    # These are used by custom backward rules; ordinary forward solves are unchanged.
    # ===========================================================================================================================================================


    def implicit_backward(residual, z, x, g, M=None, *, return_status=False):
        # Differentiate the converged equation, rather than its solver iterations.
        """Differentiate a converged residual equation without storing its iterations.

    residual(z, x)=0: z is the solution and x contains its physical inputs.
    g is the incoming loss derivative with respect to z.
    Solve residual_z.T @ adjoint = g using matrix-free VJP products.
    M, when supplied, applies an approximate inverse to that adjoint system;
    the code uses it through the existing right-preconditioned equation.
    Return -residual_x.T @ adjoint, with optional convergence status.
    """
        _, pull_z = jax.vjp(lambda z: residual(z, x), z)
        inverse = (lambda cached_velocity_correction: cached_velocity_correction) if M is None else M

        # Right preconditioning: solve R_z.T @ M(y) = g, then recover the adjoint.
        y, _ = gmres(lambda y: pull_z(inverse(y))[0], g, tol=1e-8, atol=1e-10, restart=40, maxiter=20)
        a = inverse(y)

        # Check the original transpose equation, not a preconditioned residual.
        error = jnp.linalg.norm(pull_z(a)[0] - g)
        target = jnp.maximum(1e-8 * jnp.linalg.norm(g), 1e-10)
        ok = jnp.isfinite(error) & (error <= target)
        _, pull_x = jax.vjp(lambda x: residual(z, x), x)
        result = pull_x(-a)[0]
        return (result, ok, error) if return_status else result

    def compactPressureResidual(p, rhs, mesh_data):
        """Evaluate the constrained compact pressure equation for implicit differentiation."""
        modes = mesh_data["pressure_modes"]
        rows = mesh_data["pressure_gauge_rows"]
        left = mesh_data["pressure_left_modes"]

        if modes.shape[1]:
            reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
            rhs = rhs - modes @ reference
        return pressure_poisson(p, mesh_data=mesh_data) + modes @ (rows @ p) - rhs

    @jax.custom_vjp
    def compactPressureAD(rhs, guess, mesh_data):
        """Custom-VJP entry for compactPressure.
    The forward calculation uses the original solve; its backward rule is registered below.
    """
        return compactPressureNative(rhs, guess, mesh_data=mesh_data)

    def compactPressureForward(rhs, guess, mesh_data):
        """Run compactPressure and save the converged fields and inputs needed by its backward rule."""
        pressure, ok = compactPressureNative(rhs, guess, mesh_data=mesh_data)
        return (pressure, ok), (pressure, rhs, mesh_data, ok)

    def compactPressureBackward(saved, gradients):
        """Apply the implicit adjoint for compactPressure.
    Saved values come from its Forward function. Incoming gradients describe
    the loss sensitivity to outputs; the return gives sensitivities to inputs.
    The registered guesses/mesh arguments retain their original gradient treatment.
    """
        pressure, right_hand_side, mesh_data, ok = saved
        pressure_gradient, _ = gradients
        residual = lambda pressure, right_hand_side: compactPressureResidual(pressure, right_hand_side, mesh_data)
        M = lambda residual_vector: adjoint_pressure_preconditioner(residual_vector, mesh_data=mesh_data)
        rhs_gradient, converged, error = implicit_backward(residual, pressure, right_hand_side, pressure_gradient, M=M, return_status=True)
        rhs_gradient = jnp.where(ok & converged, rhs_gradient, jnp.nan)
        return rhs_gradient, None, None

    compactPressureAD.defvjp(compactPressureForward, compactPressureBackward)
    return (compactPressureAD, compactPressureBackward, compactPressureForward, compactPressureResidual, coupledPressureCorrectionValues,
            gradientCUDAJVP, implicit_backward, quadratic_wls_coefficientsCUDAJVP,)


def build_fluid_derivative_rules(STOKES_FLOW, adjoint_correction_preconditioner, adjoint_fluid_preconditioner, correction_operator,
    coupledPressureCorrectionNative, coupledPressureCorrectionValues, faceStageVelocity, implicit_backward, jax, jnp, laplacian_quadraticCUDA,
    laplacian_quadraticJAX, lhs_operator_ars, mesh_jit, momentum_viscosity, normalise_pressure, pack_state, pressure_gradient, reconstruct_F,
    solveFaceStageNative, unpack_state):
    @laplacian_quadraticCUDA.defjvp
    def laplacian_quadraticCUDAJVP(inputs, tangents):
        value = laplacian_quadraticCUDA(*inputs)
        def mathematical_operation(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data):
            return laplacian_quadraticJAX(phi, q_operator, phi_bc, dirichlet_faces, neumann_faces, neumann_bc, mesh_data=mesh_data)
        _, change = jax.jvp(mathematical_operation, inputs, tangents)
        return value, change

    @mesh_jit
    def coupledPressureCorrectionResidual(z, x, *, mesh_data=None):
        """Evaluate the equation defining the converged coupled pressure correction."""
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        F_pred = reconstruct_F(U_pred[:, 0], U_pred[:, 1], U_pred[:, 2], U_bc=U_bc_pred, mesh_data=mesh_data)
        stage_scale = 1.0 if STOKES_FLOW else h
        right_hand_side = pack_state(jnp.zeros_like(U_pred), -(mesh_data["face_divergence"] @ F_pred) / stage_scale)
        momentum, mass = unpack_state(correction_operator(z, h, mesh_data=mesh_data) - right_hand_side)
        _, pressure_correction = unpack_state(z)
        mass = mass + mesh_data["pressure_modes"] @ (mesh_data["pressure_gauge_rows"] @ pressure_correction)
        return pack_state(momentum, mass)

    @jax.custom_vjp
    def coupledPressureCorrectionAD(x, v_guess, references, mesh_data):
        """Custom-VJP entry for coupledPressureCorrection.
    The forward calculation uses the original solve; its backward rule is registered below.
    """
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U_ref, F_ref, U_bc_ref = references
        result, _ = coupledPressureCorrectionNative(
            U_pred, h, p_guess, v_guess, U_ref, F_ref, U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True
        )
        return result

    def coupledPressureCorrectionForward(x, v_guess, references, mesh_data):
        """Run coupledPressureCorrection and save the converged fields and inputs needed by its backward rule."""
        U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U_ref, F_ref, U_bc_ref = references
        result, packed_solution = coupledPressureCorrectionNative(
            U_pred, h, p_guess, v_guess, U_ref, F_ref, U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True
        )
        cached_velocity_correction, pressure_correction = unpack_state(packed_solution)
        packed_solution = pack_state(cached_velocity_correction, normalise_pressure(pressure_correction, mesh_data=mesh_data))
        return result, (packed_solution, x, mesh_data, result[-1])

    def coupledPressureCorrectionBackward(saved, gradients):
        """Apply the implicit adjoint for coupledPressureCorrection.
    Saved values come from its Forward function. Incoming gradients describe
    the loss sensitivity to outputs; the return gives sensitivities to inputs.
    The registered guesses/mesh arguments retain their original gradient treatment.
    """
        packed_solution, solution_vector, mesh_data, ok = saved
        _, h, _, _, _, _ = solution_vector

        # Outputs depend directly on the predictor/pressure and indirectly through the solve.
        _, pull_values = jax.vjp(
            lambda packed_solution, solution_vector: coupledPressureCorrectionValues(packed_solution, solution_vector, mesh_data=mesh_data), 
                                                                                     packed_solution, solution_vector,)
        grad_z, direct_x = pull_values(gradients[:5])
        residual = lambda packed_solution, solution_vector: coupledPressureCorrectionResidual(packed_solution, solution_vector, mesh_data=mesh_data)
        M = lambda residual_vector: adjoint_correction_preconditioner(residual_vector, h, mesh_data=mesh_data)
        implicit_x, converged, error = implicit_backward(residual, packed_solution, solution_vector, grad_z, M=M, return_status=True)
        grad_x = jax.tree.map(lambda direct, implicit: jnp.where(ok & converged, direct + implicit, jnp.nan), direct_x, implicit_x)
        return grad_x, None, None, None

    coupledPressureCorrectionAD.defvjp(coupledPressureCorrectionForward, coupledPressureCorrectionBackward)

    @mesh_jit
    def faceStageResidual(z, x, h, *, mesh_data=None):
        """Evaluate the converged Oliveira stage equations for implicit differentiation."""
        cell_velocity, pressure = unpack_state(z)
        knownU, knownW, boundary_velocity, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        face_velocity = faceStageVelocity(cell_velocity, pressure, knownU, knownW, h, boundary_velocity, mesh_data=mesh_data)
        face_volume_flux = jnp.sum(face_velocity * mesh_data["Sf"], axis=1)
        boundary = momentum_viscosity(jnp.zeros_like(cell_velocity), boundary_velocity, mesh_data=mesh_data)
        stage_scale = 1.0 if STOKES_FLOW else h
        momentum = (
            lhs_operator_ars(cell_velocity, h, mesh_data=mesh_data)
            - knownU
            - stage_scale * boundary
            + stage_scale * pressure_gradient(pressure, p_face_bc=mesh_data["p_bc"], mesh_data=mesh_data)
        )
        mass = mesh_data["face_divergence"] @ face_volume_flux + mesh_data["pressure_modes"] @ (mesh_data["pressure_gauge_rows"] @ pressure)
        return pack_state(momentum, mass)

    @jax.custom_vjp
    def solveFaceStageAD(x, h, guesses, mesh_data):
        """Custom-VJP entry for solveFaceStage.
    The forward calculation uses the original solve; its backward rule is registered below.
    """
        knownU, knownW, boundary_velocity, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        guess, Uguess, vguess = guesses
        cell_velocity, pressure, _, _, cached_velocity_correction, ok = solveFaceStageNative(
            knownU, knownW, h, guess, Uguess, vguess, boundary_velocity, mesh_data=mesh_data
        )
        return pack_state(cell_velocity, pressure), cached_velocity_correction, ok

    def solveFaceStageForward(x, h, guesses, mesh_data):
        """Run solveFaceStage and save the converged fields and inputs needed by its backward rule."""
        packed_solution, cached_velocity_correction, ok = solveFaceStageAD(x, h, guesses, mesh_data)
        return (packed_solution, cached_velocity_correction, ok), (packed_solution, x, h, mesh_data, ok)

    def solveFaceStageBackward(saved, gradients):
        """Apply the implicit adjoint for solveFaceStage.
    Saved values come from its Forward function. Incoming gradients describe
    the loss sensitivity to outputs; the return gives sensitivities to inputs.
    The registered guesses/mesh arguments retain their original gradient treatment.
    """
        packed_solution, solution_vector, h, mesh_data, ok = saved
        grad_z, _, _ = gradients
        residual = lambda packed_solution, solution_vector: faceStageResidual(packed_solution, solution_vector, h, mesh_data=mesh_data)
        M = lambda residual_vector: adjoint_fluid_preconditioner(residual_vector, h, mesh_data=mesh_data)
        grad_x, converged, error = implicit_backward(residual, packed_solution, solution_vector, grad_z, M=M, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(ok & converged, grad, jnp.nan), grad_x)
        return grad_x, None, None, None

    solveFaceStageAD.defvjp(solveFaceStageForward, solveFaceStageBackward)
    return (coupledPressureCorrectionAD, coupledPressureCorrectionBackward, coupledPressureCorrectionForward, coupledPressureCorrectionResidual,
            faceStageResidual, laplacian_quadraticCUDAJVP, solveFaceStageAD, solveFaceStageBackward, solveFaceStageForward,)


def build_polymer_derivative_rules(DEFAULT_PARAMETERS, Ncells, adjoint_fluid_preconditioner, expDerivative, explicitMomentum, gradient,
    implicitPolymerNative, implicit_backward, jax, jnp, logDerivative, logRelaxation, logTensor, matrix_exp_3x3, mesh_jit, pack_state,
    polymerJacobian, polymerMatrix, polymerReaction, polymerRhs, polymerStretch, polymerValues, polymerVector, stokesStageFlux,
    stokesStageMomentum, unpack_state):
    # Differentiate stretching without differentiating the eigenvectors.
    def polymerStretchJVP(inputs, input_changes):
        """Differentiate stretching without differentiating the eigenvectors."""
        log_conformation_components, velocity_gradient = inputs
        log_conformation_change, velocity_gradient_change = input_changes
        value = polymerStretch(log_conformation_components, velocity_gradient)
        log_eigenvalues, eigenvectors = jnp.linalg.eigh(polymerMatrix(log_conformation_components))
        conformation_eigenvalues = jnp.exp(log_eigenvalues)
        eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
        log_conformation_change = eigenvectors_transposed @ polymerMatrix(log_conformation_change) @ eigenvectors
        velocity_gradient = eigenvectors_transposed @ velocity_gradient @ eigenvectors
        velocity_gradient_change = eigenvectors_transposed @ velocity_gradient_change @ eigenvectors
        stretching = eigenvectors_transposed @ polymerMatrix(value) @ eigenvectors

        derivative_coefficients = expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :])
        conformation_change = derivative_coefficients * log_conformation_change
        changeStretchA = velocity_gradient_change * conformation_eigenvalues[:, None, :] + conformation_eigenvalues[
            :, :, None
        ] * velocity_gradient_change.transpose(0, 2, 1)
        changeStretchA = changeStretchA + velocity_gradient @ conformation_change + conformation_change @ velocity_gradient.transpose(0, 2, 1)
        stretching_change = logDerivative(log_eigenvalues, log_conformation_change, stretching, changeStretchA, derivative_coefficients)
        return value, polymerVector(eigenvectors @ stretching_change @ eigenvectors_transposed)

    polymerStretch.defjvp(polymerStretchJVP)

    # Combine analytical stretching and relaxation derivatives.
    def polymerReactionJVP(inputs, input_changes):
        """Combine analytical stretching and relaxation derivatives.

    Physical parameter order: (Wi, L, Re, mus, mup, Sc).

    """
        log_conformation_components, velocity_gradient, parameters = inputs
        log_conformation_change, velocity_gradient_change, parameter_changes = input_changes
        weissenberg_number, extensibility_limit, reynolds_number, solvent_viscosity, polymer_viscosity, schmidt_number = (
            DEFAULT_PARAMETERS if parameters is None else parameters
        )
        weissenberg_change, extensibility_change = (0.0, 0.0) if parameters is None else parameter_changes[:2]
        value = polymerReaction(log_conformation_components, velocity_gradient, parameters)
        _, stretching_change = jax.jvp(polymerStretch, (log_conformation_components, velocity_gradient), (log_conformation_change, velocity_gradient_change))
        (_, conformation_eigenvalues, eigenvectors), (conformation_change, _, _) = jax.jvp(polymerValues, (log_conformation_components,), (log_conformation_change,))
        eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
        inverse_conformation = (eigenvectors * (1.0 / conformation_eigenvalues)[:, None, :]) @ eigenvectors_transposed
        gap = extensibility_limit * extensibility_limit - jnp.sum(conformation_eigenvalues, axis=1)
        fene_factor_change = (extensibility_limit * extensibility_limit - 3.0) * jnp.trace(conformation_change, axis1=1, axis2=2) / gap**2
        fene_factor_change = (fene_factor_change + 2.0 * extensibility_limit * (3.0 - jnp.sum(conformation_eigenvalues, axis=1)) * extensibility_change / gap**2)
        relaxation_change = (
            -inverse_conformation @ conformation_change @ inverse_conformation - fene_factor_change[:, None, None] * jnp.eye(3)[None, :, :]
        ) / weissenberg_number
        fene_factor = (extensibility_limit * extensibility_limit - 3.0) / gap
        relaxation_change = (relaxation_change - (inverse_conformation - fene_factor[:, None, None] * jnp.eye(3)[None, :, :]) * weissenberg_change / weissenberg_number**2)
        return value, stretching_change + polymerVector(relaxation_change)

    polymerReaction.defjvp(polymerReactionJVP)

    # Recover conformation without differentiating eigenvectors.
    def polymerValuesJVP(inputs, input_changes):
        """Recover conformation without differentiating eigenvectors."""
        (log_conformation_components,) = inputs
        (log_conformation_change,) = input_changes
        conformation, conformation_eigenvalues, eigenvectors = polymerValues(log_conformation_components)
        eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
        log_conformation_change = eigenvectors_transposed @ polymerMatrix(log_conformation_change) @ eigenvectors
        log_eigenvalues = jnp.log(conformation_eigenvalues)
        conformation_change = expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :]) * log_conformation_change
        # Eigenvectors are auxiliary coordinates, not differentiable physical outputs.
        eigenvalue_change = conformation_eigenvalues * jnp.diagonal(log_conformation_change, axis1=1, axis2=2)
        return (conformation, conformation_eigenvalues, eigenvectors), (eigenvectors @ conformation_change @ eigenvectors_transposed, 
                                                                        eigenvalue_change, jnp.zeros_like(eigenvectors),)

    polymerValues.defjvp(polymerValuesJVP)

    def matrixExpJVP(inputs, input_changes):
        """Apply the analytical directional derivative for matrixExp.
    inputs contains the function inputs; the second tuple contains their
    perturbations. Return the ordinary value and its directional change.
    This retains the existing analytical derivative rule.
    """
        (Psi,) = inputs
        (changePsi,) = input_changes
        changePsi = 0.5 * (changePsi + changePsi.T)
        value = matrix_exp_3x3(Psi)
        log_eigenvalues, eigenvectors = jnp.linalg.eigh(Psi)
        changePsi = eigenvectors.T @ changePsi @ eigenvectors
        conformation_change = expDerivative(log_eigenvalues[:, None], log_eigenvalues[None, :]) * changePsi
        return value, eigenvectors @ conformation_change @ eigenvectors.T

    matrix_exp_3x3.defjvp(matrixExpJVP)

    def logTensorJVP(inputs, input_changes):
        """Apply the analytical directional derivative for logTensor.
    inputs contains the function inputs; the second tuple contains their
    perturbations. Return the ordinary value and its directional change.
    This retains the existing analytical derivative rule.
    """
        conformation, contribution, conformation_eigenvalues, eigenvectors = inputs
        conformation_change, changeContribution, _, _ = input_changes
        conformation_change = 0.5 * (conformation_change + conformation_change.transpose(0, 2, 1))
        value = logTensor(conformation, contribution, conformation_eigenvalues, eigenvectors)
        eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
        log_eigenvalues = jnp.log(conformation_eigenvalues)
        derivative_coefficients = expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :])
        changePsi = (eigenvectors_transposed @ conformation_change @ eigenvectors) / derivative_coefficients
        logContribution = eigenvectors_transposed @ value @ eigenvectors
        changeValue = logDerivative(log_eigenvalues, changePsi, logContribution, eigenvectors_transposed @ changeContribution @ eigenvectors, derivative_coefficients)
        return value, eigenvectors @ changeValue @ eigenvectors_transposed

    logTensor.defjvp(logTensorJVP)

    def logRelaxationJVP(inputs, input_changes):
        """Apply the analytical directional derivative for logRelaxation.
    inputs contains the function inputs; the second tuple contains their
    perturbations. Return the ordinary value and its directional change.
    This retains the existing analytical derivative rule.
    """
        Psi_known, coe, extensibility_limit = inputs
        changeKnown, changeCoe, extensibility_change = input_changes
        changeKnown = 0.5 * (changeKnown + changeKnown.transpose(0, 2, 1))
        value = logRelaxation(Psi_known, coe, extensibility_limit)
        Psi, conformation, conformation_eigenvalues, eigenvectors, fene_factor, Tknown, Tfinal, gapknown, gapfinal, stage_ok = value
        eigenvectors_transposed = eigenvectors.transpose(0, 2, 1)
        log_eigenvalues = jnp.log(conformation_eigenvalues)
        derivative_coefficients = expDerivative(log_eigenvalues[:, :, None], log_eigenvalues[:, None, :])
        inverseDivided = expDerivative(-log_eigenvalues[:, :, None], -log_eigenvalues[:, None, :])
        traceA = jnp.sum(conformation_eigenvalues, axis=1)
        gap = extensibility_limit * extensibility_limit - traceA
        externalF = 2.0 * extensibility_limit * (3.0 - traceA) * extensibility_change / gap**2
        local_newton_blocks = jnp.eye(3)[None, :, :]
        rhs = (eigenvectors_transposed @ changeKnown @ eigenvectors + changeCoe * (1.0 / conformation_eigenvalues - fene_factor[:, None])[:, None, :] * local_newton_blocks)
        rhs = rhs - coe * externalF[:, None, None] * local_newton_blocks
        changePsi = rhs / (1.0 + coe * inverseDivided)
        matrix = (1.0 + coe / conformation_eigenvalues)[:, :, None] * local_newton_blocks
        matrix = (matrix + (coe * (extensibility_limit * extensibility_limit - 3.0) / gap**2)[:, None, None] * conformation_eigenvalues[:, None, :])
        changeDiagonal = jnp.linalg.solve(matrix, jnp.diagonal(rhs, axis1=1, axis2=2)[..., None])[..., 0]
        changePsi = changePsi * (1.0 - local_newton_blocks) + changeDiagonal[:, :, None] * local_newton_blocks
        conformation_change = eigenvectors @ (derivative_coefficients * changePsi) @ eigenvectors_transposed
        changePsi = eigenvectors @ changePsi @ eigenvectors_transposed
        eigenvalue_change = conformation_eigenvalues * changeDiagonal
        changeFinal = jnp.sum(eigenvalue_change, axis=1)
        fene_factor_change = (extensibility_limit * extensibility_limit - 3.0) * changeFinal / gap**2 + externalF
        changeKnownTrace = jnp.trace(jax.jvp(jax.vmap(matrix_exp_3x3), (Psi_known,), (changeKnown,))[1], axis1=1, axis2=2)
        knownTrace = jnp.trace(jax.vmap(matrix_exp_3x3)(Psi_known), axis1=1, axis2=2)
        changeKnownTrace = jax.jvp(jnp.max, (knownTrace,), (changeKnownTrace,))[1]
        changeFinal = jax.jvp(jnp.max, (traceA,), (changeFinal,))[1]
        changes = (changePsi, conformation_change, eigenvalue_change, jnp.zeros_like(eigenvectors), fene_factor_change, changeKnownTrace, changeFinal, 
                   2.0 * extensibility_limit * extensibility_change - changeKnownTrace, 2.0 * extensibility_limit * extensibility_change - changeFinal,
                   jnp.zeros(stage_ok.shape, dtype=jax.dtypes.float0),)
        factor = jnp.where(stage_ok, 1.0, jnp.nan)
        changes = tuple(factor * change for change in changes[:-1]) + changes[-1:]
        return value, changes

    logRelaxation.defjvp(logRelaxationJVP)

    # Full polymer stage equation, including advection, stretching, relaxation and optional MAD.
    @mesh_jit
    def polymerStageResidual(P, x, *, mesh_data=None):
        """Full polymer stage equation, including advection, stretching, relaxation and optional MAD."""
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        velocity_gradient = gradient(
            U,
            mesh_data["A_inv_velocity"],
            phi_face_bc=Ubc,
            dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
            neumann_faces=mesh_data["velocity_neumann_faces"],
            face_flux=F,
            mesh_data=mesh_data,
        )
        return P - known - h * polymerRhs(P, F, velocity_gradient, mesh_data=mesh_data)

    @jax.custom_vjp
    def implicitPolymerAD(x, guess, mesh_data):
        """Custom-VJP entry for implicitPolymer.
    The forward calculation uses the original solve; its backward rule is registered below.
    """
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        log_conformation_components, _, _, _, _, stage_ok, trial_residual = implicitPolymerNative(
            known, guess, U, F, Ubc, h, mesh_data=mesh_data
        )
        return log_conformation_components, stage_ok, trial_residual

    def implicitPolymerForward(x, guess, mesh_data):
        """Run implicitPolymer and save the converged fields and inputs needed by its backward rule."""
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        log_conformation_components, _, _, _, _, stage_ok, trial_residual = implicitPolymerNative(
            known, guess, U, F, Ubc, h, mesh_data=mesh_data
        )
        return (log_conformation_components, stage_ok, trial_residual), (log_conformation_components, x, mesh_data, stage_ok)

    def implicitPolymerBackward(saved, gradients):
        """Apply the implicit adjoint for implicitPolymer.
    Saved values come from its Forward function. Incoming gradients describe
    the loss sensitivity to outputs; the return gives sensitivities to inputs.
    The registered guesses/mesh arguments retain their original gradient treatment.
    """
        log_conformation_components, x, mesh_data, stage_ok = saved
        known, U, F, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        grad_P, _, _ = gradients

        # Reuse local reaction blocks only as a preconditioner for the full residual.
        velocity_gradient = gradient(U, mesh_data["A_inv_velocity"], phi_face_bc=Ubc, dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
                                     neumann_faces=mesh_data["velocity_neumann_faces"], face_flux=F, mesh_data=mesh_data,)
        local_newton_blocks = jnp.eye(6)[None, :, :] - h * polymerJacobian(log_conformation_components, velocity_gradient, mesh_data["parameters"])
        M = lambda full_residual: jnp.linalg.solve(local_newton_blocks.transpose(0, 2, 1), full_residual[..., None])[..., 0]
        residual = lambda log_conformation_components, x: polymerStageResidual(log_conformation_components, x, mesh_data=mesh_data)
        grad_x, converged, trial_residual = implicit_backward(residual, log_conformation_components, x, grad_P, M=M, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(stage_ok & converged, grad, jnp.nan), grad_x)
        return grad_x, None, None

    implicitPolymerAD.defvjp(implicitPolymerForward, implicitPolymerBackward)

    def stokesPolymerStageResidual(solution, x, *, mesh_data=None):
        fluid, P = solution[:4 * Ncells], solution[4 * Ncells:].reshape(Ncells, 6)
        known, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U, p = unpack_state(fluid)
        F, _ = stokesStageFlux(U, p, Ubc, mesh_data=mesh_data)
        forcing = explicitMomentum(U, F, polymerMatrix(P), polymerValues(P)[0], Ubc, mesh_data=mesh_data)
        momentum, _ = stokesStageMomentum(U, p, forcing, Ubc, h, mesh_data=mesh_data)
        continuity = mesh_data["face_divergence"] @ F
        continuity = continuity + mesh_data["pressure_modes"] @ (mesh_data["pressure_gauge_rows"] @ p)
        polymer = polymerStageResidual(P, (known, U, F, Ubc, h, parameters), mesh_data=mesh_data)
        return jnp.concatenate((pack_state(momentum, continuity), polymer.reshape(-1)))

    def stokesPolymerStageBackward(saved, gradients):
        solution, x, mesh_data, ok = saved
        _, Ubc, h, parameters = x
        mesh_data = dict(mesh_data, parameters=parameters)
        U, p = unpack_state(solution[:4 * Ncells])
        P = solution[4 * Ncells:].reshape(Ncells, 6)
        F, _ = stokesStageFlux(U, p, Ubc, mesh_data=mesh_data)
        gradU = gradient(U, mesh_data["A_inv_velocity"], phi_face_bc=Ubc, dirichlet_faces=mesh_data["velocity_dirichlet_faces"],
                         neumann_faces=mesh_data["velocity_neumann_faces"], face_flux=F, mesh_data=mesh_data)
        blocks = jnp.eye(6)[None, :, :] - h * polymerJacobian(P, gradU, parameters)

        def precondition(residual):
            fluid = adjoint_fluid_preconditioner(residual[:4 * Ncells], h, mesh_data=mesh_data)
            polymer = jnp.linalg.solve(blocks.transpose(0, 2, 1), residual[4 * Ncells:].reshape(Ncells, 6, 1))
            return jnp.concatenate((fluid, polymer.reshape(-1)))

        residual = lambda solution, x: stokesPolymerStageResidual(solution, x, mesh_data=mesh_data)
        grad_x, converged, _ = implicit_backward(residual, solution, x, gradients[0], M=precondition, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(ok & converged, grad, jnp.nan), grad_x)
        return grad_x, None, None
    return (implicitPolymerAD, implicitPolymerBackward, implicitPolymerForward, logRelaxationJVP, logTensorJVP, matrixExpJVP, polymerReactionJVP,
            polymerStageResidual, polymerStretchJVP, polymerValuesJVP, stokesPolymerStageBackward, stokesPolymerStageResidual,)


def build_coupled_stage_derivative(jax, stokesPolymerStageBackward, stokesPolymerStageNative):
    @jax.custom_vjp
    def stokesPolymerStageAD(x, guesses, mesh_data):
        return stokesPolymerStageNative(x, guesses, mesh_data=mesh_data)

    def stokesPolymerStageForward(x, guesses, mesh_data):
        result = stokesPolymerStageNative(x, guesses, mesh_data=mesh_data)
        return result, (result[0], x, mesh_data, result[2])

    stokesPolymerStageAD.defvjp(stokesPolymerStageForward, stokesPolymerStageBackward)
    return (stokesPolymerStageAD, stokesPolymerStageForward,)
