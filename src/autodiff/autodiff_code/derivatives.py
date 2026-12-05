#Custom derivative rules, loaded in the solver namespace.

#==============================================================================================================
#Implicit backward solve and transposed preconditioners
#==============================================================================================================

@mesh_jit
def adjoint_correction_preconditioner(r, h, *, mesh_data=None):
    modes = mesh_data['pressure_modes']
    rows = mesh_data['pressure_gauge_rows']
    left = mesh_data['pressure_left_modes']

    def inverse(rhs):
        rm, rp = unpack_state(rhs)
        if modes.shape[1]:
            reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
            rp = rp - modes @ reference
        v, phi = unpack_state(correction_preconditioner(pack_state(rm, mesh_data['row_scale']*rp), h, mesh_data=mesh_data))
        phi = phi - modes @ (rows @ phi)
        if modes.shape[1]:
            phi = phi + modes @ reference
        return pack_state(v, phi)

    transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
    return transpose_inverse(r)[0]


def implicit_backward(residual, z, x, g, M=None, *, return_status=False):
    #Differentiate the converged equation, rather than its solver iterations.
    _, pull_z = jax.vjp(lambda z: residual(z, x), z)
    inverse = (lambda v: v) if M is None else M

    #Right preconditioning: solve R_z.T @ M(y) = g, then recover the adjoint.
    y, _ = gmres(lambda y: pull_z(inverse(y))[0], g,
        tol=1e-8, atol=1e-10, restart=40, maxiter=20)
    a = inverse(y)

    #Check the original transpose equation, not a preconditioned residual.
    error = jnp.linalg.norm(pull_z(a)[0] - g)
    target = jnp.maximum(1e-8*jnp.linalg.norm(g), 1e-10)
    ok = jnp.isfinite(error) & (error <= target)
    _, pull_x = jax.vjp(lambda x: residual(z, x), x)
    result = pull_x(-a)[0]
    return (result, ok, error) if return_status else result


@mesh_jit
def adjoint_pressure_preconditioner(r, *, mesh_data=None):
    modes = mesh_data['pressure_modes']
    rows = mesh_data['pressure_gauge_rows']
    left = mesh_data['pressure_left_modes']

    def inverse(rhs):
        if modes.shape[1]:
            reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
            rhs = rhs - modes @ reference
        p = pressure_amg_preconditioner(rhs, mesh_data=mesh_data)
        p = p - modes @ (rows @ p)
        return p + modes @ reference if modes.shape[1] else p

    transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
    return transpose_inverse(r)[0]


@mesh_jit
def adjoint_fluid_preconditioner(r, h, *, mesh_data=None):
    modes = mesh_data['pressure_modes']
    rows = mesh_data['pressure_gauge_rows']
    left = mesh_data['pressure_left_modes']

    def inverse(rhs):
        rm, rp = unpack_state(rhs)
        if modes.shape[1]:
            reference = jnp.linalg.solve(left.T @ modes, left.T @ rp)
            rp = rp - modes @ reference
        value = correction_preconditioner(pack_state(rm, mesh_data['row_scale']*rp), h, mesh_data=mesh_data)
        v, p = unpack_state(value)
        u = v - pressure_gradient(p, mesh_data=mesh_data)
        p = p/h
        p = p - modes @ (rows @ p)
        if modes.shape[1]:
            p = p + modes @ reference
        return pack_state(u, p)

    transpose_inverse = jax.linear_transpose(inverse, jnp.zeros_like(r))
    return transpose_inverse(r)[0]


def differentiable_root(solver, residual, preconditioner=None):

    @jax.custom_vjp
    def root(x, guess):
        return solver(x, guess)

    def forward(x, guess):
        z = solver(x, guess)
        return z, (z, x)

    def backward(saved, g):
        z, x = saved
        M = None if preconditioner is None else \
            lambda r: preconditioner(r, z, x)
        grad_x, converged, error = implicit_backward(residual, z, x, g, M=M, return_status=True)
        grad_x = jax.tree.map(lambda grad: jnp.where(converged, grad, jnp.nan), grad_x)
        return grad_x, None
    
    root.defvjp(forward, backward)

    return root


#==============================================================================================================
#Coupled pressure correction
#==============================================================================================================

@mesh_jit
def coupledPressureCorrectionResidual(z, x, *, mesh_data=None):
    U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
    mesh_data = dict(mesh_data, parameters=parameters)
    F_pred = reconstruct_F(U_pred[:,0], U_pred[:,1], U_pred[:,2], U_bc=U_bc_pred, mesh_data=mesh_data)
    rhs = pack_state(jnp.zeros_like(U_pred), -(mesh_data['face_divergence'] @ F_pred)/h)
    momentum, mass = unpack_state(correction_operator(z, h, mesh_data=mesh_data) - rhs)
    _, phi = unpack_state(z)
    mass = mass + mesh_data['pressure_modes'] @ (mesh_data['pressure_gauge_rows'] @ phi)
    return pack_state(momentum, mass)


@jax.custom_vjp
def coupledPressureCorrectionAD(x, v_guess, references, mesh_data):
    U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
    mesh_data = dict(mesh_data, parameters=parameters)
    U_ref, F_ref, U_bc_ref = references
    result, _ = coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,
        U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True)
    return result


def coupledPressureCorrectionForward(x, v_guess, references, mesh_data):
    U_pred, h, p_guess, U_bc_pred, pressure_dt, parameters = x
    mesh_data = dict(mesh_data, parameters=parameters)
    U_ref, F_ref, U_bc_ref = references
    result, z = coupledPressureCorrectionNative(U_pred, h, p_guess, v_guess, U_ref, F_ref,
        U_bc_pred, U_bc_ref, pressure_dt, True, mesh_data=mesh_data, return_solution=True)
    v, phi = unpack_state(z)
    z = pack_state(v, normalise_pressure(phi, mesh_data=mesh_data))
    return result, (z, x, mesh_data, result[-1])


def coupledPressureCorrectionBackward(saved, gradients):
    z, x, mesh_data, ok = saved
    _, h, _, _, _, _ = x

    #Outputs depend directly on the predictor/pressure and indirectly through the solve.
    _, pull_values = jax.vjp(lambda z, x: coupledPressureCorrectionValues(z, x, mesh_data=mesh_data), z, x)
    grad_z, direct_x = pull_values(gradients[:5])
    residual = lambda z, x: coupledPressureCorrectionResidual(z, x, mesh_data=mesh_data)
    M = lambda r: adjoint_correction_preconditioner(r, h, mesh_data=mesh_data)
    implicit_x, converged, error = implicit_backward(residual, z, x, grad_z, M=M, return_status=True)
    grad_x = jax.tree.map(lambda direct, implicit: jnp.where(ok & converged, direct + implicit, jnp.nan), direct_x, implicit_x)
    return grad_x, None, None, None


coupledPressureCorrectionAD.defvjp(coupledPressureCorrectionForward, coupledPressureCorrectionBackward)


#==============================================================================================================
#Oliveira face momentum stage
#==============================================================================================================

@mesh_jit
def faceStageResidual(z, x, h, *, mesh_data=None):
    U, p = unpack_state(z)
    knownU, knownW, Ubc, parameters = x
    mesh_data = dict(mesh_data, parameters=parameters)
    W = faceStageVelocity(U, p, knownU, knownW, h, Ubc, mesh_data=mesh_data)
    F = jnp.sum(W*mesh_data['Sf'], axis=1)
    boundary = momentum_viscosity(jnp.zeros_like(U), Ubc, mesh_data=mesh_data)
    momentum = (lhs_operator_ars(U, h, mesh_data=mesh_data) - knownU - h*boundary + h*pressure_gradient(p, p_face_bc=mesh_data['p_bc'], mesh_data=mesh_data))
    mass = (mesh_data['face_divergence'] @ F + mesh_data['pressure_modes'] @ (mesh_data['pressure_gauge_rows'] @ p))
    return pack_state(momentum, mass)


@jax.custom_vjp
def solveFaceStageAD(x, h, guesses, mesh_data):
    knownU, knownW, Ubc, parameters = x
    mesh_data = dict(mesh_data, parameters=parameters)
    guess, Uguess, vguess = guesses
    U, p, _, _, v, ok = solveFaceStageNative(knownU, knownW, h, guess, Uguess, vguess, Ubc, mesh_data=mesh_data)
    return pack_state(U, p), v, ok


def solveFaceStageForward(x, h, guesses, mesh_data):
    z, v, ok = solveFaceStageAD(x, h, guesses, mesh_data)
    return (z, v, ok), (z, x, h, mesh_data, ok)


def solveFaceStageBackward(saved, gradients):
    z, x, h, mesh_data, ok = saved
    grad_z, _, _ = gradients
    residual = lambda z, x: faceStageResidual(z, x, h, mesh_data=mesh_data)
    M = lambda r: adjoint_fluid_preconditioner(r, h, mesh_data=mesh_data)
    grad_x, converged, error = implicit_backward(residual, z, x, grad_z, M=M, return_status=True)
    grad_x = jax.tree.map(lambda grad: jnp.where(ok & converged, grad, jnp.nan), grad_x)
    return grad_x, None, None, None


solveFaceStageAD.defvjp(solveFaceStageForward, solveFaceStageBackward)


#==============================================================================================================
#Endpoint face-pressure recovery
#==============================================================================================================

def compactPressureResidual(p, rhs, mesh_data):
    modes = mesh_data['pressure_modes']
    rows = mesh_data['pressure_gauge_rows']
    left = mesh_data['pressure_left_modes']

    if modes.shape[1]:
        reference = jnp.linalg.solve(left.T @ modes, left.T @ rhs)
        rhs = rhs - modes @ reference
    return (pressure_poisson(p, mesh_data=mesh_data) + modes @ (rows @ p) - rhs)


@jax.custom_vjp
def compactPressureAD(rhs, guess, mesh_data):
    return compactPressureNative(rhs, guess, mesh_data=mesh_data)


def compactPressureForward(rhs, guess, mesh_data):
    p, ok = compactPressureNative(rhs, guess, mesh_data=mesh_data)
    return (p, ok), (p, rhs, mesh_data, ok)


def compactPressureBackward(saved, gradients):
    p, rhs, mesh_data, ok = saved
    pressure_gradient, _ = gradients
    residual = lambda p, rhs: compactPressureResidual(p, rhs, mesh_data)
    M = lambda r: adjoint_pressure_preconditioner(r, mesh_data=mesh_data)
    rhs_gradient, converged, error = implicit_backward(residual, p, rhs, pressure_gradient, M=M, return_status=True)
    rhs_gradient = jnp.where(ok & converged, rhs_gradient, jnp.nan)
    return rhs_gradient, None, None


compactPressureAD.defvjp(compactPressureForward, compactPressureBackward)


#==============================================================================================================
#Analytical tensor derivatives
#==============================================================================================================

def expDerivative(a, b):
    distance = jnp.abs(a - b)
    divided = -jnp.expm1(-distance)/jnp.where(distance == 0., 1., distance)
    return jnp.exp(jnp.maximum(a, b))*jnp.where(distance == 0., 1., divided)


def expSecondDerivative(a, b, c):
    low = jnp.minimum(jnp.minimum(a, b), c)
    high = jnp.maximum(jnp.maximum(a, b), c)
    middle = jnp.maximum(jnp.minimum(a, b), jnp.minimum(jnp.maximum(a, b), c))
    span = high - low
    small = span <= 0.5
    direct = (expDerivative(middle, high) - expDerivative(low, middle))/jnp.where(small, 1., span)

    #Evaluate close eigenvalues using the exponential series to avoid cancellation.
    x = jnp.where(small, low - high, 0.)
    y = jnp.where(small, middle - high, 0.)
    previous = jnp.ones_like(span)
    current = x + y
    series = 0.5*previous + current/6.
    factorial = 6.
    for order in range(2, 18):
        following = (x + y)*current - x*y*previous
        previous, current = current, following
        factorial *= order + 2
        series = series + current/factorial
    return jnp.where(small, jnp.exp(high)*series, direct)


def logDerivative(mu, changePsi, value, changeValue, divided):
    second = expSecondDerivative(mu[:,:,None,None], mu[:,None,:,None], mu[:,None,None,:])
    changeExp = jnp.einsum('bikj,bik,bkj->bij', second, changePsi, value)
    changeExp = changeExp + jnp.einsum('bikj,bik,bkj->bij', second, value, changePsi)
    return (changeValue - changeExp)/divided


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


#==============================================================================================================
#Implicit polymer stage
#==============================================================================================================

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


