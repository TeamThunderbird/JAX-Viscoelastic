"""Shared implicit-adjoint and analytical tensor derivative operations."""
import jax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres

def implicit_backward(residual, z, x, g, M=None, *, return_status=False):
    #Differentiate the converged equation, rather than its solver iterations.
    _, pull_z = jax.vjp(lambda z: residual(z, x), z)
    inverse = (lambda cached_velocity_correction: cached_velocity_correction) if M is None else M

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

