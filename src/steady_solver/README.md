# Steady solver

`steady.py` contains the existing steady residual, linearisation, preconditioners and `initialise_steady`. It solves velocity, pressure and six symmetric log-conformation components without advancing physical time.

The expressions below use the code names. Repeated `mesh_data=mesh_data` arguments are omitted.

## Steady equations

`steady_operators` supplies `pack`, `unpack`, `evaluate`, `prepare` and `tangent`. The unknowns are `U`, `p` and `P`, where `P` contains **xx, yy, zz, xy, xz, yz** log-conformation components.

`kinematics` obtains `F` from `steadyFace` when Oliveira is enabled, otherwise from `reconstruct_F`. It passes this flux to `gradient` to obtain `G`, the velocity gradient used for polymer stretching.

The momentum coefficients are

```python
nu = float(beta/Re)
sigma = float((1 - beta)/(Re*Wi))
```

`evaluate` forms the momentum residual:

```python
ru = (
    -nu*laplacian_momentum_quadratic(U, mesh['velocity_bc_values'])
    + pressure_gradient(p, p_face_bc=mesh['p_bc'])
    - sigma*jnp.stack(div_tau(tau), axis=1)
    - pressure_drive
)
```

When `inertia=True`, it adds `convection(F, U, mesh)`, which uses the selected advection scheme. `initialise_steady` sets `inertia` from `USE_MOMENTUM_CONVECTION`.

The continuity residual is

```python
rc = (mesh['face_divergence'] @ F)/mesh['cell_volumes']
rc = rc + left @ (modes.T @ p)
```

Here `modes` and `left` are the stored pressure nullspace modes. Their contribution fixes the pressure reference when needed.

The constitutive residual is

```python
rp = -vector(K.reshape(n, 3, 3) + relax)
```

`K` is the non-relaxation spatial RHS returned by `fene_stage1(..., dt=0)[5]`: stretching minus log-conformation advection, plus optional diffusion. No physical time advance is taken. `relax` is

```text
(A inverse - f * identity)/Wi
```

Conformation, the FENE-P factor and stress use the existing polymer functions. The three residuals are packed together; the steady solution makes `ru`, `rc` and `rp` zero.

## Linearisation

`prepare` caches the current fields and local derivatives of conformation and polymer reaction with respect to `P`. These local derivatives use central differences.

`tangent` evaluates the residual response to velocity, pressure and log-conformation increments. It includes the changes in face flux, conservative-flux-based velocity gradient, polymer stress and advection. Advection and face-velocity derivatives use JAX directional derivatives. Optional diffusion is held fixed in this linearisation; its full value remains in `evaluate`.

`buildSteadyMatrix` can assemble this same tangent into a sparse matrix. It groups independent directions using the operator connectivity and sparse colouring. It does not replace the residual equations.

## Steady face flux

`buildSteadyFlux` separates the linear velocity and pressure contributions to the steady Oliveira flux. Its returned matrices are

```text
steadyVelocityFlux
steadyPressureFlux
steadyVelocityDivergence
steadyPressureDivergence
```

The divergence matrices are the corresponding flux matrices multiplied by `face_divergence`. Prescribed boundary values remain in `steadyFace`.

`build_coupled_steady_flux` performs the same assembly using the coupled face momentum blocks. Slip and symmetry faces retain zero normal flux.

`steady_csr` converts the existing device sparse arrays to SciPy CSR storage for CPU assembly and factorisation.

## Preconditioners

`steady_preconditioner` uses `steadyPreconditioner` for Oliveira or coupled velocity boundaries. Otherwise it retains the componentwise fluid solve.

The fluid preconditioner combines velocity diffusion, pressure gradient and the matching continuity operator. The polymer preconditioner combines first-order upwind transport, the local reaction derivative and the current `shift`. This upwind approximation is used only for preconditioning; the residual retains the selected advection scheme.

Existing pressure compatibility projections, reference rows and sparse LU solves are retained.

## Steady iteration

`initialise_steady` first prepares the steady flux matrices when required. If the initial log-conformation is zero, it forms the existing Stokes initial guess using the same velocity boundary contributions, pressure gradient and continuity closure.

Each iteration evaluates `ru`, `rc` and `rp`. Convergence requires the largest absolute component in each residual to be below `tol`.

The correction equation used by GMRES is

```text
problem['tangent'](dx, data, m) + shift * mass(dx) = -r
```

`mass` retains velocity and log-conformation increments and sets the pressure component to zero. The initial `shift` comes from the local reaction derivative and `1/Wi`. After an accepted step, it is multiplied by the new-to-old residual norm ratio.

The line search halves `alpha` until the shifted residual decreases and the trial conformation has finite positive eigenvalues and trace below `L**2`. Linear solve accuracy is checked against the actual correction equation using the existing settings.

On convergence, the function returns the standard state layout, including the conservative flux and, when enabled, the steady Oliveira face velocity. Physical time is retained and the stored timestep is zero.

