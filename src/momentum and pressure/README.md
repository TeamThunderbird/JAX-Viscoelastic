# Momentum, Pressure and Time Integration

The equations below use the function and variable names in the code. Repeated `mesh_data=mesh_data` arguments are omitted for readability.

## Explicit and implicit terms

| Term | Treatment |
|---|---|
| Polymer force in `explicitMomentum` | Explicit in the momentum stages, using the already available `tau` |
| Momentum advection | Explicit; included only when `USE_MOMENTUM_CONVECTION=True` |
| `pressure_drive` | Explicit forcing |
| Complete `momentum_viscosity` operator | Implicit in the current velocity |
| Pressure and continuity | Solved together with the current stage velocity and face flux |
| Polymer advection, stretching and relaxation with `USE_IMPLICIT_POLYMER=True` | Implicit in log-conformation, with the stage velocity and flux held fixed |
| Polymer with `USE_IMPLICIT_POLYMER=False` | Explicit advection/stretching and optional diffusion; implicit relaxation |

The table above describes the transient momentum formulation
(`STOKES_FLOW=False`). Momentum and polymer solves are performed
sequentially. With `STOKES_FLOW=True` and
`USE_IMPLICIT_POLYMER=True`, the momentum and polymer equations
are iteratively coupled within each implicit stage.

## Momentum right-hand sides

`explicitMomentum` starts with the polymer force:

```python
value = ((1. - beta)/(Re*Wi))*jnp.stack(div_tau(tau), axis=1)
```

When momentum convection is enabled, it subtracts the selected `divergence_advection` of `U` using `F`. It then adds `pressure_drive`.

`momentum_viscosity` evaluates the existing quadratic coupling:

```python
K = jnp.stack(
    [mesh_data['velocity_operators_gpu'][j]['K'] @ U[:,j]
     + mesh_data['velocity_operators_gpu'][j]['KB'] @ Ubc[:,j]
     for j in range(3)], axis=1
)
```

Coupled boundaries add `velocity_boundary_value(U, Ubc, 'K')`. The returned value is

```python
(laplacian_momentum_quadratic(U, Ubc) - (1. - beta)*K)/Re
```

`laplacian_momentum_quadratic` includes its own boundary contributions. The complete expression is implicit; there is no explicit subtraction of `K` in `explicitMomentum`.

`lhs_operator_ars` uses zero boundary values to apply the homogeneous stage operator:

```python
U_stage - dt_stage*momentum_viscosity(U_stage, z)
```

Here `z` is a zero face-velocity array. `solveFaceStage` adds the prescribed boundary contribution separately using `momentum_viscosity(jnp.zeros_like(Uguess), Ubc)`.

## ARS222 timestep

`timestep` calls `advanceStages` when either `USE_OLIVEIRA` or `USE_IMPLICIT_POLYMER` is enabled. The coefficients and implicit stage size are

```python
gamma = 1.0 - 1.0/jnp.sqrt(2.0)
delta = 1.0 - 1.0/(2.0*gamma)
h = gamma*dt
```

`U0`, `F0`, `Psi0` and, with Oliveira enabled, `W0` are the starting fields. `pold` is the stored stage-pressure reference. Boundary values are evaluated at `time_n`, `time_n+h` and `time_n+dt` as `bc0`, `bc1` and `bc2`.

### Stage 1

For the Oliveira path, the known momentum histories are

```python
E0 = explicitMomentum(U0, F0, state[14], bc0)
knownU1 = U0 + h*E0
knownW1 = W0 + h*faceAverage(E0)

U1, p1, F1, W1, v1, okFluid1 = solveFaceStage(
    knownU1, knownW1, h, pold, U0, state[18], bc1
)
```

This solves viscosity, pressure and continuity at stage 1. With implicit polymer enabled, the polymer is then advanced using that stage velocity and flux:

```python
P0 = polymerVector(Psi0)
P1, A1, lam1, R1, H1, ok1, error1 = implicitPolymer(
    P0, P0, U1, F1, bc1, h
)
Psi1 = polymerMatrix(P1)
tau1 = tau_stress(A1, L, i)
```

`H1` is the full polymer RHS returned by the converged stage solve. The stage-1 fields supply

```python
E1 = explicitMomentum(U1, F1, tau1, bc1)
viscous1 = momentum_viscosity(U1, bc1)
Gp1 = pressure_gradient(p1, p_face_bc=mesh_data['p_bc'])
```

### Stage 2

The second-stage known histories are

```python
knownU2 = U0 + dt*(
    delta*E0 + (1. - delta)*E1 + (1. - gamma)*(viscous1 - Gp1)
)
knownW2 = W0 + dt*(
    delta*faceAverage(E0) + (1. - delta)*faceAverage(E1)
    + (1. - gamma)*faceRhs(U1, W1, p1, bc1)
)

U2, p2, F2, W2, v2, okFluid2 = solveFaceStage(
    knownU2, knownW2, h, pold, U1, v1, bc2
)
Q2 = (1. - gamma)*p1 + gamma*p2
```

The current stage again solves viscosity, pressure and continuity implicitly. The polymer stage uses

```python
knownP2 = P0 + dt*(1. - gamma)*H1
P2, A2, lam2, R2, H2, ok2, error2 = implicitPolymer(
    knownP2, P1, U2, F2, bc2, h
)
Psi2 = polymerMatrix(P2)
tau2 = tau_stress(A2, L, i)
```

`implicitPolymer` solves `P - known - h*polymerRhs(P, F, GradU) = 0`. Its velocity and flux are fixed at the supplied stage values. Optional diffusion is updated in the outer Picard iterations and held fixed within each inner Newton solve.

When implicit polymer is disabled, `fene_stage1` and `fene_stage2` supply the polymer fields instead. Their explicit contributions use the preceding available velocity and flux; their relaxation remains implicit.

When Oliveira is disabled, `advanceStages` uses `momentum_predictor` and `coupled_pressure_correction` instead of `solveFaceStage`. Both stages retain the same explicit force weights and implicit size `h`; the pressure correction uses `pressure_step=h` in stage 1 and `pressure_step=dt` in stage 2. When both switches are disabled, `timestep` uses the retained `momentum_stage` path.

## Stokes flow

With `STOKES_FLOW=True`, both the momentum time derivative and
momentum convection are removed. The polymer evolution remains
time-dependent.

`stokesFluidStage` solves the instantaneous momentum balance
and continuity:

$$
0 = -\nabla p + \beta\nabla^2\mathbf{U} + \frac{1-\beta}{Wi}\nabla\cdot\boldsymbol{\tau}
$$

$$
\nabla\cdot\mathbf{U}=0
$$

The existing discrete stress-velocity stabilisation is retained.
With Oliveira enabled, `steadyFace` supplies the algebraic face
momentum balance. Otherwise, the cell-velocity pressure correction
formulation is used.

`advanceStokesStages` advances the polymer using ARS222. With
implicit polymer enabled, `stokesPolymerStageNative` iterates
between the fluid and polymer solves within each stage until
the coupled momentum residual satisfies `CORRECTION_RTOL`.

The polymer forcing is updated between successive iterations
using Aitken relaxation.

With implicit polymer disabled, the fluid balance is solved
using the available stage polymer stress.

## Oliveira face momentum

`W` is the independent face velocity. Its conservative volume flux is

```python
F = jnp.sum(W*mesh_data['Sf'], axis=1)
```

`buildFaceMomentum` prepares `momentumDiagonal` from the negative diagonal of the velocity Laplacian divided by `Re`. It interpolates this to `faceDiagonal`. Tilted coupled boundaries retain their 3×3 blocks.

`faceWeighted(U)` applies the face momentum coefficient to `faceAverage(U)`. `face_drag(W)` applies that coefficient to `W`. The implicit face RHS is exactly

```python
viscous = momentum_viscosity(U, Ubc)
value = faceAverage(viscous) + faceWeighted(U)
value = value - face_drag(W) - facePressure(p, mesh_data['p_bc'])
```

This is `faceRhs`. Explicit force interpolation is added separately through `knownW1` and `knownW2` above.

`faceStageVelocity` combines the histories with the current cell velocity and pressure:

```python
value = knownW - faceAverage(knownU)
value = value + faceAverage(U) + h*faceWeighted(U)
Gp = pressure_gradient(p, p_face_bc=mesh_data['p_bc'])
value = value - h*(facePressure(p, mesh_data['p_bc']) - faceAverage(Gp))
W = faceBoundary(face_solve(value, h, 1.0), Ubc)
```

`face_solve` solves the diagonal or coupled face momentum system. `faceBoundary` applies prescribed components and zero normal velocity at slip/symmetry faces. `prepareState` prepares face history consistent with the stored flux. `steadyFace` evaluates the steady face balance.

## Ham pressure correction and continuity

`facePressure` starts with `average`, the adjacent-cell average of `pressure_gradient(p)`. `normal` is the Ham pressure face flux from `pressure_face_matrix`, including `pressure_face_boundary` when boundary pressure is supplied. It returns

```python
average + d*((normal - jnp.sum(average*sf, axis=1))
             /jnp.sum(sf*d, axis=1))[:,None]
```

Here `sf` is `Sf`, and `d` is the centre-to-centre displacement internally or owner-to-face displacement at a boundary. The expression makes the normal component match the Ham pressure flux.

`solveFaceStage` checks the actual stage equations:

```python
momentum = lhs_operator_ars(U, h) - known + h*pressure_gradient(
    p, p_face_bc=mesh_data['p_bc']
)
mass = mesh_data['face_divergence'] @ F
```

`known` includes the stage boundary lift. `faceCorrection` and `faceCorrectionBatch` solve increments for these residuals. The updates are

```python
U = U + h*(dv - pressure_gradient(phi))
p = normalise_pressure(p + phi)
```

The solver reevaluates `W` and `F` from `faceStageVelocity`. Both momentum and continuity must converge.

The retained cell-velocity correction path updates its flux using

```python
F_new = F_pred + h*velocity_flux_linear(dU_viscous)
F_new = F_new - h*(mesh_data['pressure_face_matrix'] @ phi)
p_new = normalise_pressure(p_guess + (h/pressure_dt)*phi)
```

`pressure_dt` is the supplied `pressure_step`, or `h` when none is supplied. `reconstruct_F` provides the same pressure-flux update. Without a pressure increment, it reconstructs velocity flux and adds the prescribed velocity-boundary contribution.

## Endpoint pressure and linear solves

After stage 2, `recoverFacePressure` uses `U2`, `F2`, `W2` and `tau2` to recover pressure at `time_n+dt`. It includes the time derivative of prescribed face velocity and the prescribed-pressure lift. This endpoint pressure is stored separately from `Q2`, the stage-pressure combination.

Without Oliveira, `recover_pressure` uses the cell momentum and continuity equations. It retains the existing continuity check, roundoff-based projection decision and boundary time-derivative contributions. `endpoint_pressure` returns the stored endpoint pressure when available.

Momentum and coupled corrections use GMRES with the existing multigrid preconditioners. `pressure_poisson` applies `pressure_poisson_matrix`; `compactPressure` checks its true residual. Cell pressure recovery uses its configured AMG or cached direct solve. Nullspace projection, pressure references, tolerances and correction-batch limits are unchanged.
