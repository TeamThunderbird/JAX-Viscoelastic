# Timestepper

`timestepper.py` contains `timestep`, `advanceStages`, `advanceStokesStages`, `adaptive_dt` and `accept_or_reject`. The expressions below use the names in the code. Repeated `mesh_data=mesh_data` arguments are omitted.

## Stage selection and splitting

With `STOKES_FLOW=True`, `timestep` calls `advanceStokesStages`, which removes momentum inertia while retaining time-dependent polymer evolution.

Otherwise, `timestep` calls `advanceStages` when `USE_OLIVEIRA` or `USE_IMPLICIT_POLYMER` is enabled. When both switches are disabled, it uses the retained `momentum_stage` path and recovers endpoint pressure afterwards.

For the transient momentum formulation:

| Contribution | Treatment |
|---|---|
| `explicitMomentum` | Polymer force, optional momentum advection and `pressure_drive`, evaluated from already available fields |
| `momentum_viscosity` | Complete implicit velocity operator, including the quadratic polymer-viscosity coupling |
| Pressure and continuity | Solved with the current stage velocity and conservative face flux |
| `implicitPolymer` | Implicit log-conformation update with the supplied stage velocity and flux held fixed |
| `fene_stage1`, `fene_stage2` | Alternative explicit transport/stretching and optional diffusion, with implicit relaxation |

The transient fluid and polymer stages are sequential. In the implicit Stokes formulation, the fluid and polymer equations are iteratively coupled within each stage.

## ARS222 stages

The supplied coefficients and stage size are

```python
gamma = 1.0 - 1.0/jnp.sqrt(2.0)
delta = 1.0 - 1.0/(2.0*gamma)
h = gamma*dt
```

`U0`, `F0`, `Psi0` and, with Oliveira enabled, `W0` are the starting fields. `pold` is the stored stage-pressure reference. `bc0`, `bc1` and `bc2` are evaluated at `time_n`, `time_n+h` and `time_n+dt`.

### First stage

```python
E0 = explicitMomentum(U0, F0, state[14], bc0)
knownU1 = U0 + h*E0
knownW1 = W0 + h*faceAverage(E0)
```

With Oliveira enabled, `solveFaceStage` uses `knownU1`, `knownW1`, `h` and `bc1` to obtain `U1`, `p1`, `F1` and `W1`, enforcing momentum and continuity together.

With implicit polymer enabled:

```python
P0 = polymerVector(Psi0)
P1, A1, lam1, R1, H1, ok1, error1 = implicitPolymer(
    P0, P0, U1, F1, bc1, h
)
Psi1 = polymerMatrix(P1)
tau1 = tau_stress(A1, L, i)
```

`H1` is the full polymer RHS returned by this stage. Its updated stress supplies

```python
E1 = explicitMomentum(U1, F1, tau1, bc1)
viscous1 = momentum_viscosity(U1, bc1)
Gp1 = pressure_gradient(p1, p_face_bc=mesh_data['p_bc'])
```

### Second stage

```python
knownU2 = U0 + dt*(
    delta*E0 + (1. - delta)*E1 + (1. - gamma)*(viscous1 - Gp1)
)
knownW2 = W0 + dt*(
    delta*faceAverage(E0) + (1. - delta)*faceAverage(E1)
    + (1. - gamma)*faceRhs(U1, W1, p1, bc1)
)
```

`solveFaceStage` obtains `U2`, `p2`, `F2` and `W2` using the same implicit size `h` and the final boundary values `bc2`.

```python
Q2 = (1. - gamma)*p1 + gamma*p2
knownP2 = P0 + dt*(1. - gamma)*H1
P2, A2, lam2, R2, H2, ok2, error2 = implicitPolymer(
    knownP2, P1, U2, F2, bc2, h
)
Psi2 = polymerMatrix(P2)
tau2 = tau_stress(A2, L, i)
```

When implicit polymer is disabled, `fene_stage1` and `fene_stage2` supply the polymer fields instead. They evaluate explicit terms using the preceding available velocity and flux.

When Oliveira is disabled, the fluid stages use `momentum_predictor` followed by `coupled_pressure_correction`. The prescribed viscosity boundary lifts are included in each predictor. The pressure intervals are `h` for stage 1 and `dt` for stage 2.

## Stokes stages

`advanceStokesStages` retains the ARS222 polymer integration but replaces the transient momentum stages with instantaneous momentum and continuity solves.

With implicit polymer enabled, the stage equations are

```math
P_1=P_0+hH(P_1,U_1,F_1)
```

```math
P_2=P_0+(1-\gamma)dtH_1+hH(P_2,U_2,F_2)
```

`stokesPolymerStageNative` iterates between `stokesFluidStage` and the implicit polymer solve within each stage. The polymer forcing is updated using Aitken relaxation, and convergence is checked against the coupled momentum residual using `CORRECTION_RTOL`.

With implicit polymer disabled, `fene_stage1` and `fene_stage2` advance the polymer, with the instantaneous fluid balance solved using the available stage stress.

Both Oliveira and the cell-velocity pressure correction formulation are supported.

## Endpoint state

For transient momentum, `recoverFacePressure` recovers endpoint pressure after the final polymer update. Without Oliveira, `recover_pressure` supplies it instead. This pressure is distinct from the stored stage-pressure combination `Q2`.

For Stokes flow, the final stage directly supplies the endpoint velocity, pressure and conservative flux.

The returned state contains the updated velocity, endpoint pressure, conservative flux, log-conformation, conformation, stress, eigendecomposition, correction warm start, time and pressure history. Oliveira also retains `W2`.

Returned diagnostics include both polymer-stage checks, extensibility information and fluid-solve status. Failed coupled stages are included in the timestep acceptance checks.

## Adaptive timestep

`adaptive_dt` uses the current flux and conformation, the previous conformation `An_prev`, and the previous accepted timestep `dt_prev`.

### Transport limit

The code sums absolute face fluxes using `active_faces`, counting each periodic connection once. Dividing half that sum by cell volume gives the local transport rate:

```python
advection_rate_max = jnp.max(0.5*flux_sum/cell_volumes)
dt_cfl = CFL_max/jnp.maximum(cfl_rate_max, 1e-12)
```

Without elastic CFL, `cfl_rate_max` is the same rate as `advection_rate_max`.

Elastic CFL is automatically disabled when `STOKES_FLOW=True`.

With `USE_ELASTIC_CFL=True`, the wave-speed estimate is

```python
gap_cfl = jnp.maximum(L**2 - trace_cfl, eps)
f_cfl = (L**2 - 3.0)/gap_cfl
speed2 = ((1.0 - beta)/(Re*Wi))*f_cfl*(
    lam[:,-1] + 0.5*(lam[:,-1] - lam[:,0])**2/gap_cfl
)
```

`lam` contains the conformation eigenvalues stored in the state. The larger adjacent-cell speed is used on connected faces. Speed times face area is added to the absolute transport flux sum. Pseudo-2D cap faces contribute no elastic wave flux.

When elastic CFL and implicit polymer are enabled and momentum convection is disabled, the code combines the wave and implicit-solvent limits as follows:

```python
dt_elastic_damped = CFL_max*(beta/Re)/jnp.maximum(jnp.max(speed2), 1e-30)
dt_advection = CFL_max/jnp.maximum(advection_rate_max, 1e-12)
dt_cfl = jnp.minimum(dt_advection, jnp.maximum(dt_cfl, dt_elastic_damped))
```

### Polymer growth and extensibility limits

`trace` and `trace_prev` are the traces of `An` and `An_prev`:

```python
approach_rate = jnp.maximum((trace - trace_prev)/dt_prev, 0.0)
dt_fene = 0.50*jnp.min(
    jnp.maximum(trace, 3.0)/jnp.maximum(approach_rate, 1e-12)
)
gap = jnp.maximum(L**2 - trace, 1e-12)
dt_L = 0.50*jnp.min(gap/jnp.maximum(approach_rate, 1e-12))
```

`USE_CFL_DT`, `USE_FENE_DT` and `USE_EXTENSIBILITY_DT` select which proposals enter `dt_candidate`. If any are enabled:

```python
dt_new = jnp.minimum(dt_max, jnp.minimum(dt_candidate, 2.0*dt_prev))
```

If all three are disabled, `dt_new` retains the supplied `dt`, capped by `dt_max`. The function returns `dt_new`, `dt_cfl`, `dt_fene` and `dt_L`.

## Trial-state polymer checks

`accept_or_reject` compares the largest conformation eigenvalue across the domain before and after the trial:

```python
lambda_growth = lambda_new/jnp.maximum(lambda_old, 1e-12)
gap_ratio = gap_new/jnp.maximum(gap_old, 1e-12)
```

`gap_old` and `gap_new` are `L**2` minus the corresponding maximum conformation trace.

The returned `accept` requires finite growth/gap ratios and positive `gap_new`. `USE_LAMBDA_DT` additionally requires `lambda_growth <= lambda_growth_max`. `USE_GAP_RATIO_REJECTION` additionally requires `gap_ratio >= 0.25`.

The retry proposal uses

```python
lambda_reduction = 0.8*lambda_growth_max/jnp.maximum(lambda_growth, 1e-12)
gap_reduction = jnp.where(gap_ratio > 0.0, 0.8*gap_ratio/0.25, 0.25)
```

Only enabled rejection criteria enter the minimum reduction. It is clipped to `[0.1, 0.5]`; nonfinite ratios use `0.25`.

```python
dt_retry = jnp.maximum(dt_step*reduction, 1e-12)
```

The function returns `accept`, `dt_retry`, `lambda_growth` and `gap_ratio`; it does not change either state.
