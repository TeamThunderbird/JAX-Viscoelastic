# Numerical schemes

JAX-Viscoelastic uses cell-centred finite volumes on supported unstructured meshes. Planar cases use the single-layer `PSEUDO_2D` option.

## Finite-volume fluxes

The divergence theorem converts each cell's divergence into a sum of outward face fluxes:

```math
\left(\nabla\cdot\mathbf{q}\right)_{\mathrm{cell}}\approx\frac{1}{V_{\mathrm{cell}}}\sum_{\mathrm{faces}}\mathbf{q}_{\mathrm{face}}\cdot\mathbf{S}_{\mathrm{face}}.
```

`V` is cell volume and `S` is the outward face-area vector. An interior face uses one shared flux, entering its two adjacent cells with opposite signs.

## Quadratic reconstruction

Weighted least squares fits a local quadratic polynomial to neighbouring cell values. Dirichlet values and Neumann derivatives enter through boundary reconstruction rows.

The fitted gradient and Hessian provide cell derivatives and reconstructed face values. Face-average reconstruction includes the face's second geometric moment. Reconstruction factors and sparse operators are assembled before timestepping.

## Advection

Select one scheme for momentum and polymer transport:

| Setting | Scheme |
| --- | --- |
| `USE_UPWIND` | First-order upwind |
| `USE_SOU` | Upstream Taylor reconstruction |
| `USE_MUSCL` | MUSCL |
| `USE_CUBISTA` | Bounded CUBISTA interpolation |

SOU and MUSCL support the optional Venkatakrishnan limiter. Momentum advection is omitted when `USE_MOMENTUM_CONVECTION=False`; polymer advection remains active.

Polymer advection transports log-conformation using the conservative face flux `F`.

## Diffusion and polymer force

Solvent diffusion uses the assembled quadratic interior operator and the unified boundary flux closure. Boundary lifts apply the prescribed values consistently with that operator.

The implicit velocity block in `momentum_viscosity` is:

```math
\frac{L_h-(1-\beta)K_h}{Re}.
```

`L_h` denotes the assembled unit-viscosity diffusion operator, not the FENE extensibility parameter. `K_h` is its companion reconstructed-gradient diffusion operator. Both approximate the velocity Laplacian and share the physical boundary flux. Their discrete difference is retained by the polymer-viscosity coupling.

`div_tau` reconstructs polymer stress at faces and sums the shared tractions `tau_face @ S_face` into each cell. It evaluates a conservative stress divergence rather than a chain-rule derivative through conformation.

## Pressure and face velocity

Ham–Iaccarino pressure correction enforces continuity using the discrete face-flux operator. Oliveira coupling supplies the independent face momentum path when `USE_OLIVEIRA=True`. Endpoint pressure is recovered from the corresponding momentum balance.

For polymer stretching, the reconstructed face velocity is adjusted to match `F`, then used in a Gauss velocity gradient. Its trace therefore agrees with the discrete flux divergence.

Closed domains use the existing pressure-reference constraint to remove the constant-pressure nullspace. Pressure systems use AMG preconditioning.

## Time integration

Transient integration uses the existing ARS(2,2,2) stage sequence.

- The linear viscous/coupling block is implicit.
- Momentum advection and polymer stress forcing use the explicit stage evaluations.
- With `USE_IMPLICIT_POLYMER=True`, polymer advection, stretching, relaxation and enabled MAD diffusion are solved implicitly at the stage velocity and face flux.
- Otherwise, polymer transport, stretching and enabled MAD diffusion are explicit, while relaxation remains implicit.

Boundary values are evaluated at the appropriate stage times. Adaptive runs use the selected CFL and conformation controls; `fixed_run` advances a prescribed timestep sequence.

## Boundaries and differentiation

Inlet, pressure-outlet, stationary-wall, moving-wall, slip, symmetry and periodic treatments use the configured boundary masks and reconstruction data. Slip and symmetry include their vector/tensor transformations.

Custom backward rules differentiate the supported implicit equations using matrix-free transposed solves. Analytical tensor derivatives handle repeated eigenvalues in the physical tensor maps. Fixed-step trajectories are used by the parameter-recovery example.

