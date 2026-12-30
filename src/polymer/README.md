# Polymer and log-conformation

`polymer.py` contains the conformation transport equation, log-conformation formulation, polymer stress and implicit polymer solve.

## Conformation tensor

The solver stores the logarithm of the conformation tensor:

$$
\boldsymbol{\Psi}=\log\mathbf A,\qquad\mathbf A=\exp\boldsymbol{\Psi}.
$$

`polymerMatrix` and `polymerVector` convert between a symmetric tensor and its six independent components: **xx, yy, zz, xy, xz, yz**.

`polymerValues` recovers `A`, its eigenvalues and eigenvectors from log-conformation. `matrix_exp_3x3` evaluates the matrix exponential for one tensor.

## Polymer equation

The conformation equation is

```math
\frac{\partial \mathbf A}{\partial t}+\mathbf u\cdot\nabla\mathbf A=(\nabla\mathbf u)\mathbf A+\mathbf A(\nabla\mathbf u)^T-\frac{f\mathbf A-\mathbf I}{Wi}+\mathbf D_A.
```

The terms represent advection, stretching, relaxation and optional diffusion.

### Advection

`polymerAdvection` transports log-conformation using the selected advection scheme and the conservative face flux `F`.

The divergence theorem gives

```math
(\nabla\cdot(\mathbf u\boldsymbol{\Psi}))_{\mathrm{cell}}=\frac{1}{V_{\mathrm{cell}}}\sum_{\mathrm{faces}}F_{\mathrm{outward}}\boldsymbol{\Psi}_{\mathrm{face}}.
```

Face values use the configured polymer boundary conditions.

### Stretching

`polymerStretch` evaluates stretching in log-conformation variables using the velocity gradient returned by `gradient`.

The calculation is performed in the conformation eigenbasis and rotated back afterward. `log_stretch_pair` handles the off-diagonal terms and coincident eigenvalues.

### Relaxation

Relaxation in log-conformation variables is

$$
\frac{\mathbf A^{-1}-f\mathbf I}{Wi}.
$$

`polymerReaction` combines stretching and relaxation. `polymerRhs` adds these contributions, subtracts advection and includes optional diffusion.

## FENE-P stress

`tau_stress` calculates

$$
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf A)},\qquad\boldsymbol{\tau}=f\mathbf A-\mathbf I.
$$

`L` controls finite extensibility. The denominator is bounded below by `eps`.

At equilibrium, $\mathbf A=\mathbf I$ and polymer stress is zero. Large `L` gives the Oldroyd-B limit.

The momentum equation applies the separate coefficient

$$
\frac{1-\beta}{Re\,Wi}.
$$

For Stokes flow, `Re` is set to unity following removal of momentum inertia.

## Polymer stress divergence

`div_tau` calculates polymer stress from the conformation tensor and linearly interpolates it to connected faces using `interp_weight`.

A single face stress is shared by the owner and neighbour cells.

The divergence theorem gives the polymer force:

```math
(\nabla\cdot\boldsymbol{\tau})_{\mathrm{cell}}=\frac{1}{V_{\mathrm{cell}}}\sum_{\mathrm{faces}}\boldsymbol{\tau}_{\mathrm{face}}\mathbf S_{\mathrm{outward}}.
```

`Sf` contains the oriented face area vectors. `face_divergence` sums the face tractions with opposite signs for the owner and neighbour. Internal contributions therefore cancel in the global force balance.

At prescribed material boundaries, face stress is calculated from `A_bc`. Other boundaries use the owner-cell stress.

Symmetry uses the existing tensor reflection treatment. Pseudo-2D excludes the extrusion-direction contribution.

## Implicit polymer solve

With `USE_IMPLICIT_POLYMER=True`, `implicitPolymer` solves

```math
\boldsymbol{\Psi}_{\mathrm{stage}}-\boldsymbol{\Psi}_{\mathrm{known}}-h\,\mathbf{RHS}(\boldsymbol{\Psi}_{\mathrm{stage}})=0.
```

The timestepper supplies the known tensor and stage size `h`. Velocity, velocity gradient and face flux remain fixed during each individual polymer solve.

With `STOKES_FLOW=True`, the implicit polymer solve is embedded within the iterative fluid-polymer coupling at each ARS222 stage.

Picard iterations update the transport linearisation and optional diffusion contribution. Inner Newton iterations use right-preconditioned GMRES with local reaction blocks.

`polymerJacobian` constructs the local 6×6 reaction Jacobian using the analytical JVP of `polymerReaction`. Both stretching and relaxation derivatives are evaluated analytically.

The line search checks residual reduction, finite positive conformation eigenvalues and trace below `L²`. Convergence uses `POLYMER_ATOL` and `POLYMER_RTOL`; iteration limits use `POLYMER_MAX_PICARD` and `POLYMER_MAX_NEWTON`.

## Explicit-transport option

With `USE_IMPLICIT_POLYMER=False`, `fene_stage1` and `fene_stage2` evaluate advection, stretching and optional diffusion explicitly, while relaxation remains implicit.

Both stages use the supplied ARS222 coefficients. `implicit_log_relaxation` solves the local relaxation equation for the log-conformation eigenvalues and reconstructs the updated tensor.

## Optional MAD diffusion

`MAD_diffusion` calculates `Q` by summing the gradient magnitudes of the nine conformation components.

The local diffusion coefficient is

$$
\kappa=kMAD\,\frac{Q}{\max Q},
$$

with $\kappa=0$ when $\max Q=0$.

The conformation contribution is

$$
\mathbf D_A=\kappa\nabla^2\mathbf A.
$$

`laplacian_A` evaluates the Laplacian. The result is transformed into log-conformation variables in the conformation eigenbasis.

Setting `kMAD=0` disables this contribution.
