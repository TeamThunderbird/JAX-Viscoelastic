# Governing equations

JAX-Viscoelastic solves incompressible momentum and continuity equations coupled to FENE-P polymer conformation. The equations below are nondimensional and use the code's conformation tensor `A`.

## Reference scales

Velocity and length are scaled by the chosen reference velocity and length. The principal parameters are:

```math
Re=\frac{\rho\,U_{\mathrm{ref}}\,\ell_{\mathrm{ref}}}{\eta_s+\eta_p},\qquad Wi=\frac{\lambda\,U_{\mathrm{ref}}}{\ell_{\mathrm{ref}}},\qquad \beta=\frac{\eta_s}{\eta_s+\eta_p}.
```

Here `rho` is density, `lambda` is polymer relaxation time, and `eta_s` and `eta_p` are the solvent and polymer viscosities. Pressure is scaled by the reference dynamic pressure. Mesh coordinates, prescribed velocities and dimensionless parameters must use consistent reference scales.

## Continuity and momentum

Velocity `u` and pressure `p` satisfy:

```math
\nabla\cdot\mathbf{u}=0.
```

The code stores the polymer stress shape as `tau = f*A - I`. Its coefficient is applied in momentum:

```math
\frac{\partial\mathbf{u}}{\partial t}+\mathbf{u}\cdot\nabla\mathbf{u}=-\nabla p+\frac{\beta}{Re}\nabla^2\mathbf{u}+\frac{1-\beta}{Re\,Wi}\nabla\cdot\boldsymbol{\tau}+\mathbf{b}.
```

`b` is the optional imposed pressure-gradient forcing. Setting `USE_MOMENTUM_CONVECTION=False` removes momentum advection but retains the time derivative.

## Polymer conformation

`A` is symmetric positive definite. Define the velocity gradient by `G[i,j] = du[i]/dx[j]`. The conformation equation is:

```math
\frac{\partial\mathbf{A}}{\partial t}+\mathbf{u}\cdot\nabla\mathbf{A}=\mathbf{G}\mathbf{A}+\mathbf{A}\mathbf{G}^{T}-\frac{f\mathbf{A}-\mathbf{I}}{Wi}+\mathbf{D}_A.
```

The terms describe advection, stretching, relaxation and optional conformation diffusion.

For FENE-P:

```math
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf{A})},\qquad \boldsymbol{\tau}=f\mathbf{A}-\mathbf{I}.
```

`L` is the extensibility parameter, and `tr(A)` is the conformation trace. Admissible states satisfy `tr(A) < L²`. At equilibrium, `A = I`, `f = 1` and `tau = 0`.

The Oldroyd-B limit is recovered as `L` tends to infinity, giving `f = 1`.

## Log-conformation

The solver evolves `Psi`, the symmetric logarithm of conformation:

```math
\boldsymbol{\Psi}=\log\mathbf{A},\qquad \mathbf{A}=\exp\boldsymbol{\Psi}.
```

Stretching, relaxation and optional diffusion are evaluated in log-conformation form. The relaxation contribution is:

```math
\frac{\exp(-\boldsymbol{\Psi})-f\mathbf{I}}{Wi}.
```

## Optional MAD diffusion

When enabled, the conformation contribution is:

```math
\mathbf{D}_A=\kappa\nabla^2\mathbf{A}.
```

The local coefficient is:

```math
\kappa=\frac{\beta}{Re\,Sc}\frac{Q}{\max Q},\qquad Q=\sum_{i,j}\left\|\nabla A_{ij}\right\|.
```

`Q` measures local conformation gradients, and `max Q` is its maximum over cells. The coefficient is zero when that maximum is zero. `Sc` controls diffusion strength. With `ENABLE_DIFFUSION=False`, this contribution is omitted.
