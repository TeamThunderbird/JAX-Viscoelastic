# 2D Oldroyd-B Lid-Driven Cavity Flow

## Overview

This case validates JAX-Viscoelastic against the two-dimensional lid-driven cavity benchmark of Sousa et al. (2016).

The flow is driven by a horizontally moving upper wall in a square cavity, producing a primary recirculation vortex. The benchmark examines the influence of polymer elasticity on the steady flow structure under creeping-flow conditions.

The Oldroyd-B constitutive model is recovered from the FENE-P formulation in the infinite-extensibility limit.

## Reference

Sousa, R. G., Poole, R. J., Afonso, A. M., Pinho, F. T., Oliveira, P. J., Morozov, A., & Alves, M. A. (2016).

*Lid-driven cavity flow of viscoelastic liquids.* Journal of Non-Newtonian Fluid Mechanics, **234**, 129–138.

[Original Paper](https://doi.org/10.1016/j.jnnfm.2016.03.001)

## Geometry and Parameters

The computational domain is a two-dimensional square cavity with width and height equal to unity.

| Parameter | Value |
|---|---|
| Domain | 1 × 1 |
| Aspect ratio, H/L | 1 |
| Flow regime | Creeping flow |
| Deborah number, De | 1.0 |
| Weissenberg number, Wi | 1.0 |
| Solvent viscosity ratio, β | 0.5 |
| Extensibility parameter, L | 10⁸ |
| Constitutive model | Oldroyd-B limit |
| Momentum convection | Disabled |
| Artificial polymer diffusion | None |
| Lid regularization | R1 |

Transient momentum inertia is retained during time integration, while nonlinear momentum convection is omitted.

## Boundary Conditions

### Stationary Walls

No-slip and impermeability conditions are applied at the bottom and both side walls.

```math
u = v = 0
```

### Moving Lid

The upper wall follows the regularized velocity profile R1, defined by Eq. (9) of Sousa et al. (2016).

```math
u(x,1) = 16x^2(1-x)^2
```

```math
v(x,1) = 0
```

The velocity smoothly approaches zero at both upper corners, avoiding the discontinuity associated with a uniform lid velocity.

## Numerical Method

- Cell-centred finite volume discretization on an unstructured mesh
- Quadratic weighted least-squares reconstruction
- Second-order ARS(2,2,2) IMEX Runge–Kutta time integration
- Ham–Iaccarino pressure–velocity coupling
- Oliveira momentum interpolation
- Log-conformation formulation
- Implicit constitutive integration
- GPU-accelerated algebraic multigrid preconditioning

## Validation Results

The numerical results are compared against the M3 mesh results reported by Sousa et al. (2016), Table 4, for De = 1.0, β = 0.5 and R1 lid regularization.

| Quantity | Sousa et al. (2016) | JAX-Viscoelastic | Relative Error |
|---|---:|---:|---:|
| Minimum stream function | −0.06194646 | −0.0618784 | 0.110% |
| Vortex centre, x | 0.43383522 | 0.433 | 0.193% |
| Vortex centre, y | 0.81803401 | 0.821 | 0.362% |
| Peak ln(τₓₓ*) along x = 0.5 | 7.20997426 | 7.22 | 0.139% |

All four benchmark quantities agree with the reference M3 solution to within 0.4%.

## Flow Visualization

### Velocity Magnitude

<p align="center">
  <img src="figures/LidDrivenCavity_velocity.png" width="75%">
</p>

### Pressure Field

<p align="center">
  <img src="figures/LidDrivenCavity_pressure.png" width="75%">
</p>

### Streamlines

<p align="center">
  <img src="figures/LidDrivenCavity_streamlines.png" width="75%">
</p>

## Conclusions

JAX-Viscoelastic accurately reproduces the primary vortex strength,
vortex centre location and peak streamwise polymeric normal stress
of the Oldroyd-B lid-driven cavity benchmark at De = 1.

The results demonstrate the solver's ability to capture confined
viscoelastic recirculating flows without artificial polymer diffusion.
