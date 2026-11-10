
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
| Reynolds number, Re | Creeping-flow limit |
| Deborah number, De | 0.5, 1.0 |
| Weissenberg number, Wi | 0.5, 1.0 |
| Solvent viscosity ratio, β | 0.5 |
| Constitutive model | Oldroyd-B |

For the square cavity, De = Wi when the same characteristic lid velocity and cavity length are used.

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

## Mesh Details

| Parameter | Value |
|---|---|
| Mesh type | Unstructured |
| Number of cells | TBD |
| Number of faces | TBD |
| Minimum cell spacing | TBD |

## Reference Comparisons

**Sousa et al. (2016), Table 4**

Steady Oldroyd-B results for a square cavity with R1 lid regularization and β = 0.5, at De = 0.5 and 1.0.

The quantities of interest are:

- Minimum normalized stream function
- Primary vortex centre coordinates
- Maximum streamwise polymeric normal stress

**Sousa et al. (2016), Figure 2**

R1 lid-velocity profile used to prescribe the moving-wall boundary condition.

The validation is restricted to the above Oldroyd-B benchmark configurations.
