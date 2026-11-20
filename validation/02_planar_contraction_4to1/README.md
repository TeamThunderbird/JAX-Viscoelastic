
# 4:1 Planar Contraction — Oldroyd-B

## Overview

This case validates JAX-Viscoelastic against the benchmark solutions of Alves, Oliveira and Pinho (2003) for Oldroyd-B flow through an abrupt 4:1 planar contraction.

The validation considers **De = 3.0**, the highest Deborah number reported for Oldroyd-B in the reference.

## Reference

Alves, M. A., Oliveira, P. J., & Pinho, F. T. (2003).

*Benchmark solutions for the flow of Oldroyd-B and PTT fluids in planar contractions.* Journal of Non-Newtonian Fluid Mechanics, **110**, 45–75.

[Original Paper](https://doi.org/10.1016/S0377-0257(02)00191-X)

## Geometry and Flow Parameters

| Parameter | Value |
|---|---|
| Contraction ratio | 4:1 |
| Upstream half-width, H₁ | 4H₂ |
| Downstream half-width, H₂ | 1 |
| Upstream length, L₁ | 40H₂ |
| Downstream length, L₂ | 100H₂ |
| Reynolds number, Re | Creeping-flow steady limit |
| Deborah number, De | 3.0 |
| Solvent viscosity ratio, β | 1/9 |
| Constitutive model | Oldroyd-B |

The characteristic scales are the downstream half-width H₂ and mean downstream velocity U₂.

## Boundary Conditions

- **Inlet:** Fully developed planar Poiseuille velocity and polymer conformation.
- **Outlet:** Outflow boundary conditions.
- **Walls:** No-slip and impermeability.
- **Centreline:** Symmetry at y = 0.

## Mesh Details

| Parameter | Alves M5 | JAX-Viscoelastic |
|---|---:|---:|
| Number of cells | 84,512 | 81,375 |
| Minimum spacing, Δx/H₂ | 0.0050 | — |
| Mesh type | Structured | Unstructured |

The De = 3 benchmark was obtained using meshes M1–M5, with Richardson extrapolation to estimate mesh-independent values.

## Benchmark Comparison

**Alves et al. (2003), Table 2 — Oldroyd-B, De = 3.0, β = 1/9**

| Quantity | JAX-Viscoelastic | Alves benchmark | Relative error |
|---|---:|---:|---:|
| Corner vortex length, X_R/H₂ | 0.965729 | 0.973 | 0.747% |
| Vortex intensity, Ψ_R | 0.211355 × 10⁻³ | 0.207 × 10⁻³ | 2.104% |
| Couette correction, C | -2.552296 | -2.501 | 2.051% |
| Maximum centreline velocity, u_max/U₂ | 1.566656 | 1.562 | 0.298% |
| Maximum centreline normal stress, τ_xx,max/(3η₀U₂/H₂) | 0.660721 | 0.638 | 3.561% |

The reference values are Richardson-extrapolated estimates. Alves et al. report M5 discretization errors of 0.6%, 9.0%, and 0.7% for X_R, Ψ_R, and C, respectively.

The vortex quantities are estimated from the interpolated velocity field, while the Couette correction is obtained from pressure-profile fits.

## Streamline Visualization

![Oldroyd-B contraction vortex](figures/contraction_vortex.png)

*Figure 1. Streamlines for Oldroyd-B flow at De = 3.0.*

## Validation Summary

All five quantities agree with the extrapolated Alves benchmarks to within 3.6%. The vortex length, vortex intensity, and maximum centreline velocity show particularly close agreement.

