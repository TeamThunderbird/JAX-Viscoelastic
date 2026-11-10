
# 4:1 Planar Contraction — Oldroyd-B

## Overview

This case validates JAX-Viscoelastic against the benchmark solutions of Alves, Oliveira and Pinho (2003) for inertialess viscoelastic flow through an abrupt 4:1 planar contraction.

The primary validation case is **Oldroyd-B at De = 2.5**, comparing vortex characteristics, pressure loss, centreline quantities, and streamline patterns against published numerical results.

## Reference

Alves, M. A., Oliveira, P. J., & Pinho, F. T. (2003).

*Benchmark solutions for the flow of Oldroyd-B and PTT fluids in planar contractions.* Journal of Non-Newtonian Fluid Mechanics, **110**, 45–75.

[Original Paper](https://doi.org/10.1016/S0377-0257(02)00191-X)

## Geometry and Flow Parameters

The computational domain consists of an abrupt 4:1 planar contraction, with the downstream channel half-width H₂ used as the characteristic length.

| Parameter | Value |
|---|---|
| Contraction ratio | 4:1 |
| Upstream half-width, H₁ | 4H₂ |
| Downstream half-width, H₂ | 1 |
| Upstream length, L₁ | 40H₂ |
| Downstream length, L₂ | 100H₂ |
| Reynolds number, Re | 0 (creeping-flow limit) |
| Deborah number, De | 2.5 |
| Solvent viscosity ratio, β | 1/9 |
| Constitutive model | Oldroyd-B |

The dimensionless groups follow the reference definitions:

- Re = ρU₂H₂/η₀
- De = λU₂/H₂
- β = ηₛ/η₀

where U₂ is the mean downstream velocity and η₀ = ηₛ + ηₚ.

## Boundary Conditions

- **Inlet:** Fully developed planar Poiseuille velocity profile corresponding to the upstream channel flow rate, with fully developed Oldroyd-B polymer stresses.
- **Outlet:** Fully developed outflow conditions.
- **Walls:** No-slip and impermeability.
- **Centreline:** Symmetry at y = 0.

The reference computations use the upper half-domain with a symmetry boundary condition at the centreline.

## Mesh Details

The reference employs progressively refined meshes with strong cell concentration near the re-entrant corner and downstream wall.

| Parameter | Reference |
|---|---|
| Mesh | M6 |
| Number of cells | 169,392 |
| Degrees of freedom | 1,016,352 |
| Minimum spacing, Δx/H₂ | 0.0035 |

The JAX-Viscoelastic implementation uses an unstructured mesh with local refinement around the re-entrant corner and upstream recirculation region.

Actual mesh specifications will be recorded once the case is generated.

## Reference Benchmark Values

**Alves et al. (2003), Table 2 — De = 2.5, β = 1/9**

| Quantity | Reference value |
|---|---|
| Corner vortex size, X_R/H₂ | 1.077 |
| Corner vortex intensity, Ψ_R | 0.297 × 10⁻³ |
| Couette correction, C | -1.996 |
| Maximum centreline axial velocity, u_max/U₂ | 1.554 |
| Maximum centreline normal stress, τ_xx,max/(3η₀U₂/H₂) | 0.623 |

The tabulated values are the authors' benchmark estimates obtained through mesh-refinement extrapolation.

The Couette correction is defined as:

C = (Δp - Δp_fd)/(2τ_w)

where Δp_fd is the fully developed pressure-drop contribution and τ_w is the downstream fully developed wall shear stress.

## Reference Figures

The following comparisons are selected from the Oldroyd-B results of Alves et al. (2003):

| Figure | Comparison |
|---|---|
| Fig. 7, p. 56 | Streamline patterns and corner/lip vortex structure at De = 2.5 |
| Fig. 10, p. 58 | Polymer stress components and pressure contours near the re-entrant corner at De = 2.5 |

The quantitative validation uses the five benchmark quantities listed in Table 2.

## Validation Scope

This case is restricted to the Oldroyd-B model at De = 2.5.

The objectives are to reproduce the published quantitative benchmark values and compare the streamline and stress-field structures with the reference solution.

Simulation outputs and figures will be added to the corresponding `results/` and `figures/` directories after validation.
