
# Confined Cylinder Flow — Oldroyd-B

## Overview

This case validates JAX-Viscoelastic against the benchmark solutions of Alves, Pinho and Oliveira (2001) for inertialess viscoelastic flow past a circular cylinder confined between parallel walls.

The primary validation case is **Oldroyd-B at De = 1.0**, the highest Deborah number reported for this constitutive model in the reference.

## Reference

Alves, M. A., Pinho, F. T., & Oliveira, P. J. (2001).

*The flow of viscoelastic fluids past a cylinder: finite-volume high-resolution methods.*

Journal of Non-Newtonian Fluid Mechanics, **97**, 207–232.

[Original Paper](https://doi.org/10.1016/S0377-0257(00)00198-1)

## Geometry and Flow Parameters

The computational domain consists of a circular cylinder centred between two parallel channel walls.

The cylinder radius R and channel bulk velocity U are used as characteristic scales.

| Parameter | Value |
|---|---|
| Cylinder radius, R | 1 |
| Channel half-height, h | 2R |
| Blockage ratio, R/h | 0.5 |
| Upstream extent | 20R from cylinder centre |
| Downstream extent | 60R from cylinder centre |
| Total domain length | 80R |
| Reynolds number, Re | 0 |
| Deborah number, De | 1.0 |
| Solvent viscosity ratio, β | 0.59 |
| Constitutive model | Oldroyd-B |

Dimensionless parameters:

- De = λU/R
- β = ηₛ/(ηₛ + ηₚ)

## Boundary Conditions

- **Inlet:** Fully developed planar Poiseuille velocity profile with corresponding Oldroyd-B stresses.
- **Outlet:** Vanishing axial gradients.
- **Cylinder surface:** No-slip and impermeability.
- **Channel walls:** No-slip and impermeability.
- **Centreline:** Symmetry at y = 0.

The reference uses the upper half-domain, exploiting symmetry about the channel centreline.

## Mesh Details

The reference mesh is **M120**, with the following specifications:

| Parameter | Value |
|---|---|
| Mesh type | Non-orthogonal, block-structured |
| Number of cells | 69,600 (half-domain) |
| Minimum radial spacing, Δr/R | 0.00238 |
| Minimum tangential spacing, Δs/R | 0.00785 |
| Tangential cells around half-cylinder | 400 |

The mesh is refined around the cylinder surface and downstream wake.

The JAX-Viscoelastic implementation uses an unstructured mesh with local refinement near the cylinder and wake.

## Reference Benchmark

**Alves et al. (2001), Table 3 — Oldroyd-B, De = 1.0**

The primary validation quantity is the dimensionless cylinder drag coefficient, defined in Eq. (15) of the reference.

**Reference drag coefficient: Cd = 118.518 (M120)**

The drag coefficient is computed by integrating the total stress traction over the cylinder surface and normalising by ηU.

## Reference Figures

The following figures are available for additional qualitative comparisons:

| Figure | Comparison |
|---|---|
| Fig. 16, p. 228 | Longitudinal normal-stress contours at De = 0.9 |
| Fig. 19, p. 230 | Streamline patterns at De = 0.9 |

These are supplementary comparisons; the primary validation remains the De = 1.0 drag benchmark.

## Results

The Oldroyd-B simulation at De = 1.0 gives:

| Quantity | Value |
|---|---:|
| Reference drag coefficient | 118.560 |
| Computed drag coefficient | 118.412705 |
| Relative difference | −0.124% |

Drag is obtained by integrating pressure, solvent and polymer stress traction over the cylinder using quadratic reconstruction. The half-domain force is doubled and divided by the extrusion depth to obtain the full-cylinder drag per unit span.
