# 2D Plane Poiseuille Flow

## Overview

This case verifies the solver against the exact analytical solution
for steady, fully developed planar Poiseuille flow of a FENE-P fluid.

The benchmark follows Section 3.1 of Richter, Iaccarino and
Shaqfeh (2010), with the analytical solution adapted to the
constitutive formulation implemented in the present solver.

## Benchmark Parameters

All quantities are nondimensional.

| Parameter | Value |
|---|---:|
| Reynolds number, Re | 100 |
| Weissenberg number, Wi | 1.0 |
| Polymer extensibility, L² | 10000 |
| Solvent viscosity ratio, β | 0.9 |
| Streamwise pressure gradient | -1.0 |
| Channel half-height | 1.0 |
| Mesh type | Hexahedral |
| Mesh sizes | 8000, 16000, 32000, 64000 |
| Flow regime | Steady, fully developed |

## Analytical Solution

The solver uses the equilibrium-normalized FENE-P formulation,
with the Peterlin function defined as

$$
f(\mathbf{A}) = \frac{L^2-3}{L^2-\mathrm{tr}(\mathbf{A})}
$$

The analytical solution presented by Richter et al. (2010)
is adapted to account for this normalization.

The resulting cubic equation for the reduced polymer shear stress
is solved analytically using its real hyperbolic-function root.
The exact velocity and conformation tensor components are then
evaluated using the corresponding closed-form expressions.

No fitted parameters or empirical corrections are introduced.

## Boundary Conditions

| Boundary | Condition |
|---|---|
| Streamwise boundaries | Periodic |
| Upper wall | No-slip velocity |
| Lower wall | No-slip velocity |
| Spanwise boundaries | Symmetry |

The flow is driven by a constant streamwise pressure gradient.

## Results

### Analytical Solution Comparison

The numerical solution obtained on the 32,000-cell mesh is
compared against the exact analytical profiles of the streamwise
velocity and conformation tensor components at x = 5.

![Analytical solution comparison](figures/Fig1_analytical.png)

**Figure 1.** Comparison of numerical and analytical profiles
for fully developed FENE-P Poiseuille flow.

### Spatial Convergence

Spatial convergence is evaluated using four successively
refined meshes containing 8,000, 16,000, 32,000 and 64,000
hexahedral elements.

The relative L2 error is evaluated for each field using

$$
E_{\phi}=\sqrt{\frac{\sum_i w_i(\phi_i-\phi_i^{exact})^2}{\sum_i w_i(\phi_i^{exact})^2}}
$$

where the weights correspond to the transverse cell spacing.

![Spatial convergence](figures/Fig2_order_convergence.png)

**Figure 2.** Spatial convergence of the streamwise velocity
and conformation tensor components.

The numerical results exhibit second-order spatial convergence,
consistent with the spatial discretization implemented in
the solver.

## Field Data

Mesh files and numerical flow fields are available in the
[field_data_2Dchannel](field_data_2Dchannel/) directory.

## References

**Richter, D., Iaccarino, G., & Shaqfeh, E. S. G. (2010).**  
*Simulations of three-dimensional viscoelastic flows past a
circular cylinder at moderate Reynolds numbers.*  
Journal of Fluid Mechanics, 651, 415–442.

[Paper](https://doi.org/10.1017/S0022112009994083)

**Cruz, D. O. A., Pinho, F. T., & Oliveira, P. J. (2005).**  
*Analytical solutions for fully developed laminar flow of
some viscoelastic liquids with a Newtonian solvent contribution.*  
Journal of Non-Newtonian Fluid Mechanics, 132(1–3), 28–35.

[Paper](https://doi.org/10.1016/j.jnnfm.2005.08.013)
