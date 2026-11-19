# 2D Plane Poiseuille Flow

## Overview

This case verifies the solver against the exact analytical solution
for steady, fully developed planar Poiseuille flow of a FENE-P fluid.

The benchmark follows Section 3.1 of Richter, Iaccarino and
Shaqfeh (2010), with the analytical solution adapted to the
FENE-P constitutive normalization implemented in the present solver.

## Benchmark Parameters

All quantities are nondimensional.

| Parameter | Value |
|---|---:|
| Reynolds number, Re | 100 |
| Weissenberg number, Wi | 1.0 |
| Polymer extensibility, L² | 10000 |
| Solvent viscosity ratio, β | 0.9 |
| Constitutive model | FENE-P |
| Flow regime | Steady, fully developed |

## Constitutive Model

The FENE-P constitutive equation is given by

$$
\frac{\partial \mathbf{A}}{\partial t}
+\mathbf{u}\cdot\nabla\mathbf{A}
=
(\nabla\mathbf{u})\mathbf{A}
+\mathbf{A}(\nabla\mathbf{u})^T
-\frac{1}{Wi}(f\mathbf{A}-\mathbf{I})
$$

where the Peterlin function is defined as

$$
f(\mathbf{A})=
\frac{L^2-3}{L^2-\operatorname{tr}(\mathbf{A})}.
$$

This normalization ensures that the equilibrium conformation
tensor is the identity tensor.

Define the reduced polymer stress tensor as

$$
\mathbf{T}=f\mathbf{A}-\mathbf{I}.
$$

The nondimensional polymer stress contribution to the momentum
equation is then

$$
\boldsymbol{\tau}_p=
\frac{1-\beta}{Re\,Wi}\mathbf{T}.
$$

## Analytical Solution

For steady, fully developed planar Poiseuille flow,

$$
\mathbf{u}=(u(y),0,0).
$$

The reduced polymer stress components satisfy

$$
T_{22}=T_{33}=T_{13}=T_{23}=0,
$$

$$
T_{11}=2T_{12}^{2}.
$$

Combining the streamwise momentum equation with the
FENE-P constitutive equation yields the cubic equation

$$
T_{12}^{3}
+\frac{L^2}{2\beta}T_{12}
-\frac{L^2 Re\,Wi}{2\beta}
\frac{dp}{dx}y=0.
$$

The real root determines the shear stress distribution
across the channel.

The Peterlin function reduces to

$$
f=1+\frac{2T_{12}^{2}}{L^2}.
$$

The conformation tensor components are therefore

$$
A_{11}=\frac{1+2T_{12}^{2}}{f},
$$

$$
A_{12}=A_{21}=\frac{T_{12}}{f},
$$

$$
A_{22}=A_{33}=\frac{1}{f},
$$

$$
A_{13}=A_{31}=A_{23}=A_{32}=0.
$$

The analytical shear rate is

$$
\frac{du}{dy}=\frac{fT_{12}}{Wi}.
$$

Integrating the shear rate and enforcing the no-slip
condition at the channel wall gives the velocity profile

$$
u(y)=\frac{1}{Wi}\int_H^y f(s)T_{12}(s)\,ds,
$$

where H is the channel half-height.

## Computational Domain and Boundary Conditions

The computational domain is a planar channel with
its centreline at y = 0.

| Boundary | Condition |
|---|---|
| Streamwise boundaries | Periodic |
| Upper wall | No-slip velocity |
| Lower wall | No-slip velocity |
| Spanwise boundaries | Symmetry |

The flow is driven by a constant streamwise pressure gradient.

## Verification Results

### Analytical Solution Comparison

The numerical solution is compared against the exact analytical
profiles of:

- Streamwise velocity
- Streamwise conformation component A11
- Shear conformation component A12

![Analytical solution comparison](figures/Fig1_analytical.png)

**Figure 1.** Comparison of numerical and analytical solutions
for fully developed FENE-P Poiseuille flow.

### Spatial and Temporal Convergence

Systematic mesh refinement and timestep refinement studies
are performed to verify the order of accuracy of the solver.

![Order of convergence](figures/Fig2_order_convergence.png)

**Figure 2.** Spatial and temporal convergence of the numerical
solution.

Second-order spatial and temporal convergence are recovered,
consistent with the numerical discretization and the
ARS(2,2,2) IMEX Runge–Kutta time integration scheme.

## Field Data

Mesh files and numerical flow fields are provided in the
[field_data_2Dchannel](field_data_2Dchannel/) directory.

The VTU files can be visualized using ParaView.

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
