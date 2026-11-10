
# 2D Plane Poiseuille Flow

## Overview

This case verifies the solver against the exact analytical solution for steady, fully developed planar Poiseuille flow of a FENE-P fluid.

The benchmark follows Section 3.1 of Richter, Iaccarino and Shaqfeh (2010), using the analytical solution derived by Cruz, Pinho and Oliveira (2005).

## References

**Richter, D., Iaccarino, G., & Shaqfeh, E. S. G. (2010).**  
*Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers.*  
Journal of Fluid Mechanics, 651, 415–442.

[Paper](https://doi.org/10.1017/S0022112009994083)

**Cruz, D. O. A., Pinho, F. T., & Oliveira, P. J. (2005).**  
*Analytical solutions for fully developed laminar flow of some viscoelastic liquids with a Newtonian solvent contribution.*  
Journal of Non-Newtonian Fluid Mechanics, 132(1–3), 28–35.

[Paper](https://doi.org/10.1016/j.jnnfm.2005.08.013)

## Benchmark Parameters

All quantities are nondimensional.

| Parameter | Value |
|---|---|
| Reynolds number, \(Re\) | 100 |
| Weissenberg number, \(Wi\) | 1.0 |
| Polymer extensibility, \(L^2\) | 10000 |
| Solvent viscosity ratio, \(\beta\) | 0.9 |
| Flow regime | Steady, fully developed |

## Analytical Solution

The exact analytical solution is given in Section 3.1, equations (3.1)–(3.10), of Richter et al. (2010).

The polymeric stress components satisfy

$$
\tau_{22}^{p}=\tau_{33}^{p}=\tau_{13}^{p}=\tau_{23}^{p}=0
$$

$$
(\tau_{12}^{p})^3+
\frac{L^2}{2}
\left(1+\frac{3}{L^2}+\frac{1-\beta}{\beta}\right)
\tau_{12}^{p}
-\frac{L^2 Re Wi}{2\beta}
\frac{dp}{dx}y=0
$$

$$
\tau_{11}^{p}=2(\tau_{12}^{p})^2
$$

The conformation tensor is recovered using

$$
c_{kk}=\frac{\tau_{11}^{p}+3}
{1+(\tau_{11}^{p}+3)/L^2}
$$

$$
c_{ij}=(\tau_{ij}^{p}+\delta_{ij})
\left(1-\frac{c_{kk}}{L^2}\right)
$$

The exact streamwise velocity profile is given by equation (3.6) of Richter et al. (2010), with auxiliary functions defined in equations (3.7)–(3.10).

The numerical solution is compared against the analytical profiles of:

- Streamwise velocity \(u(y)\)
- Streamwise conformation component \(c_{11}(y)\)
- Shear conformation component \(c_{12}(y)\)


## Reference Figures and Equations

### Richter, Iaccarino & Shaqfeh (2010)

[Original Paper](https://doi.org/10.1017/S0022112009994083)

**Section 3.1 — Fully Developed Channel Flow**

**Analytical Equations:**
- Eqs. (3.1)–(3.3): Polymeric stress components.
- Eqs. (3.4)–(3.5): Conformation tensor components.
- Eqs. (3.6)–(3.10): Analytical velocity profile and auxiliary functions.

**Reference Figure — Figure 3:**
- Fig. 3(a): Streamwise conformation component, c11.
- Fig. 3(b): Shear conformation component, c12.
- Fig. 3(c): Streamwise velocity profile, u(y).

**Benchmark parameters:** Re = 100, Wi = 1, L² = 10000, β = 0.9.

### Cruz, Pinho & Oliveira (2005)

[Original Paper](https://doi.org/10.1016/j.jnnfm.2005.08.013)

Original analytical solutions for fully developed viscoelastic channel flow with a Newtonian solvent contribution.


## Computational Domain and Mesh

The computational domain is a two-dimensional channel of height \(2H\), with the centerline at \(y=0\).

| Parameter | Value |
|---|---|
| Channel length | TBD |
| Channel height, \(2H\) | TBD |
| Mesh type | Unstructured |
| Number of cells | TBD |
| Number of faces | TBD |

## Boundary Conditions

| Boundary | Condition |
|---|---|
| Inlet / Outlet | Periodic |
| Upper wall | No-slip velocity |
| Lower wall | No-slip velocity |

The flow is driven by a constant streamwise pressure gradient.

The periodic boundaries represent fully developed channel flow, while the walls enforce zero velocity.

## Verification

The numerical solution is evaluated against the analytical velocity and conformation profiles.

Mesh refinement is used to assess spatial convergence, following the verification approach presented in Section 3.1 of Richter et al. (2010).
