
# 2D Plane Poiseuille Flow

## Overview

This validation case considers steady, fully developed, pressure-driven flow of a FENE-P fluid through a two-dimensional planar channel.

The numerical velocity, conformation tensor, and polymeric stress profiles are compared against the analytical solution of Cruz, Pinho and Oliveira (2005), including a finite Newtonian solvent viscosity contribution.

## Reference

D. O. A. Cruz, F. T. Pinho, and P. J. Oliveira (2005).

*Analytical solutions for fully developed laminar flow of some viscoelastic liquids with a Newtonian solvent contribution.*

Journal of Non-Newtonian Fluid Mechanics, **132**(1–3), 28–35.

[Original Paper](https://doi.org/10.1016/j.jnnfm.2005.08.013)

[Corrigendum (2013)](https://doi.org/10.1016/j.jnnfm.2013.09.003)

## Analytical Solution

Consider a planar channel of half-height \(H\), with the streamwise direction along \(x\) and transverse direction along \(y\).

For steady, fully developed flow,

$$
\mathbf{u} = (u(y),0,0)
$$

The streamwise momentum equation reduces to

$$
\eta_s \frac{du}{dy}+\tau_{p,xy}
=G y
$$

where

$$
G=\frac{dp}{dx}<0
$$

is the imposed pressure gradient.

### FENE-P Constitutive Relations

Using the equilibrium-normalized conformation tensor,

$$
\boldsymbol{\tau}_p
=\frac{\eta_p}{\lambda}
\left(f\mathbf{C}-\mathbf{I}\right)
$$

with

$$
f=\frac{L^2-3}{L^2-\operatorname{tr}(\mathbf{C})}
$$

Define the local shear rate

$$
s(y)=\frac{du}{dy}
$$

and the auxiliary quantity

$$
q(y)=\lambda s(y).
$$

For fully developed planar flow, the analytical conformation components are

$$
C_{yy}=C_{zz}=\frac{1}{f}
$$

$$
C_{xy}=\frac{q}{f^2}
$$

$$
C_{xx}=\frac{1}{f}+\frac{2q^2}{f^3}.
$$

The Peterlin function satisfies

$$
f^2(f-1)=\frac{2q^2}{L^2}.
$$

Consequently, the nonzero polymeric stress components are

$$
\tau_{p,xy}=\eta_p\frac{s}{f}
$$

and

$$
\tau_{p,xx}=
\frac{2\eta_p\lambda s^2}{f^2}.
$$

The remaining polymeric normal stresses vanish.

### Velocity Profile

Substitution into the momentum equation gives

$$
\left(\eta_s+\frac{\eta_p}{f}\right)s=Gy.
$$

The shear rate is therefore determined from

$$
s(y)=\frac{Gy}{\eta_s+\eta_p/f(y)}
$$

together with the algebraic equation for \(f\).

The velocity profile follows from integration subject to no-slip at the channel walls:

$$
u(y)=-\int_y^H s(\xi)\,d\xi,
\qquad 0\leq y\leq H.
$$

The solution is symmetric about the channel centerline,

$$
u(-y)=u(y).
$$

These relations provide the analytical velocity, conformation, and polymeric stress profiles for comparison with the numerical solution.

## Computational Domain and Mesh

| Parameter | Value |
|---|---|
| Geometry | Two-dimensional planar channel |
| Channel length | TBD |
| Channel height | TBD |
| Mesh type | Unstructured |
| Number of cells | TBD |
| Number of faces | TBD |
| Characteristic mesh spacing | TBD |

## Physical Parameters

| Parameter | Symbol | Value |
|---|---|---|
| Density | \(\rho\) | TBD |
| Solvent viscosity | \(\eta_s\) | TBD |
| Polymer viscosity | \(\eta_p\) | TBD |
| Relaxation time | \(\lambda\) | TBD |
| Extensibility parameter | \(L^2\) | TBD |
| Solvent viscosity ratio | \(\beta=\eta_s/(\eta_s+\eta_p)\) | TBD |
| Pressure gradient | \(G\) | TBD |

## Boundary Conditions

| Boundary | Condition |
|---|---|
| Inlet | TBD |
| Outlet | TBD |
| Upper wall | No-slip |
| Lower wall | No-slip |

The analytical reference assumes fully developed flow with a constant streamwise pressure gradient.

## Numerical Setup

| Component | Method |
|---|---|
| Spatial discretization | Cell-centered finite volume |
| Gradient reconstruction | Weighted least squares |
| Time integration | ARS(2,2,2) IMEX |
| Constitutive formulation | Log-conformation FENE-P |
| Pressure-velocity coupling | Projection method |
| Time step | TBD |
| Solver tolerances | TBD |

Further implementation details are available in the repository's numerical schemes documentation.
