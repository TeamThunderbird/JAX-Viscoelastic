
# Governing Equations

JAX-Viscoelastic solves the three-dimensional incompressible Navier–Stokes equations coupled to viscoelastic constitutive models. The primary formulation uses the Finitely Extensible Nonlinear Elastic Peterlin (FENE-P) model with a log-conformation representation.

## 1. Conservation Equations

### Continuity

For an incompressible fluid:

```math
\nabla \cdot \mathbf{u} = 0
```

### Momentum

```math
\rho\left(
\frac{\partial \mathbf{u}}{\partial t}
+
\mathbf{u}\cdot\nabla\mathbf{u}
\right)
=
-\nabla p
+
\eta_s\nabla^2\mathbf{u}
+
\nabla\cdot\boldsymbol{\tau}_p
```

where:

- $\mathbf{u}$ — velocity vector
- $p$ — hydrodynamic pressure
- $\rho$ — fluid density
- $\eta_s$ — solvent dynamic viscosity
- $\boldsymbol{\tau}_p$ — polymeric extra-stress tensor

## 2. FENE-P Constitutive Model

The FENE-P model describes the evolution of polymer configuration through the symmetric positive-definite conformation tensor $\mathbf{C}$.

### Conformation Tensor Evolution

```math
\frac{\partial\mathbf{C}}{\partial t}
+
\mathbf{u}\cdot\nabla\mathbf{C}
-
(\nabla\mathbf{u})^T\mathbf{C}
-
\mathbf{C}(\nabla\mathbf{u})
=
-\frac{1}{\lambda}
\left(f\mathbf{C}-\mathbf{I}\right)
```

### Polymeric Stress

```math
\boldsymbol{\tau}_p
=
\frac{\eta_p}{\lambda}
\left(f\mathbf{C}-\mathbf{I}\right)
```

### Peterlin Function

```math
f=
\frac{L^2-3}
{L^2-\mathrm{tr}(\mathbf{C})}
```

where:

- $\eta_p$ — polymer viscosity contribution
- $\lambda$ — polymer relaxation time
- $L$ — finite extensibility parameter
- $\mathbf{I}$ — identity tensor
- $\mathrm{tr}(\mathbf{C})$ — trace of the conformation tensor

At equilibrium:

```math
\mathbf{C}=\mathbf{I},
\qquad
f=1,
\qquad
\boldsymbol{\tau}_p=\mathbf{0}
```

The finite extensibility constraint is:

```math
\mathrm{tr}(\mathbf{C})<L^2
```

## 3. Oldroyd-B Model

The Oldroyd-B model is recovered from FENE-P in the infinite-extensibility limit:

```math
L^2\rightarrow\infty,
\qquad
f\rightarrow1
```

The constitutive equation becomes:

```math
\frac{\partial\mathbf{C}}{\partial t}
+
\mathbf{u}\cdot\nabla\mathbf{C}
-
(\nabla\mathbf{u})^T\mathbf{C}
-
\mathbf{C}(\nabla\mathbf{u})
=
-\frac{1}{\lambda}
(\mathbf{C}-\mathbf{I})
```

with polymeric stress:

```math
\boldsymbol{\tau}_p
=
\frac{\eta_p}{\lambda}
(\mathbf{C}-\mathbf{I})
```

## 4. Log-Conformation Reformulation

To improve numerical robustness at high Weissenberg numbers, the solver evolves the logarithm of the conformation tensor.

Define:

```math
\boldsymbol{\Psi}=\log(\mathbf{C})
```

The conformation tensor is reconstructed through:

```math
\mathbf{C}=\exp(\boldsymbol{\Psi})
```

### Spectral Decomposition

For a symmetric positive-definite conformation tensor:

```math
\mathbf{C}
=
\mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^{T}
```

where $\mathbf{R}$ contains orthonormal eigenvectors and $\boldsymbol{\Lambda}$ contains the positive eigenvalues.

Therefore:

```math
\boldsymbol{\Psi}
=
\mathbf{R}\log(\boldsymbol{\Lambda})\mathbf{R}^{T}
```

### Velocity-Gradient Decomposition

Following the log-conformation formulation, the velocity gradient is decomposed as:

```math
\nabla\mathbf{u}
=
\boldsymbol{\Omega}
+
\mathbf{B}
+
\mathbf{N}\mathbf{C}^{-1}
```

where:

- $\boldsymbol{\Omega}$ — antisymmetric rotational contribution
- $\mathbf{B}$ — symmetric stretching contribution, commuting with $\mathbf{C}$
- $\mathbf{N}$ — antisymmetric tensor

### Log-Conformation Transport Equation

The resulting FENE-P log-conformation equation is:

```math
\frac{\partial\boldsymbol{\Psi}}{\partial t}
+
\mathbf{u}\cdot\nabla\boldsymbol{\Psi}
-
\left(
\boldsymbol{\Omega}\boldsymbol{\Psi}
-
\boldsymbol{\Psi}\boldsymbol{\Omega}
\right)
-
2\mathbf{B}
=
\frac{1}{\lambda}
\left[
\exp(-\boldsymbol{\Psi})
-
f\mathbf{I}
\right]
```

The Peterlin function is evaluated using:

```math
f=
\frac{L^2-3}
{L^2-\mathrm{tr}(\exp(\boldsymbol{\Psi}))}
```

The polymeric stress is reconstructed as:

```math
\boldsymbol{\tau}_p
=
\frac{\eta_p}{\lambda}
\left[
f\exp(\boldsymbol{\Psi})
-
\mathbf{I}
\right]
```

## 5. Dimensionless Parameters

The principal dimensionless groups are defined using a characteristic velocity $U$, characteristic length $D$, and total zero-shear viscosity $\eta_0=\eta_s+\eta_p$.

### Reynolds Number

```math
Re=
\frac{\rho UD}{\eta_s+\eta_p}
```

### Weissenberg Number

```math
Wi=
\frac{\lambda U}{D}
```

### Solvent Viscosity Ratio

```math
\beta=
\frac{\eta_s}{\eta_s+\eta_p}
```

### Elasticity Number

```math
El=\frac{Wi}{Re}
```

The finite extensibility parameter $L$ independently controls the maximum polymer extension.

---

## References

1. Yamani, S., & McKinley, G. H. (2023). *Master curves for FENE-P fluids in steady shear flow.* Journal of Non-Newtonian Fluid Mechanics, 313, 104944. [DOI](https://doi.org/10.1016/j.jnnfm.2022.104944)

2. Richter, D., Iaccarino, G., & Shaqfeh, E. S. G. (2010). *Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers.* Journal of Fluid Mechanics, 651, 415–442. [DOI](https://doi.org/10.1017/S0022112009994083)

3. Zhang, H.-N., Li, D.-Y., Li, X.-B., Cai, W.-H., & Li, F.-C. (2017). *Numerical Simulation of Heat Transfer Process of Viscoelastic Fluid Flow at High Weissenberg Number by Log-Conformation Reformulation.* Journal of Fluids Engineering, 139(9), 091402. [DOI](https://doi.org/10.1115/1.4036592)

4. Fattal, R., & Kupferman, R. (2004). *Constitutive laws for the matrix-logarithm of the conformation tensor.* Journal of Non-Newtonian Fluid Mechanics, 123(2–3), 281–285.

