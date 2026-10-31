
# JAX-Viscoelastic

### A High-Order, GPU-Accelerated 3D Viscoelastic Flow Solver in JAX

JAX-Viscoelastic is a three-dimensional computational fluid dynamics (CFD) solver developed in Python using [JAX](https://github.com/jax-ml/jax). The project focuses on high-fidelity numerical simulation of incompressible viscoelastic flows, combining high-order spatial discretization, implicit-explicit time integration, and log-conformation methods for polymeric fluid dynamics.

The solver is designed to investigate complex flow phenomena involving fluid inertia, polymer elasticity, and nonlinear constitutive behavior, particularly in configurations involving flow separation, vortex shedding, and elastic instabilities.

By leveraging JAX's just-in-time compilation, automatic differentiation capabilities, and accelerator support, the project also provides a foundation for future applications in inverse modeling, parameter estimation, and physics-informed optimization.

> **Development status:** The solver is under active development. Numerical verification, temporal convergence studies, and literature benchmark comparisons are ongoing.

---

## 1. Physics and Governing Equations

The solver models incompressible flow of dilute polymer solutions using the conservation equations for mass and momentum, coupled to a viscoelastic constitutive equation.

The primary constitutive model is the **Finitely Extensible Nonlinear Elastic Peterlin (FENE-P)** model, which captures nonlinear polymer stretching and finite chain extensibility.

The formulation follows the equilibrium-normalized conformation tensor convention described by Yamani and McKinley (2023).

### 1.1 Conservation of Mass

For an incompressible fluid:

```math
\nabla \cdot \mathbf{u} = 0
```

where $\mathbf{u}$ is the three-dimensional velocity field.

### 1.2 Conservation of Momentum

The incompressible momentum equation is:

```math
\rho \left(
\frac{\partial \mathbf{u}}{\partial t}
+
\mathbf{u} \cdot \nabla \mathbf{u}
\right)
=
-\nabla p
+
\eta_s \nabla^2 \mathbf{u}
+
\nabla \cdot \boldsymbol{\tau}_p
```

where:

- $\rho$ is the fluid density.
- $\mathbf{u}$ is the velocity vector.
- $p$ is the hydrodynamic pressure.
- $\eta_s$ is the solvent dynamic viscosity.
- $\boldsymbol{\tau}_p$ is the extra polymeric stress tensor.

The polymer stress introduces an additional nonlinear coupling between the fluid momentum and polymer microstructure.

### 1.3 FENE-P Constitutive Model

The FENE-P model describes polymer molecules as finitely extensible nonlinear elastic dumbbells.

Their configuration is represented by the symmetric conformation tensor $\mathbf{C}$, which describes the ensemble-averaged polymer extension and orientation.

The conformation tensor evolves according to:

```math
\frac{\partial \mathbf{C}}{\partial t}
+
\mathbf{u} \cdot \nabla \mathbf{C}
-
(\nabla \mathbf{u})^T \cdot \mathbf{C}
-
\mathbf{C} \cdot \nabla \mathbf{u}
=
-\frac{1}{\lambda}
\left[
f(\operatorname{tr}\mathbf{C})\mathbf{C}
-
\mathbf{I}
\right]
```

The extra polymeric stress is:

```math
\boldsymbol{\tau}_p
=
\frac{\eta_p}{\lambda}
\left[
f(\operatorname{tr}\mathbf{C})\mathbf{C}
-
\mathbf{I}
\right]
```

The Peterlin function is defined as:

```math
f(\operatorname{tr}\mathbf{C})
=
\frac{L^2-3}
{L^2-\operatorname{tr}(\mathbf{C})}
```

where:

- $\lambda$ is the polymer relaxation time.
- $\eta_p$ is the polymer contribution to the zero-shear viscosity.
- $L$ is the finite extensibility parameter.
- $\mathbf{I}$ is the identity tensor.
- $\operatorname{tr}(\mathbf{C})$ is the trace of the conformation tensor.

The equilibrium configuration satisfies:

```math
\mathbf{C}_{eq}=\mathbf{I}
```

Consequently:

```math
f(\operatorname{tr}\mathbf{C}_{eq})=1
```

and the polymer stress vanishes at equilibrium.

Finite extensibility requires:

```math
\operatorname{tr}(\mathbf{C})<L^2
```

Unlike the Oldroyd-B model, FENE-P incorporates nonlinear spring stiffening as the polymer approaches its maximum extension.

### 1.4 Oldroyd-B Limit

The Oldroyd-B constitutive model is recovered in the infinite-extensibility limit:

```math
L^2 \rightarrow \infty
```

such that:

```math
f(\operatorname{tr}\mathbf{C}) \rightarrow 1
```

The conformation equation reduces to:

```math
\frac{\partial \mathbf{C}}{\partial t}
+
\mathbf{u}\cdot\nabla\mathbf{C}
-
(\nabla\mathbf{u})^T\cdot\mathbf{C}
-
\mathbf{C}\cdot\nabla\mathbf{u}
=
-\frac{1}{\lambda}(\mathbf{C}-\mathbf{I})
```

with polymer stress:

```math
\boldsymbol{\tau}_p
=
\frac{\eta_p}{\lambda}
(\mathbf{C}-\mathbf{I})
```

This provides a useful limiting case for constitutive-model verification.

---

## 2. Log-Conformation Reformulation

Numerical simulation of viscoelastic flows becomes particularly challenging at high Weissenberg numbers due to the rapid growth of polymer stresses and the requirement that the conformation tensor remain symmetric positive definite.

To improve numerical robustness, the solver employs the **log-conformation reformulation**, in which the logarithm of the conformation tensor is evolved instead of the conformation tensor itself.

### 2.1 Logarithmic Representation

Define:

```math
\boldsymbol{\Psi}=\log(\mathbf{C})
```

The conformation tensor is reconstructed through:

```math
\mathbf{C}=\exp(\boldsymbol{\Psi})
```

For a symmetric log-conformation tensor, this reconstruction preserves the symmetric positive-definite structure of $\mathbf{C}$.

The eigenvalue decomposition is:

```math
\mathbf{C}
=
\mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^T
```

where $\mathbf{R}$ contains the orthonormal eigenvectors and $\boldsymbol{\Lambda}$ contains the positive eigenvalues.

Therefore:

```math
\boldsymbol{\Psi}
=
\mathbf{R}
\log(\boldsymbol{\Lambda})
\mathbf{R}^T
```

### 2.2 Log-Conformation Transport Equation

Following the velocity-gradient decomposition used in log-conformation methods, the transformed transport equation is:

```math
\frac{\partial \boldsymbol{\Psi}}{\partial t}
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
\mathbf{C}^{-1}
-
f(\operatorname{tr}\mathbf{C})\mathbf{I}
\right]
```

where:

- $\boldsymbol{\Omega}$ is an antisymmetric tensor obtained from the velocity-gradient decomposition.
- $\mathbf{B}$ is the symmetric tensor associated with the stretching contribution in the conformation eigenbasis.
- $\mathbf{C}^{-1}=\exp(-\boldsymbol{\Psi})$.
- $f$ is the FENE-P Peterlin function.

The decomposition follows the log-conformation framework of Fattal and Kupferman, as applied to three-dimensional viscoelastic flows by Zhang et al. (2017).

The log-conformation formulation addresses an important source of numerical instability at high Weissenberg numbers, although it does not by itself guarantee stability or convergence for arbitrary flow conditions.

---

## 3. Dimensionless Parameters

The flow behavior is characterized by the Reynolds number, Weissenberg number, solvent viscosity ratio, and polymer extensibility.

### Reynolds Number

```math
Re=
\frac{\rho U_{\mathrm{ref}}D}
{\eta_s+\eta_p}
```

The Reynolds number measures the relative importance of inertial and viscous effects.

### Weissenberg Number

```math
Wi=
\frac{\lambda U_{\mathrm{ref}}}{D}
```

The Weissenberg number measures polymer relaxation time relative to the characteristic flow time.

### Solvent Viscosity Ratio

```math
\beta=
\frac{\eta_s}{\eta_s+\eta_p}
```

### Elasticity Number

```math
El=\frac{Wi}{Re}
```

The elasticity number characterizes the relative importance of elastic and inertial effects.

Here, $U_{\mathrm{ref}}$ and $D$ denote the characteristic velocity and length scale, respectively.

---

## 4. Numerical Framework

The solver is developed using JAX to support high-performance numerical computation on modern accelerator hardware.

Its architecture combines spatial discretization of the governing conservation laws with implicit-explicit time integration and pressure–velocity coupling.

### 4.1 Spatial Discretization

The numerical framework employs high-order spatial representations and matrix-free discrete operators for the governing flow equations.

Core spatial operations include:

- Velocity-gradient evaluation.
- Convective flux evaluation.
- Viscous diffusion.
- Polymer stress divergence.
- Pressure-gradient evaluation.
- Discrete continuity enforcement.

The implementation is designed around vectorized tensor operations and JAX compilation to reduce Python-level overhead.

### 4.2 Temporal Integration

Time advancement is based on the second-order Ascher–Ruuth–Spiteri IMEX Runge–Kutta method:

**ARS(2,2,2)**

The IMEX formulation separates the governing equations into explicitly and implicitly treated contributions:

```math
\frac{d\mathbf{q}}{dt}
=
\mathcal{F}(\mathbf{q})
+
\mathcal{G}(\mathbf{q})
```

where:

- $\mathcal{F}$ represents explicitly integrated contributions.
- $\mathcal{G}$ represents implicitly integrated contributions.

This architecture enables different numerical treatments of nonlinear transport, viscous diffusion, and constitutive dynamics.

The coupled implementation is undergoing temporal-order verification.

### 4.3 Pressure–Velocity Coupling

Incompressibility is enforced through a pressure-correction framework.

The pressure equation is constructed to enforce the discrete continuity constraint, with particular attention to consistency between velocity, pressure gradients, and face-normal mass fluxes.

The implementation draws on pressure–velocity coupling principles used in unstructured incompressible flow solvers, including the work of Ham and Iaccarino.

### 4.4 Matrix-Free Linear Algebra

The solver uses matrix-free operator evaluations to avoid explicitly assembling large fine-grid matrices where possible.

This approach is intended to reduce storage requirements and facilitate accelerator-based numerical computation.

---

## 5. JAX and Hardware Acceleration

The computational framework is implemented in JAX, providing access to:

- **Just-in-Time Compilation:** XLA-based compilation of numerical kernels using `jax.jit`.
- **Automatic Differentiation:** Differentiation of supported numerical operations using JAX transformations.
- **Vectorization:** Batched tensor and element-level operations using `jax.vmap`.
- **Accelerator Execution:** Support for compatible CPU, GPU, and TPU backends.
- **Functional Numerical Programming:** Explicit numerical state transformations suited to compiled scientific computation.

The long-term objective is to combine high-fidelity CFD with differentiable simulation capabilities for inverse problems, parameter identification, and optimization.

Full end-to-end differentiation through all solver components remains subject to implementation-specific verification.

---

## 6. Verification and Validation

Numerical verification and physical validation are central objectives of this project.

### 6.1 Numerical Verification

The verification program includes:

- Discrete gradient and divergence consistency.
- Geometric conservation and face-flux consistency.
- Pressure–momentum coupling residuals.
- Linear solver convergence.
- Constitutive relaxation and equilibrium tests.
- Temporal convergence of velocity and polymer conformation fields.
- Spatial resolution studies.

### 6.2 Constitutive Verification

The FENE-P implementation can be tested against analytical and semi-analytical rheological results for steady homogeneous shear flow.

The work of Yamani and McKinley (2023) provides reference relationships for polymer shear stress, normal stress differences, and finite-extensibility effects.

### 6.3 Three-Dimensional Cylinder Flow

A principal target benchmark is three-dimensional viscoelastic flow past a circular cylinder.

The study by Richter, Iaccarino, and Shaqfeh (2010) provides a reference for examining polymer effects on:

- Cylinder drag.
- Vortex shedding.
- Wake recirculation.
- Three-dimensional wake instabilities.
- Polymer extensibility effects.

The reference study considers Reynolds numbers of 100 and 300 and investigates the influence of FENE-P polymer extensibility on wake dynamics.

These results provide a basis for future comparison with the present solver.

> **Note:** Benchmark comparisons are in progress. Quantitative agreement with published results will be reported after the required numerical studies have been completed.

---

## 7. Repository Structure

The repository is being organized into the following components:

```text
JAX-Viscoelastic/
|
|-- README.md
|-- LICENSE
|
|-- src/
|   |-- Solver implementation
|
|-- examples/
|   |-- Example simulation cases
|
|-- tests/                 (planned)
|   |-- Numerical verification
|
|-- benchmarks/            (planned)
|   |-- Reference comparisons
|
|-- docs/                  (planned)
|   |-- Numerical methodology
```

The directory structure will evolve as the solver is modularized and verification cases are released.

---

## 8. Installation and Usage

Installation instructions and reproducible example cases will be added as the public solver interface is finalized.

The project requires Python and a compatible installation of JAX.

For JAX installation and accelerator-specific dependencies, refer to the official documentation:

https://docs.jax.dev/en/latest/installation.html

Example simulations and verification scripts will be documented as they become available.

---

## 9. Research Applications

The framework is being developed for applications involving:

- High-Weissenberg-number viscoelastic flows.
- Elastic instabilities in confined geometries.
- Three-dimensional wake dynamics.
- Inertial and elastic instability interactions.
- Polymer-induced modifications of vortex shedding.
- Computational rheology and constitutive-model investigation.
- Differentiable physics-based modeling.

The broader research objective is to develop computational methods that make complex multiphysics flow simulations both physically reliable and computationally tractable.

---

## 10. References

**[1] Yamani, S., & McKinley, G. H. (2023).**  
Master curves for FENE-P fluids in steady shear flow.  
*Journal of Non-Newtonian Fluid Mechanics*, 313, 104944.  
https://doi.org/10.1016/j.jnnfm.2022.104944

**[2] Richter, D., Iaccarino, G., & Shaqfeh, E. S. G. (2010).**  
Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers.  
*Journal of Fluid Mechanics*, 651, 415–442.  
https://doi.org/10.1017/S0022112009994083

**[3] Zhang, H.-N., Li, D.-Y., Li, X.-B., Cai, W.-H., & Li, F.-C. (2017).**  
Numerical Simulation of Heat Transfer Process of Viscoelastic Fluid Flow at High Weissenberg Number by Log-Conformation Reformulation.  
*Journal of Fluids Engineering*, 139(9), 091402.  
https://doi.org/10.1115/1.4036592

**[4] Ascher, U. M., Ruuth, S. J., & Spiteri, R. J. (1997).**  
Implicit-explicit Runge-Kutta methods for time-dependent partial differential equations.  
*Applied Numerical Mathematics*, 25(2–3), 151–167.

**[5] Fattal, R., & Kupferman, R. (2004).**  
Constitutive laws for the matrix-logarithm of the conformation tensor.  
*Journal of Non-Newtonian Fluid Mechanics*, 123(2–3), 281–285.

---

## 11. Project Status

**Active Research and Development**

Current priorities include:

1. Verification of the coupled momentum–pressure–polymer formulation.
2. Temporal and spatial convergence studies.
3. Numerical performance optimization.
4. Reproducible benchmark simulations.
5. Documentation and public release of the solver components.

Results and implementation details will be updated as verification and validation progress.

---

## License

See the [LICENSE](LICENSE) file for licensing information.
