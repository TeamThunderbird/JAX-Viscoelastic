
# JAX-Viscoelastic: A 3D Viscoelastic Flow Solver in JAX

JAX-Viscoelastic is a three-dimensional computational fluid dynamics (CFD) solver for incompressible viscoelastic flows, developed entirely in [JAX](https://github.com/jax-ml/jax). The framework combines high-order spatial discretization, implicit-explicit time integration, and log-conformation methods to simulate the nonlinear interaction between fluid inertia and polymer elasticity.

The solver is designed to investigate complex non-Newtonian flow phenomena, including elastic instabilities, polymer stretching, vortex shedding, and three-dimensional wake dynamics. By leveraging JAX's just-in-time compilation and accelerator-compatible numerical operations, the framework aims to provide a computationally efficient platform for high-fidelity viscoelastic flow simulation.

The JAX-based architecture also provides a foundation for future applications involving automatic differentiation, inverse modeling, and physics-informed optimization.

> **Development Status:** Active development. Numerical verification, temporal convergence studies, and benchmark validation are ongoing.

---

## Physical Models and Numerical Methods

JAX-Viscoelastic solves the three-dimensional incompressible Navier–Stokes equations coupled to viscoelastic constitutive models.

The current numerical framework includes:

- **Constitutive Models:** FENE-P (Finitely Extensible Nonlinear Elastic Peterlin) and its Oldroyd-B limiting formulation.
- **Log-Conformation Reformulation:** Evolution of the logarithmic conformation tensor to improve numerical robustness at high Weissenberg numbers.
- **Spatial Discretization:** High-order spatial operators for convective transport, viscous diffusion, and polymer stress coupling.
- **Temporal Integration:** Second-order ARS(2,2,2) implicit-explicit Runge–Kutta method.
- **Pressure–Velocity Coupling:** Pressure correction with discrete face-flux consistency for incompressible flow.
- **Linear Algebra:** Matrix-free numerical operators and iterative linear solvers.
- **Hardware Acceleration:** JAX JIT compilation and GPU-compatible numerical operations.
- **Automatic Differentiation:** JAX-native computational architecture, with end-to-end solver differentiation subject to verification.

Detailed mathematical formulations and discretization methods are provided in the [Governing Equations](docs/governing_equations.md) and [Numerical Methods](docs/numerical_methods.md) documentation.

---

## Example Simulations

The solver is being developed and evaluated using canonical three-dimensional viscoelastic flow configurations.

### Three-Dimensional Flow Past a Circular Cylinder

A principal target benchmark is viscoelastic flow past a circular cylinder, investigating the influence of polymer elasticity and extensibility on wake dynamics.

The reference study by Richter, Iaccarino, and Shaqfeh (2010) provides a basis for examining three-dimensional wake instabilities, vortex shedding, and polymer-induced modifications of drag.

**Velocity Field**

<!-- TODO: Add validated velocity-field visualization here. -->
<!-- Example: ![Velocity field](examples/images/cylinder_velocity.png) -->

*Figure 1: Three-dimensional velocity field around a circular cylinder. Visualization pending.*

**Polymer Conformation and Stress**

<!-- TODO: Add polymer conformation/stress visualization here. -->
<!-- Example: ![Polymer stress](examples/images/polymer_stress.png) -->

*Figure 2: Polymer conformation and stress distribution. Visualization pending.*

### Transient Wake Dynamics

Comparison of Newtonian and FENE-P viscoelastic flow past a
circular cylinder at Re = 100, illustrating the influence of
polymer elasticity on vortex shedding and wake evolution.

#### Vorticity Evolution

| Newtonian | Viscoelastic (FENE-P) |
| :---: | :---: |
| ![Newtonian vorticity](examples/videos/newtonian_vorticity.gif) | ![Viscoelastic vorticity](examples/videos/viscoelastic_vorticity.gif) |
| Re = 100 | Re = 100, Wi = 10 |

#### Q-Criterion Evolution

| Newtonian | Viscoelastic (FENE-P) |
| :---: | :---: |
| ![Newtonian Q-criterion](examples/videos/newtonian_qcriterion.gif) | ![Viscoelastic Q-criterion](examples/videos/viscoelastic_qcriterion.gif) |
| Re = 100 | Re = 100, Wi = 10 |

All simulations were performed using JAX-Viscoelastic,
with flow-field visualization in ParaView.

| Full-resolution videos | Newtonian | Viscoelastic |
|---|---|---|
| Vorticity | [MP4](examples/videos/newtonian_vorticity.mp4) | [MP4](examples/videos/viscoelastic_vorticity.mp4) |
| Q-criterion | [MP4](examples/videos/newtonian_qcriterion.mp4) | [MP4](examples/videos/viscoelastic_qcriterion.mp4) |



# Verification and Validation

This directory contains the verification and validation cases for JAX-Viscoelastic, including analytical solutions, established literature benchmarks, and numerical convergence studies.

## Validation Cases

| Case | Description | Reference |
|---|---|---|
| [2D Poiseuille Flow](01_poiseuille_2d/) | Analytical velocity and polymer stress profiles | Analytical solution |
| [4:1 Planar Contraction](02_planar_contraction_4to1/) | Viscoelastic flow through a sudden contraction | Alves et al. (2003) |
| [2D Lid-Driven Cavity](03_lid_driven_cavity_2d/) | Viscoelastic cavity flow and recirculation | Sousa et al. (2016) |
| [Cylinder Mesh Convergence](04_cylinder_mesh_convergence/) | Spatial convergence of viscoelastic cylinder flow | Mesh refinement study |
| [Newtonian Cylinder Flow](05_newtonian_cylinder/) | Von Karman vortex street, drag and vortex shedding frequency | Classical Newtonian benchmark |
| [Oliveira Cylinder Benchmark](06_oliveira_cylinder/) | Confined viscoelastic cylinder flow and drag coefficient | Alves, Pinho & Oliveira (2001) |

## Results

Each case will include, where applicable:

- Simulation setup and physical parameters
- Mesh and numerical resolution
- Velocity, pressure and polymer stress visualizations
- Quantitative comparisons with analytical or published results
- Spatial and temporal convergence studies

Results and figures will be added as validation is completed.


### Convergence Studies

<!-- TODO: Add temporal and spatial convergence plots. -->
<!-- Example: ![Convergence](examples/images/convergence.png) -->

*Figure 4: Temporal and spatial convergence results. Pending verification.*

Quantitative results and comparisons will be published after completion of the corresponding verification studies.

See [Verification and Validation](docs/verification_validation.md) for detailed methodology and future benchmark results.

---

## Computational Performance

JAX-Viscoelastic is designed to exploit accelerator hardware through JIT-compiled numerical kernels and vectorized matrix-free operations.

Performance characterization will include:

- Warm-compiled timestep execution time.
- GPU memory consumption.
- Linear solver iteration counts.
- Computational cost as a function of mesh resolution.
- Profiling of dominant numerical kernels.

<!-- TODO: Add performance benchmark table and profiling plots. -->

Performance results will be reported using specified hardware configurations, mesh sizes, and numerical tolerances.

---

## Installation

### Prerequisites

- Python with a compatible JAX installation.
- JAX and JAXlib.
- Additional dependencies required by the solver implementation.
- A compatible GPU is recommended for larger three-dimensional simulations.

For hardware-specific JAX installation instructions, refer to the [official JAX documentation](https://docs.jax.dev/en/latest/installation.html).

### Repository Setup

Clone the repository:

```bash
git clone https://github.com/<username>/JAX-Viscoelastic.git
cd JAX-Viscoelastic
```

Install the appropriate JAX distribution for your hardware.

Additional dependency installation and package setup instructions will be finalized alongside the public solver interface.

---

## Quickstart

Reproducible example simulations and verification scripts will be provided as the solver is modularized.

Planned examples include:

1. Homogeneous FENE-P polymer relaxation.
2. Steady shear constitutive verification.
3. Incompressible flow benchmark cases.
4. Three-dimensional viscoelastic cylinder flow.

<!-- TODO: Add a working minimal simulation script and command. -->

---

## Documentation

Detailed documentation is organized separately from the main README.

| Document | Description |
|---|---|
| [Governing Equations](docs/governing_equations.md) | Incompressible Navier–Stokes equations, FENE-P, Oldroyd-B, log-conformation reformulation, and dimensionless parameters |
| [Numerical Methods](docs/numerical_methods.md) | Spatial discretization, ARS(2,2,2) IMEX integration, pressure–velocity coupling, and linear solvers |
| [Verification and Validation](docs/verification_validation.md) | Numerical consistency tests, convergence studies, and literature benchmark comparisons |

---

## References

The physical formulation and numerical development draw upon the following works.

**[1] Yamani, S., & McKinley, G. H. (2023).**  
Master curves for FENE-P fluids in steady shear flow.  
*Journal of Non-Newtonian Fluid Mechanics*, 313, 104944.  
[DOI](https://doi.org/10.1016/j.jnnfm.2022.104944)

**[2] Richter, D., Iaccarino, G., & Shaqfeh, E. S. G. (2010).**  
Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers.  
*Journal of Fluid Mechanics*, 651, 415–442.  
[DOI](https://doi.org/10.1017/S0022112009994083)

**[3] Zhang, H.-N., Li, D.-Y., Li, X.-B., Cai, W.-H., & Li, F.-C. (2017).**  
Numerical Simulation of Heat Transfer Process of Viscoelastic Fluid Flow at High Weissenberg Number by Log-Conformation Reformulation.  
*Journal of Fluids Engineering*, 139(9), 091402.  
[DOI](https://doi.org/10.1115/1.4036592)

**[4] Ascher, U. M., Ruuth, S. J., & Spiteri, R. J. (1997).**  
Implicit-explicit Runge-Kutta methods for time-dependent partial differential equations.  
*Applied Numerical Mathematics*, 25(2–3), 151–167.

**[5] Fattal, R., & Kupferman, R. (2004).**  
Constitutive laws for the matrix-logarithm of the conformation tensor.  
*Journal of Non-Newtonian Fluid Mechanics*, 123(2–3), 281–285.

---

## Development Roadmap

- [ ] Complete coupled solver verification.
- [ ] Establish second-order temporal convergence.
- [ ] Complete spatial convergence studies.
- [ ] Validate constitutive behavior against analytical references.
- [ ] Validate three-dimensional cylinder-flow benchmarks.
- [ ] Optimize GPU performance and memory usage.
- [ ] Release reproducible example simulations.
- [ ] Complete numerical methodology documentation.
- [ ] Verify end-to-end automatic differentiation.

---

## License

See the [LICENSE](LICENSE) file for licensing information.
