# JAX-Viscoelastic

**A cell-centred finite-volume solver for three-dimensional incompressible viscoelastic flow, written in JAX.**

FENE-P and Oldroyd-B · Log-conformation · Quadratic reconstruction · ARS222 · GPU acceleration

## Vortex shedding

Newtonian and viscoelastic cylinder wakes at **Re = 100**. The FENE-P case uses **Wi = 10** and **β = 0.5**.

| Newtonian | Viscoelastic — FENE-P |
| :---: | :---: |
| ![Newtonian cylinder wake: vorticity](videos/newtonian_vorticity.gif) | ![FENE-P cylinder wake: vorticity](videos/viscoelastic_vorticity.gif) |
| Vorticity | Vorticity |
| ![Newtonian cylinder wake: Q-criterion](videos/newtonian_qcriterion.gif) | ![FENE-P cylinder wake: Q-criterion](videos/viscoelastic_qcriterion.gif) |
| Q-criterion | Q-criterion |

Simulated with JAX-Viscoelastic and visualised in ParaView.

## What the solver does

JAX-Viscoelastic couples incompressible momentum and continuity equations to polymer conformation transport. It supports planar and three-dimensional unstructured meshes, transient simulations and a separate steady solver.

| Component | Implementation |
| :--- | :--- |
| Constitutive models | FENE-P and the Oldroyd-B limit |
| Polymer formulation | Log-conformation with stretching, relaxation and optional MAD diffusion |
| Spatial reconstruction | Quadratic weighted least squares |
| Advection | First-order upwind, SOU, MUSCL and CUBISTA |
| Time integration | ARS(2,2,2) implicit–explicit Runge–Kutta |
| Pressure–velocity coupling | Ham–Iaccarino pressure correction and Oliveira face momentum coupling |
| Polymer force | Conservative divergence of reconstructed face-stress tractions |
| Linear algebra | Sparse operators, iterative solvers and AMG pressure preconditioning |
| Execution | JAX JIT compilation, 64-bit arithmetic and GPU-compatible operations |

Momentum convection can be disabled while retaining transient inertia. Timestep controls include transport CFL, an optional elastic-speed contribution, polymer growth and finite extensibility.

Mesh coordinates can be supplied nondimensionally or scaled using a reference length. `Re` and `Wi` must correspond to the same reference scales. Case settings also provide the option to convert a specified `De` to the equation's `Wi`.

## Verification and validation

| Case | Comparison | Status |
| :--- | :--- | :--- |
| [2D Poiseuille flow](validation/01_poiseuille_2d/) | Analytical velocity and polymer stresses; order of convergence | **Complete** |
| [4:1 planar contraction](validation/02_planar_contraction_4to1/) | Alves et al.: recirculation and benchmark flow quantities | **Complete** |
| [2D lid-driven cavity](validation/03_lid_driven_cavity_2d/) | Published viscoelastic cavity results | **Complete** |
| [Newtonian cylinder](validation/05_newtonian_cylinder/) | Drag and vortex-shedding frequency | **Complete** |
| [Oliveira confined cylinder](validation/06_oliveira_cylinder/) | Confined viscoelastic flow and drag | **Complete** |
| [Cylinder mesh convergence](validation/04_cylinder_mesh_convergence/) | Cylinder-flow mesh-refinement study | **Pending** |

The validation directories contain the case-specific setups and available results. Completed validations apply to the configurations tested; they do not establish stability or accuracy for every mesh and parameter combination.

### Poiseuille: analytical comparison

![Poiseuille validation: comparison with the analytical solution](validation/01_poiseuille_2d/figures/Fig1_analytical.png)

### Poiseuille: order of convergence

![Poiseuille validation: error and order of convergence](validation/01_poiseuille_2d/figures/Fig2_order_convergence.png)

The analytical comparison and refinement results are documented in the [Poiseuille validation case](validation/01_poiseuille_2d/).

## Installation

Use a Python environment with JAX and JAXlib installed for your hardware. A compatible GPU is recommended for larger three-dimensional cases. See the [JAX installation instructions](https://docs.jax.dev/en/latest/installation.html).

```bash
git clone https://github.com/TeamThunderbird/JAX-Viscoelastic.git
cd JAX-Viscoelastic
python -m pip install numpy scipy meshio pyamg matplotlib
```

Install the hardware-appropriate JAX distribution separately using the instructions above.

## Running a case

Start with a configuration in [validation](validation/). Set the mesh path, physical parameters, boundary values, advection scheme and timestep controls in the case's solver script, then run that script with your JAX Python environment.

Use `PSEUDO_2D=True` for a supported single-layer planar mesh and `False` for three-dimensional reconstruction. Select the relaxed or developed polymer inlet to match the physical case.

VTU files can be opened in ParaView. Checkpoints retain the state and adaptive-controller history for compatible restarts.

For GPU timings, separate JIT compilation from warm timestep execution. Runtime and memory depend on reconstruction size, solver iterations, constitutive settings and mesh geometry as well as cell count.

## Code and documentation

The numerical sections and their READMEs are organised under [src](src/):

- Mesh geometry, connectivity and boundary conditions.
- Quadratic WLS reconstruction and sparse operator assembly.
- Gradients, advection and diffusion.
- Log-conformation, polymer stress and constitutive solves.
- Momentum, pressure correction and preconditioning.
- ARS222 stages, timestep selection and the time loop.
- Steady solving, output and restart handling.

Each section describes the implemented operations and their mathematics.

## References

- **Yamani & McKinley (2023).** Master curves for FENE-P fluids in steady shear flow. *Journal of Non-Newtonian Fluid Mechanics*, 313, 104944. [DOI](https://doi.org/10.1016/j.jnnfm.2022.104944)
- **Richter, Iaccarino & Shaqfeh (2010).** Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers. *Journal of Fluid Mechanics*, 651, 415–442. [DOI](https://doi.org/10.1017/S0022112009994083)
- **Zhang et al. (2017).** Numerical Simulation of Heat Transfer Process of Viscoelastic Fluid Flow at High Weissenberg Number by Log-Conformation Reformulation. *Journal of Fluids Engineering*, 139(9), 091402. [DOI](https://doi.org/10.1115/1.4036592)
- **Ascher, Ruuth & Spiteri (1997).** Implicit-explicit Runge-Kutta methods for time-dependent partial differential equations. *Applied Numerical Mathematics*, 25(2–3), 151–167.
- **Fattal & Kupferman (2004).** Constitutive laws for the matrix-logarithm of the conformation tensor. *Journal of Non-Newtonian Fluid Mechanics*, 123(2–3), 281–285.

Benchmark-specific references are given in the corresponding validation directories.

## License

See [LICENSE](LICENSE).
