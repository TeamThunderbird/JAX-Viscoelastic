# JAX-Viscoelastic
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24871054.svg)](https://doi.org/10.5281/zenodo.24871054)

**A differentiable, GPU-accelerated finite-volume solver for three-dimensional incompressible viscoelastic flow on unstructured meshes, built in JAX.**

JAX-Viscoelastic supports FENE-P and Oldroyd-B fluids using log-conformation, quadratic spatial reconstruction and coupled pressure–velocity solving. It brings forward simulation and gradient-based parameter estimation into the same solver, with automatic derivatives verified against finite differences and demonstrated through synthetic rheological parameter recovery.

**3D unstructured meshes · GPU acceleration · Automatic differentiation · FENE-P · Oldroyd-B**

## Vortex shedding

Newtonian and viscoelastic cylinder wakes at **Re = 100**. The viscoelastic case uses **Wi = 10** and **β = 0.5**.

| Newtonian | Viscoelastic |
| :---: | :---: |
| ![Newtonian vorticity](videos/newtonian_vorticity.gif) | ![Viscoelastic vorticity](videos/viscoelastic_vorticity.gif) |
| ![Newtonian Q-criterion](videos/newtonian_qcriterion.gif) | ![Viscoelastic Q-criterion](videos/viscoelastic_qcriterion.gif) |

Visualised in ParaView.

## Features

| Component | Implementation |
| --- | --- |
| Constitutive models | FENE-P and the Oldroyd-B limit |
| Polymer formulation | Log-conformation with optional MAD diffusion |
| Spatial reconstruction | Quadratic weighted least squares |
| Advection | Upwind, SOU, MUSCL and CUBISTA |
| Time integration | ARS(2,2,2) |
| Pressure–velocity coupling | Ham–Iaccarino pressure correction and Oliveira face momentum coupling |
| Linear solvers | Iterative sparse solves and AMG pressure preconditioning |
| Simulation modes | Transient and steady |
| Automatic differentiation | Custom implicit adjoints and analytical tensor derivatives |
| Execution | JAX, GPU acceleration and 64-bit arithmetic |

Momentum convection can be disabled while retaining transient inertia. Meshes can be supplied nondimensionally or scaled using a reference length.

## Validation

| Case | Comparison | Status |
| --- | --- | --- |
| [Poiseuille flow](validation/01_poiseuille_2d/) | Analytical velocity and polymer stresses; order of convergence | Complete |
| [4:1 planar contraction](validation/02_planar_contraction_4to1/) | Alves benchmark | Complete |
| [Lid-driven cavity](validation/03_lid_driven_cavity_2d/) | Published viscoelastic cavity results | Complete |
| [Newtonian cylinder](validation/05_newtonian_cylinder/) | Drag and vortex shedding | Complete |
| [Confined cylinder](validation/06_oliveira_cylinder/) | Oliveira benchmark | Complete |
| [Differentiability](validation/07_differentiability/) | Gradient verification and synthetic parameter recovery | Complete for the tested transient configuration |
| [Cylinder mesh convergence](validation/04_cylinder_mesh_convergence/) | Mesh-refinement study | Pending |

Case settings, comparisons and results are provided in the corresponding validation directories.

### Poiseuille: analytical comparison

![Poiseuille analytical comparison](validation/01_poiseuille_2d/figures/Fig1_analytical.png)

### Poiseuille: order of convergence

![Poiseuille order of convergence](validation/01_poiseuille_2d/figures/Fig2_order_convergence.png)

### Differentiability and parameter recovery

A transient channel test recovered **Wi = 9.90349** from an initial guess of **8**, with synthetic truth **10**, giving **0.965% relative error**.

The automatic derivative agreed with centred finite differences to **1.23 × 10⁻⁸ relative discrepancy**.

See the [validation example](validation/07_differentiability/) and [autodiff implementation](src/autodiff/).

## Installation

Install the [JAX distribution appropriate for your hardware](https://docs.jax.dev/en/latest/installation.html), then clone the repository and install the remaining dependencies:

```bash
git clone https://github.com/TeamThunderbird/JAX-Viscoelastic.git
cd JAX-Viscoelastic

python -m pip install numpy scipy meshio pyamg matplotlib
```

Mesh-generation examples using Gmsh additionally require:

```bash
python -m pip install gmsh
```

## Running a case

Choose a case from `validation/` and configure its:

- Mesh path.
- Physical parameters.
- Boundary conditions.
- Advection scheme.
- Timestep and solver controls.

Run the case's Python solver script in your JAX environment. VTU output can be opened in ParaView.

## Code organisation

The numerical sections and their mathematical descriptions are organised under `src/`:

- Mesh processing and boundary conditions.
- Quadratic reconstruction and operator assembly.
- Gradients, advection and diffusion.
- Polymer transport and log-conformation.
- Momentum and pressure coupling.
- Time integration and steady solving.
- Automatic differentiation.

## Project status

The core solver implementation is established and has been tested across channel flow, lid-driven cavity, planar contraction, single-cylinder and double-cylinder geometries, using planar and three-dimensional meshes.

Automatic differentiation has been verified against finite differences, with synthetic recovery of Wi demonstrated in a transient channel case. Validation results apply to the configurations tested.

Development is continuing on:

- Additional explicit time-integration options, including RK2 and RK3.
- Documentation and example organisation.
- Verification of installation and execution from a fresh clone.

The source implementation is substantially complete, while the documentation and setup instructions are still being refined.
