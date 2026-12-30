# Modular viscoelastic FVM solver

The solver is separated into its numerical sections, retaining the existing numerical formulations and execution order.

## Run

Use a working Python/JAX environment and set `MESH_FILE` to the desired mesh path.

```bash
python main.py
```

`main.py` contains case settings, module assembly, initialisation, time-loop execution and final output.

The dependencies are JAX/JAXlib, NumPy, SciPy, meshio, PyAMG and Matplotlib. Custom CUDA kernels are integrated through the CUDA backend.

## Sections

| Section | Contents |
|---|---|
| `mesh_processing` | Mesh geometry and connectivity |
| `boundary_conditions_setup` | Boundary masks, values and velocity profiles |
| `wls_setup` | Quadratic weighted least-squares setup |
| `operators` | Sparse spatial operator assembly |
| `preconditioners` | Sparse transfer, pressure reference and AMG setup |
| `gradient` | Gradient and Hessian evaluation |
| `divergence` | Advection schemes, limiters and divergence operators |
| `laplacian` | Quadratic diffusion operators |
| `polymer` | Log-conformation, constitutive equations, stress and polymer solves |
| `momentum and pressure` | Momentum, Oliveira face coupling, Stokes flow and pressure correction |
| `timestepper` | ARS222 integration and adaptive timestep controls |
| `steady_solver` | Steady residual and initialisation solve |
| `autodiff` | Implicit differentiation and adjoint solves |
| `cuda` | Custom CUDA kernels and JAX FFI integration |
| `output` | VTU output, checkpoints and restart loading |
| `timeloop` | Time advancement, retries, diagnostics and save scheduling |
| `main` | Case configuration and solver assembly |

## Configuration

Case parameters and numerical switches are defined in `main.py`.

The solver supports transient momentum with or without convection, inertia-free Stokes flow, steady-state solves, implicit or explicit polymer transport, and optional automatic differentiation.

Individual numerical sections contain their own documentation.
