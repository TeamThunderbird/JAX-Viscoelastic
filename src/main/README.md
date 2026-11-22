# Modular viscoelastic FVM solver

The existing solver separated into its numerical sections. Function names, algorithms, settings and execution order are retained. There is no new solver framework.

## Run

Keep the Python files together and use your existing working Python/JAX environment. Put the configured mesh in the working directory, or set `MESH_FILE` to its path.

```bash
python main.py
```

`main.py` contains case settings, setup calls, initialisation, the time-loop call and final output. It retains the current M120 case settings; it does not automatically select a benchmark.

The existing dependencies are JAX/JAXlib, NumPy, SciPy, meshio, PyAMG and Matplotlib. Keep the JAX installation that already works with your GPU.

## Sections

| File | Contents | README |
|---|---|---|
| `mesh.py` | Mesh geometry and connectivity | [Mesh](docs/README_mesh.md) |
| `boundary.py` | Boundary masks, values and profile options | [Boundaries](docs/README_boundary.md) |
| `wls.py` | Quadratic WLS setup | [WLS](docs/README_wls.md) |
| `operators.py` | Sparse spatial operator assembly | [Operators](docs/README_operators.md) |
| `preconditioners.py` | Sparse transfer, pressure reference and AMG setup | [Preconditioners](docs/README_preconditioners.md) |
| `runtime.py` | Shared face sums, JIT and boundary/pressure operations | [Runtime](docs/README_runtime.md) |
| `gradients.py` | Runtime gradients and Hessians | [Gradients](docs/README_gradients.md) |
| `advection.py` | Four transport schemes and optional limiter | [Advection](docs/README_advection.md) |
| `laplacian.py` | Quadratic diffusion | [Laplacian](docs/README_laplacian.md) |
| `polymer.py` | Log-conformation, stress and polymer solves | [Polymer](docs/README_polymer.md) |
| `momentum.py` | Momentum, face coupling and pressure solves | [Momentum](docs/README_momentum.md) |
| `timestepper.py` | ARS222 and adaptive timestep controls | [Timestepper](docs/README_timestepper.md) |
| `steady.py` | Steady residual and initialisation solve | [Steady solver](docs/README_steady.md) |
| `output.py` | VTU output, checkpoints and restart loading | [Output](docs/README_output.md) |
| `time_loop.py` | Attempts, retries, diagnostics and save scheduling | [Time loop](docs/README_time_loop.md) |

Case parameters remain at the top of `main.py`. Boundary implementation stays in `boundary.py`. The relaxed-polymer inlet default and developed-inlet option are the same ones already agreed during the module split.

The original production files are untouched. Validation details are recorded in [VALIDATION.md](VALIDATION.md).

