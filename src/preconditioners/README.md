# Preconditioner setup

`build_preconditioners` prepares the sparse device matrices and the coarse-grid systems used to solve pressure and momentum equations efficiently.

## Sparse matrices

`device_csr` combines duplicate entries, sorts column indices and removes explicit zeros. It then converts the matrix to JAX's sparse BCSR format.

Identical velocity component operators share the same device matrices. Divergence and interpolation transposes are stored explicitly.

## Pressure reference

Only pressure differences affect the pressure gradient. In a closed or periodic domain, adding the same constant everywhere therefore leaves the equations unchanged:

$$
\nabla(p+\text{constant})=\nabla p.
$$

A pressure reference removes this ambiguity. The code stores the undetermined pressure components in `pressure_modes` and the reference conditions in `pressure_gauge_rows`. `pressure_left_modes` stores the corresponding compatibility conditions for the pressure equation.

With `USE_OLIVEIRA=True`, the closed-domain mode is a constant vector normalised to unit length. With a prescribed-pressure boundary, that constant freedom is absent.

The non-Oliveira path checks the actual gradient and continuity matrices for undetermined components using sparse rank tests, least-squares projections and singular values. Incompatible mode counts or insufficient numerical precision raise errors.

## Pressure multigrid

Multigrid corrects errors on several resolutions:

1. Smooth the fine-grid error using the matrix diagonal.
2. Transfer the remaining residual to a coarser grid.
3. Solve for a coarse correction and transfer it back.

The setup first builds an orthogonal pressure matrix from the face coefficients `alpha`. Ruge–Stuben AMG supplies the transfer matrices. The actual pressure matrix is then transferred to each coarse level:

$$
\text{coarse matrix}
=\text{restriction}\times\text{fine matrix}\times\text{prolongation}.
$$

Restriction transfers residuals to the coarse grid; prolongation transfers corrections back. The setup stores the level matrices, diagonals, relaxation factors and inverse of the smallest pressure matrix.

The diagonal relaxation used by the cycle has the form:

$$
\text{new estimate}=\text{current estimate}
+\omega\,\frac{\text{equation residual}}{\text{matrix diagonal}}.
$$

The division is componentwise. The factor $\omega$ is calculated from absolute row sums and diagonal entries, using the coefficient 0.9 in the code.

## Momentum multigrid

The stage momentum system combines cell mass with viscous diffusion. The mass matrix contains cell volumes on its diagonal. The stored stiffness matrix is:

$$
\text{stiffness}=-\text{mass}\times[L-(1-\beta)K].
$$

Here `L` is the assembled diffusion operator, `K` is the polymer-viscosity coupling operator, and $\beta$ is the solvent-to-total viscosity ratio. Tilted-boundary component corrections are included when present.

For a stage, these matrices form:

$$
\text{stage matrix}=\text{mass}
+\frac{\text{stage time increment}}{Re}\times\text{stiffness}.
$$

Mass and stiffness are both transferred to coarse levels. Their diagonals, absolute row sums and dense coarsest matrices are stored. Components share a hierarchy when their operators permit it.

## Cell-pressure recovery

With `USE_OLIVEIRA=False`, build the pressure matrix by applying the cell pressure gradient followed by the integrated velocity-flux divergence, with a minus sign:

```text
pressure matrix = -sum(velocity divergence matrix @ pressure gradient matrix)
```

The sum covers the spatial components. A nonsymmetric smoothed-aggregation AMG hierarchy is built for this matrix using the supplied pressure modes. Where pressure is undetermined, the coarse solve includes the reference and compatibility constraints. Its pressure solution map is stored as `pressure_coarse_inverse`.

This algebraic setup uses a fixed random seed and restores NumPy's random state afterwards.

With `USE_OLIVEIRA=True`, this separate hierarchy is not built and `cell_pressure_amg` is empty.

## Optional direct pressure recovery

With `USE_DIRECT_PRESSURE_RECOVERY=True`, retain the cell-pressure matrix for a CPU sparse-LU solve. If pressure has undetermined components, append the pressure reference and compatibility equations so that the solve is well defined.

`direct_pressure_solve`:

- Factors the matrix on its first call and reuses those factors.
- Supports normal and transpose solves.
- Supplies zero right-hand-side entries for the added constraints and returns only the pressure entries.
- Uses a lock to protect the cached factors during callbacks.

Each setup instance keeps its own matrix and factorisation cache.
