# Preconditioner setup

`build_preconditioners` prepares the sparse device matrices, pressure references and coarse-grid data used by the pressure and momentum solvers.

## Sparse device matrices

`device_csr` combines duplicate entries, sorts column indices and removes explicit zeros before converting a SciPy CSR matrix to JAX BCSR format.

Velocity components with identical operators share the same device matrices. Transposes of the divergence and interpolation matrices are stored explicitly.

## Pressure reference

A constant pressure has zero gradient. In a closed or periodic domain, adding a constant therefore leaves the flow equations unchanged, so pressure needs a reference.

With Oliveira enabled, the constant mode is stored as:

$$
\mathbf z=\frac{1}{\sqrt{N}}[1,1,\ldots,1]^T,
$$

where $N$ is the number of cells. With a pressure-Dirichlet boundary, there is no constant-pressure mode.

The non-Oliveira path checks the nullspaces of the actual gradient and continuity operators. It first attempts a sparse rank test; if needed, least-squares projections and singular values identify the undetermined pressure components. Their numerical residuals are checked. The left and right nullspace dimensions must agree.

`pressure_modes`, `pressure_left_modes` and `pressure_gauge_rows` store the modes, compatibility information and reference rows.

## Pressure multigrid

Build an orthogonal pressure matrix from the face coefficients `alpha`. Use its Ruge–Stuben AMG hierarchy to obtain the transfers between grid levels:

- **Restriction** transfers a fine-grid residual to a coarse grid.
- **Prolongation** transfers a coarse correction back to the fine grid.

The actual pressure operator is carried onto each coarse grid using:

$$
A_{\mathrm{coarse}}=R\,A_{\mathrm{fine}}\,P.
$$

Here $R$ is restriction and $P$ is prolongation. Only the smallest pressure matrix is inverted densely. Store the level matrices, diagonals and relaxation factors for the multigrid cycle.

The diagonal relaxation has the form:

$$
\mathbf x\leftarrow\mathbf x+
\omega\,\frac{\mathbf b-A\mathbf x}{\mathrm{diag}(A)}.
$$

Division is componentwise. The factors are calculated from matrix row sums and diagonal entries, using the coefficient 0.9 in the code.

## Momentum multigrid

The stage momentum system combines cell mass with the complete linear viscosity operator. The stored fine-grid matrices are:

$$
M=\mathrm{diag}(V_c),\qquad
S=-M\,[L-(1-\beta)K].
$$

$V_c$ is cell volume. $L$ is the diffusion operator; $K$ is the polymer-viscosity coupling operator. Tilted-boundary component corrections are included when present.

The stage system uses:

$$
M+\frac{\text{stage time increment}}{Re}\,S.
$$

Both mass and stiffness are transferred to coarse levels using the same $RAP$ operation. Their diagonals, absolute row sums and dense coarsest matrices are stored. Components share a hierarchy when their operators permit it.

## Cell-pressure recovery

When `USE_OLIVEIRA=False`, build the separate cell-pressure matrix:

$$
A=-\sum_j C_jG_j.
$$

$G_j$ maps pressure to the cell gradient component. $C_j$ maps that velocity component to the integrated continuity residual.

A nonsymmetric smoothed-aggregation AMG hierarchy is constructed using the supplied pressure modes. For a singular coarse matrix, include its left and right pressure-reference constraints in an augmented solve. The pressure part of that solve supplies `pressure_coarse_inverse`.

The algebraic setup temporarily uses a fixed random seed and then restores NumPy's random state.

With `USE_OLIVEIRA=True`, this separate hierarchy is not built and `cell_pressure_amg` is empty.

## Optional direct pressure recovery

With `USE_DIRECT_PRESSURE_RECOVERY=True`, retain the cell-pressure matrix for a CPU sparse-LU solve. If pressure has a nullspace, augment the system with compatibility and reference constraints:

$$
\begin{bmatrix}A&Z_L\\Z_R^T&0\end{bmatrix}
\begin{bmatrix}p\\\lambda\end{bmatrix}
=
\begin{bmatrix}b\\0\end{bmatrix}.
$$

$Z_L$ and $Z_R$ are the supplied left and right pressure modes. The extra unknowns enforce compatibility; the lower rows fix the pressure reference.

`direct_pressure_solve` factors this matrix on its first call and reuses the factorization. It supports normal and transpose solves, pads the constraint entries with zeros and returns only the pressure entries. A lock protects the cached factorization during callbacks. Each setup instance keeps its own cache.

