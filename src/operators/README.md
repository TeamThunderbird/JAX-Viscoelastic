# Sparse finite-volume operators

`build_operators` converts the reconstruction fits and face geometry into sparse matrices for gradients, face values, diffusion, mass flux and pressure coupling. Each matrix stores the coefficients of one of these operations, so the same coefficients can be reused.

## 1. Face sums and conservation

The divergence theorem converts a volume integral into a boundary flux integral:

$$
\int_{V_c}\nabla\cdot\mathbf F\,dV
=\oint_{\partial V_c}\mathbf F\cdot\mathbf n\,dS.
$$

The finite-volume approximation is:

$$
(\nabla\cdot\mathbf F)_c\approx
\frac{1}{V_c}\sum_{f\in c}s_{cf}F_f.
$$

Here $F_f$ is the integrated face flux. The sign $s_{cf}$ is +1 for the owner and −1 for the neighbour. `divergence_cpu` stores these signs; `volume_matrix` stores cell volumes on its diagonal.

An internal face therefore contributes equal and opposite fluxes to its adjacent cells. A periodic pair contributes once to the cell sums.

## 2. Reconstructed gradients and face values

The quadratic fit supplies the cell gradient and Hessian. Its average value over a face is:

$$
\phi_f=\phi_c+\nabla\phi_c\cdot\Delta\mathbf x
+\frac12\Delta\mathbf x^T H_c\Delta\mathbf x
+\frac12 H_c:\Sigma_f.
$$

$\Delta\mathbf x$ runs from the cell centre to the face centroid. $H_c$ contains the second derivatives; $\Sigma_f$ is the face covariance. The colon sums products of matching matrix entries.

The assembly stores:

| Key | Operation |
|---|---|
| `G` | Cell gradient from cell values |
| `E` | Face values reconstructed from the owner and neighbour sides |
| `I` | Interpolated face values, including the prescribed-value mask |
| `J` | Integrated face-normal diffusion flux |

A `B` suffix stores the contribution from prescribed boundary values. An `N` suffix stores prescribed normal-derivative contributions to gradients and reconstructed face values. These contributions are kept separate from the cell-value matrices.

## 3. Diffusion flux

Split the oriented face area vector into a centre-to-centre part and a nonorthogonal remainder:

$$
\mathbf S_f=\alpha_f\mathbf d_f+\mathbf k_f,\qquad
\alpha_f=\frac{\mathbf S_f\cdot\mathbf S_f}{\mathbf d_f\cdot\mathbf S_f}.
$$

Internally, $\mathbf d_f$ joins owner and neighbour centres. At a boundary it joins the owner centre to the face centroid.

The quadratic diffusion flux is assembled as:

$$
J_f=\alpha_f(\phi_N-\phi_O-\text{curvature correction})
+\mathbf k_f\cdot(\nabla\phi)_f.
$$

The face gradient comes from the reconstructed gradients and Hessians. For internal faces, define:

$$
q_O=\Delta\mathbf x_O^T H_O\Delta\mathbf x_O,\qquad
q_N=\Delta\mathbf x_N^T H_N\Delta\mathbf x_N.
$$

The curvature correction is $(q_N-q_O)/2$. At boundaries, use $q_O=\Delta\mathbf x_O^T H_O\Delta\mathbf x_O-H_O:\Sigma_f$ and correction $-q_O/2$, with the prescribed face value replacing $\phi_N$.

Velocity Dirichlet rows use the free bulk fit for their gradient and curvature, with the prescribed value entering through the two-point term. Homogeneous Neumann diffusion faces have zero flux. The cell Laplacian is the signed face-flux sum divided by volume:

$$
L\phi=V^{-1}D\,J\phi.
$$

Here $D$ denotes `divergence_cpu` and $V$ denotes `volume_matrix`. Boundary contributions are stored separately as `LB`.

## 4. Polymer-viscosity coupling

The velocity operator also stores `K`. Its internal flux uses the average of the two reconstructed gradients evaluated at the face centroid, dotted with the face area vector.

`K` and `L` use the same physical-boundary diffusion flux. Thus the assembled difference `L-K` has matching boundary contributions. `KB` stores the prescribed-value contribution to `K`.

## 5. Mass-flux interpolation

`mass_face_cpu` interpolates cell velocities using weights based on normal distances from the face to the two cell centres. A gradient correction accounts for a face centroid displaced from the centre-to-centre line. Prescribed velocity components enter through `mass_face_bc_cpu`.

The resulting velocity divergence matrices sum interpolated velocity dotted with face area. Slip and symmetry faces have zero normal transport.

`coefficient_face_cpu` retains the distance-weighted interpolation without the skew correction for coefficient averaging.

## 6. Pressure gradient and face flux

Reconstruct pressure face values using normal-distance weights and the face-skew correction. Apply Gauss's theorem to obtain the cell pressure gradient:

$$
(\nabla p)_c\approx\frac{1}{V_c}\sum_{f\in c}p_f\mathbf S_{cf}.
$$

For the Ham pressure face flux, use a separate decomposition:

$$
\alpha_{p,f}=\frac{\mathbf S_f\cdot\mathbf d_f}{\mathbf d_f\cdot\mathbf d_f},\qquad
\mathbf k_{p,f}=\mathbf S_f-\alpha_{p,f}\mathbf d_f,
$$

$$
J_{p,f}=\alpha_{p,f}(p_N-p_O)+\mathbf k_{p,f}\cdot\overline{\nabla p}_f.
$$

The gradient average is the adjacent-cell average of the same Gauss pressure gradient. Pressure-Dirichlet contributions are assembled separately. Homogeneous pressure-Neumann faces have zero pressure face flux.

`pressure_poisson_cpu` is minus the signed divergence of this face-flux operator. When pressure has an undetermined constant, one diagonal reference entry is added. Difference-form WLS pressure weights are also stored as `pressure_weights` and `pressure_boundary`.

## 7. Tilted slip/symmetry faces

For cells touching tilted impermeable faces, combine the three velocity components in a local fit. Impose zero normal velocity and the prescribed tangential normal derivatives using the local normal and two tangents.

The stored correction is the difference from the componentwise fit. Apply that same change to gradient, face-value and diffusion matrices. Periodic value rows are copied with the same sign; oriented flux rows use the opposite sign.

## 8. Initial continuity projection

For an instantaneous nonzero prescribed velocity, prepare the initial cell velocity by minimising:

$$
\frac12\sum_c V_c\lvert\mathbf U_c\rvert^2
$$

subject to the discrete cell flux balancing the prescribed boundary flux.

The projection solves a system formed from the velocity divergence matrices and inverse cell volumes using preconditioned conjugate gradients. It then checks the actual continuity constraint. This prepares the initial state; it does not advance time. With a startup ramp, `initial_U_cpu` remains zero.

