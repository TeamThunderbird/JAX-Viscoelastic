# Gradients and Hessians

`build_gradients` provides `quadratic_wls_coefficients` and `gradient` with their existing arguments.

## Recovering slope and curvature

`quadratic_wls_coefficients` evaluates the stored quadratic fit using differences between each cell and its stencil neighbours:

```text
polynomial coefficients = free fit @ transformed neighbour differences
                        + boundary lifting @ prescribed boundary data
```

The prescribed data are:

- **Dirichlet:** boundary value minus cell value.
- **Neumann:** prescribed normal derivative multiplied by the cell length.
- **Unspecified:** zero contribution.

The cell length is $h=V^{1/3}$, where $V$ is cell volume. The polynomial was fitted in scaled coordinates, so its coefficients are converted back to physical derivatives:

$$
\text{gradient components}=\frac{\text{linear coefficients}}{h},
$$

$$
\text{Hessian components}=\frac{\text{quadratic coefficients}}{h^2}.
$$

The Hessian contains the second derivatives. Its mixed entries are copied symmetrically: xy = yx, xz = zx and yz = zy. For coupled velocity boundaries, the stored normal/tangential constraint correction is added before extracting the derivatives.

## Choosing the gradient path

| Input to `gradient` | Calculation |
|---|---|
| Scalar, no boundary arguments supplied | Apply `pressure_gradient` directly |
| Scalar with boundary arguments | Evaluate the pressure quadratic fit and return its gradient |
| Three-component velocity, no `face_flux` | Apply the stored velocity gradient matrices and boundary contributions |
| Three-component velocity with `face_flux` | Match reconstructed face velocities to the supplied flux, then apply Gauss's theorem |
| Other multicomponent fields | Apply the stored polymer gradient matrices and boundary contributions |

For matrix-based gradients, the calculation is:

```text
cell gradient = gradient matrix @ cell values
              + boundary-value matrix @ prescribed values
              + boundary-derivative matrix @ prescribed normal derivatives
```

Velocity components use separate matrices when their boundary conditions differ. Tilted slip/symmetry constraints include the coupled correction. Missing boundary values or normal derivatives default to zero.

`A_inv` remains in the function signature; this implementation uses the stored quadratic operators.

## Conservative face-flux gradient

First reconstruct the face velocity $\mathbf U_f$, including boundary contributions. Then adjust only its normal component:

$$
\mathbf U_f\leftarrow\mathbf U_f+
\frac{F_f-\mathbf U_f\cdot\mathbf S_f}
{\mathbf S_f\cdot\mathbf S_f}\,\mathbf S_f.
$$

Here $F_f$ is the supplied integrated volume flux and $\mathbf S_f$ is the oriented face area vector. After this adjustment, $\mathbf U_f\cdot\mathbf S_f=F_f$; tangential velocity is unchanged.

Gauss's theorem gives the cell velocity gradient:

$$
(\nabla\mathbf U)_{ij}\approx
\frac{1}{V_c}\sum_{f\in c}s_{cf}\,U_{f,i}S_{f,j}.
$$

The index i is the velocity component, j is the derivative direction, and $s_{cf}$ is +1 for the owner and −1 for the neighbour.

Consequently, the sum of the diagonal gradient entries agrees with the signed face-flux sum divided by cell volume: the discrete continuity residual. In pseudo-2D, z derivatives are explicitly set to zero; the planar face fluxes have zero normal transport through the auxiliary caps.

## Returned arrays

| Function/input | Result shape |
|---|---|
| `quadratic_wls_coefficients`, scalar | Gradient `(Ncells, 3)` and Hessian `(Ncells, 3, 3)` |
| `quadratic_wls_coefficients`, multiple components | Gradient `(Ncells, nvar, 3)` and Hessian `(Ncells, nvar, 3, 3)` |
| `gradient` | Gradient only, with the corresponding scalar or multicomponent shape |

