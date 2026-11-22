# Quadratic weighted least-squares reconstruction

`build_wls` prepares the stencils and geometry factors for pressure, velocity and polymer reconstruction. The following equations describe the operations in this module. Physical boundary values are supplied separately; the setup uses their Dirichlet/Neumann masks.

## 1. Local quadratic polynomial

For cell centre **x**₍c₎ and volume V₍c₎, use

\[
h_c=V_c^{1/3},\qquad \mathbf r=(\mathbf x-\mathbf x_c)/h_c.
\]

The polynomial is anchored to the supplied cell value:

\[
p_c(\mathbf x)=\phi_c+\mathbf b(\mathbf r)\mathbf a_c,
\]

\[
\mathbf b=[r_x,r_y,r_z,\tfrac12r_x^2,\tfrac12r_y^2,
\tfrac12r_z^2,r_xr_y,r_xr_z,r_yr_z].
\]

There is no fitted constant term. The coefficient vector represents

\[
\mathbf a_c=[h_c\phi_x,h_c\phi_y,h_c\phi_z,
h_c^2\phi_{xx},h_c^2\phi_{yy},h_c^2\phi_{zz},
h_c^2\phi_{xy},h_c^2\phi_{xz},h_c^2\phi_{yz}].
\]

For `PSEUDO_2D=True`, fit only indices `[0,1,3,4,6]`: x, y, xx, yy and xy. Nine-entry storage is retained, with the remaining coefficients zero. The length used here remains `cbrt(cell_volume)`.

## 2. Stencil and periodic images

Start with two rings of connected neighbours. Expand the stencil until there are at least twice as many samples as active coefficients and the numerical rank is sufficient. If the connected region is exhausted, a smaller full-rank stencil is accepted.

For translational periodicity, a stencil sample has position

\[
\mathbf x_{n,k}=\mathbf x_n+k\mathbf t,
\]

where **t** is `periodic_shift` and k is the integer winding accumulated through the connections. Different images of the same cell can be distinct samples. The central image `(c, 0)` is excluded.

The connected-region check includes a constant column alongside the active polynomial columns. It uses accumulated QR factors and singular values to reject a region that cannot identify the polynomial. Periodic cycle windings determine which extra translated images are included in that check.

## 3. Weighted least-squares problem

For stencil cell/image n, define

\[
\delta\phi_n=\phi_n-\phi_c,\qquad
w_n=\frac{1}{\max(\|\mathbf r_n\|,10^{-10})}.
\]

With design matrix Aₙⱼ = bⱼ(**r**ₙ) and diagonal weight matrix D = diag(wₙ), the fit is

\[
\min_{\mathbf a}\|D(A\mathbf a-\delta\boldsymbol\phi)\|_2^2,
\qquad C\mathbf a=\mathbf d.
\]

C contains the boundary constraints described below. Neighbour values enter as cell-centre samples; no cell-volume second-moment correction is added to this design matrix.

Before fitting, scale the weighted design columns and check their singular values. The rank threshold includes machine precision and an estimate E of coordinate/polynomial roundoff:

\[
\tau=\max(m,p)\left(\epsilon\sigma_{\max}
+\|E S^{-1}\|_F\right).
\]

Here m and p are the sample and active-coefficient counts, and S contains the column norms. The smallest singular value must exceed this threshold. Zero or roundoff-dominated columns also fail the check. No pseudoinverse or reduced-order fallback is used.

## 4. QR factorisation

Set sⱼ = ‖(DA)₍:j₎‖₂ and S = diag(sⱼ), then calculate

\[
DA S^{-1}=QR,\qquad B=R^{-T}S^{-1}.
\]

The transformed data vector is

\[
\mathbf z=Q^T D\,\delta\boldsymbol\phi.
\]

Without boundary constraints,

\[
\mathbf a=B^T\mathbf z.
\]

`quadratic_factor` stores B; the active columns of `sample_weights` store wₙQₙⱼ. This transforms the right-hand side as well as the geometry and avoids solving normal equations.

## 5. Boundary constraint rows

### Prescribed value — Dirichlet

Impose the face-average polynomial value:

\[
\langle p_c\rangle_f-\phi_c=\phi_{bc,f}-\phi_c.
\]

For face centroid **x**₍f₎ and covariance

\[
\Sigma_f=\left\langle(\mathbf x-\mathbf x_f)
(\mathbf x-\mathbf x_f)^T\right\rangle_f,
\]

quadratic averaging gives exactly

\[
\langle p_c\rangle_f=p_c(\mathbf x_f)+\tfrac12 H_c:\Sigma_f.
\]

Therefore `boundary_basis` adds

\[
\frac{1}{2h_c^2}
[\Sigma_{xx},\Sigma_{yy},\Sigma_{zz},
2\Sigma_{xy},2\Sigma_{xz},2\Sigma_{yz}]
\]

to the six quadratic entries. The doubled mixed terms account for Hessian symmetry.

### Prescribed normal derivative — Neumann

For unit outward normal **n**, the scaled derivative row is

\[
\mathbf n\cdot\nabla_r\mathbf b=
[n_x,n_y,n_z,r_xn_x,r_yn_y,r_zn_z,
r_yn_x+r_xn_y,r_zn_x+r_xn_z,r_zn_y+r_yn_z].
\]

It acts on the coefficients with prescribed data

\[
(\mathbf n\cdot\nabla_r\mathbf b)\mathbf a
=h_c\left(\frac{\partial\phi}{\partial n}\right)_{bc}.
\]

Thus physical normal derivatives carry the factor h₍c₎. The derivative is evaluated at the face centroid; for an affine gradient on a planar face this is also its face average.

### Split faces and pseudo-2D caps

Pieces sharing the same parent face, physical tag and constraint type are combined into one row using weights areaᵢ / Σareaᵢ. The lifting contribution is distributed back with those same weights.

Pseudo-2D cap constraints are skipped: the in-plane basis already has zero z derivative. Overlapping Dirichlet/Neumann masks, invalid rows and dependent constraints raise errors.

## 6. Constrained coefficient map

Transform the constraint rows using B:

\[
W=CB^T,\qquad S_b=\operatorname{diag}(\|W_i\|_2),
\qquad (S_b^{-1}W)^T=Q_cR_c.
\]

Split Q₍c₎ into constrained columns Q₍b₎ and remaining free columns Q₍f₎. With the square constrained block R₍b₎, store

\[
P=B^TQ_fQ_f^T,\qquad
T=B^TQ_bR_b^{-T}S_b^{-1}.
\]

The coefficient map is

\[
\boxed{\mathbf a=P\mathbf z+T\mathbf d.}
\]

With no boundary rows, P = Bᵀ and T = 0. The returned variable named `inverse` stores P: it is a coefficient map, not simply an inverse normal matrix. `lifting` stores T distributed over the boundary-face slots.

## 7. Stored field operators

| Name | Contents |
|---|---|
| `q_ids`, `q_bf` | Stencil-cell and boundary-face indices |
| `q_ai`, `q_h` | Transformed sample weights and cell lengths |
| `q_rO`, `q_rN` | Face offsets from owner and translated neighbour centres |
| `q_pressure` | Fit using pressure masks |
| `q_velocity` | Fits using the velocity component masks |
| `q_polymer` | Fit using log-conformation masks |
| `q_internal` | Fit without boundary constraints |
| `q_tau` | Alias of `q_polymer`; stress/material masks must match |

The function also returns the CPU stencil and boundary-geometry arrays used in sparse assembly. Pseudo-2D results are embedded in the existing nine-coefficient storage.

## Divergence theorem

This module does **not** apply the divergence theorem or assemble a flux divergence. It constructs polynomial least-squares fits. The finite-volume identity

\[
\frac1{V_c}\int_{V_c}\nabla\cdot\mathbf F\,dV
=\frac1{V_c}\oint_{\partial V_c}\mathbf F\cdot\mathbf n\,dS
\]

is a separate face-integration operation, not the derivation of this WLS fit.
