# Quadratic weighted least squares

`build_wls` constructs a quadratic fit from neighbouring cell values and boundary constraints.

## Local polynomial

Scale distances from each cell centre using its volume:

$$
h_c=V_c^{1/3},\qquad \mathbf r=(\mathbf x-\mathbf x_c)/h_c.
$$

The reconstructed polynomial is:

$$
p_c(\mathbf x)=\phi_c+\mathbf b(\mathbf r)\mathbf a_c,
$$

$$
\mathbf b=[r_x,r_y,r_z,\tfrac12r_x^2,\tfrac12r_y^2,\tfrac12r_z^2,r_xr_y,r_xr_z,r_yr_z].
$$

The first three coefficients represent the gradient multiplied by $h_c$. The remaining six represent the symmetric Hessian multiplied by $h_c^2$. In pseudo-2D, only x, y, xx, yy and xy are fitted.

## Weighted fit

Start with two neighbour rings and expand as needed for numerical rank and sample count. Periodic neighbours use translated positions.

For each sample, define:

$$
\delta\phi_n=\phi_n-\phi_c,\qquad
w_n=\frac{1}{\max(\|\mathbf r_n\|,10^{-10})}.
$$

Solve the boundary-constrained least-squares problem:

$$
\min_{\mathbf a_c}\sum_n w_n^2
\left[\mathbf b(\mathbf r_n)\mathbf a_c-\delta\phi_n\right]^2,
\qquad C\mathbf a_c=\mathbf d.
$$

Neighbour values are cell-centre samples. Insufficient numerical rank raises an error.

## QR factorisation

Let $A$ contain the polynomial rows, $D=\operatorname{diag}(w_n)$, and $S$ contain the column norms of $DA$:

$$
DA S^{-1}=QR,\qquad B=R^{-T}S^{-1},\qquad
\mathbf z=Q^T D\,\delta\boldsymbol\phi.
$$

Without boundary constraints, $\mathbf a_c=B^T\mathbf z$. `quadratic_factor` stores $B$; `sample_weights` stores the active entries $w_nQ_{nj}$. The fit uses QR rather than normal equations.

## Boundary constraints

**Dirichlet:** impose the prescribed face-average value. With face covariance $\Sigma_f$ and reconstructed Hessian $H_c$:

$$
\langle p_c\rangle_f=p_c(\mathbf x_f)+\tfrac12 H_c:\Sigma_f=\phi_{bc,f}.
$$

This supplies a row of $C$ with right-hand side $\phi_{bc,f}-\phi_c$.

**Neumann:** impose the prescribed normal derivative:

$$
(\mathbf n_f\cdot\nabla_r\mathbf b)\mathbf a_c
=h_c\left(\frac{\partial\phi}{\partial n}\right)_{bc,f}.
$$

Split pieces sharing a parent face, physical tag and constraint type are combined using face-area weights. Pseudo-2D cap rows are skipped because the polynomial has zero z derivative. Overlapping masks or dependent constraints raise errors.

## Constrained coefficient map

Normalise the transformed constraint rows and factor them:

$$
W=CB^T,\qquad S_b=\operatorname{diag}(\|W_i\|_2),\qquad
(S_b^{-1}W)^T=Q_cR_c.
$$

Split $Q_c$ into constrained columns $Q_b$ and free columns $Q_f$. Let $R_b$ be the square constrained block of $R_c$:

$$
P=B^TQ_fQ_f^T,\qquad T=B^TQ_bR_b^{-T}S_b^{-1},
$$

$$
\boxed{\mathbf a_c=P\mathbf z+T\mathbf d.}
$$

`inverse` stores $P$; `lifting` stores the boundary contribution $T$ distributed over the face slots. Without constraints, $P=B^T$ and $T=0$.

The pressure, velocity and polymer masks produce `q_pressure`, `q_velocity` and `q_polymer`. `q_internal` has no boundary constraints; `q_tau` aliases `q_polymer`.
