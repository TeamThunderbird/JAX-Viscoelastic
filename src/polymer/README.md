# Polymer and log-conformation

`polymer.py` evaluates polymer transport, stretching, relaxation, stress and the polymer stage solves.

## Conformation and stress

The stored tensor is the symmetric logarithm of conformation:

$$
\boldsymbol\Psi=\log\mathbf A,\qquad\mathbf A=\exp\boldsymbol\Psi.
$$

`polymerMatrix` and `polymerVector` convert between a symmetric tensor and its six independent components: **xx, yy, zz, xy, xz, yz**. Face transport uses all nine tensor entries.

`polymerValues` recovers conformation by exponentiating the log-conformation eigenvalues. `matrix_exp_3x3` performs the same operation for one tensor:

$$
\boldsymbol\Psi=R\,\mathrm{diag}(\mu_i)R^T,
\qquad\mathbf A=R\,\mathrm{diag}(e^{\mu_i})R^T.
$$

Here $R$ contains the eigenvectors and $\mu_i$ are the log-conformation eigenvalues.

The FENE-P factor and polymer stress are

$$
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf A)},
\qquad\boldsymbol\tau=f\mathbf A-\mathbf I.
$$

`L` controls finite extensibility. At equilibrium, $\mathbf A=\mathbf I$ and $f=1$. Large `L` gives the Oldroyd-B limit.

`tau_stress` applies the existing `eps` floor to the denominator. The momentum equation supplies the separate multiplier $(1-\beta)/(Re\,Wi)$.

## Stretching, relaxation and advection

The conformation equation represented by the module is

$$
\partial_t\mathbf A+\mathbf u\cdot\nabla\mathbf A
=(\nabla\mathbf u)\mathbf A+\mathbf A(\nabla\mathbf u)^T
-\frac{f\mathbf A-\mathbf I}{Wi}+\mathbf D_A.
$$

`polymerStretch` evaluates stretching in log variables. It rotates the velocity gradient into the conformation eigenbasis, evaluates the diagonal and off-diagonal stretching entries, then rotates back. `log_stretch_pair` handles off-diagonal entries, including coincident eigenvalues. The velocity gradient comes from the existing `gradient` function with the supplied conservative face flux.

In log variables, relaxation is

$$
\mathbf{relaxation}=\frac{\mathbf A^{-1}-f\mathbf I}{Wi}.
$$

`polymerReaction` adds stretching and relaxation. `polymerAdvection` evaluates the conservative transport term component by component:

$$
\mathbf{advection}_c=\frac{1}{V_c}\sum_{f\in c}s_{cf}F_f\boldsymbol\Psi_f.
$$

$F_f$ is the supplied volume flux. The sign is +1 for the owner and −1 for the neighbour. Face values use the selected advection scheme and polymer boundary data.

`polymerRhs` combines these terms:

```text
polymer RHS = stretching + relaxation - advection + optional diffusion
```

## Implicit polymer solve

`implicitPolymer` solves the stage equation

$$
\boldsymbol\Psi_{\mathrm{stage}}
=\boldsymbol\Psi_{\mathrm{known}}+h\,\mathbf{RHS}(\boldsymbol\Psi_{\mathrm{stage}}).
$$

The known tensor and stage size `h` are supplied by the timestepper. Velocity, its gradient and face flux remain fixed during this solve.

Picard iterations update the advection linearisation and optional diffusion contribution. Inner Newton iterations solve the resulting nonlinear equation using right-preconditioned GMRES and local six-component reaction blocks.

`polymerJacobian` differentiates relaxation analytically and stretching by central differences. The line search requires a decreasing residual, finite positive conformation eigenvalues and trace below `L²`.

The final residual is checked against:

```text
target = POLYMER_ATOL + POLYMER_RTOL * max(1, largest absolute known value)
```

Iteration limits are set by `POLYMER_MAX_PICARD` and `POLYMER_MAX_NEWTON`. The function returns the updated tensors, polymer RHS, convergence flag and residual.

## Explicit-transport option

`fene_stage1` and `fene_stage2` are used when `USE_IMPLICIT_POLYMER=False`. They use explicit advection, stretching and optional diffusion, with implicit relaxation.

Calling their non-relaxation contribution $\mathbf H$, the known tensors for the two stages are

$$
\boldsymbol\Psi_{\mathrm{known},1}
=\boldsymbol\Psi_n+\gamma\Delta t\,\mathbf H_n,
$$

$$
\boldsymbol\Psi_{\mathrm{known},2}=\boldsymbol\Psi_n
+\Delta t\left[\delta\mathbf H_n+(1-\delta)\mathbf H_1
+(1-\gamma)\frac{\mathbf A_1^{-1}-f_1\mathbf I}{Wi}\right].
$$

The functions use the supplied ARS222 coefficients. `implicit_log_relaxation` solves the relaxation equation for the log-conformation eigenvalues using safeguarded Newton iterations and bracketing, then reconstructs the stage tensors.

## Polymer stress divergence

`div_tau` recovers conformation from stress:

$$
f=1+\frac{\mathrm{tr}(\boldsymbol\tau)}{L^2},
\qquad\mathbf A=\frac{\boldsymbol\tau+\mathbf I}{f}.
$$

It reconstructs conformation at faces using the existing polymer operators. Connected faces blend the owner and neighbour reconstructions. Boundary faces use prescribed conformation where specified, otherwise the owner-side reconstruction. Tensor symmetry removes normal–tangential cross entries.

The divergence theorem gives the conformation derivatives:

$$
(\partial_k A_{ij})_c\approx
\frac{1}{V_c}\sum_{f\in c}s_{cf}(A_{ij})_f(S_f)_k.
$$

$\mathbf S_f$ is the oriented face area vector. The force is evaluated using the product rule:

$$
\nabla\cdot\boldsymbol\tau
=f\nabla\cdot\mathbf A+\mathbf A\nabla f,
\qquad\nabla f=\frac{f^2}{L^2-3}\nabla\mathrm{tr}(\mathbf A).
$$

The code uses these reconstructed conformation derivatives rather than directly summing face stresses. Pseudo-2D sets derivatives in the extrusion direction to zero.

## Optional diffusion

`MAD_diffusion` sums the gradient magnitudes of the nine conformation components to obtain a local measure `Q`. Its coefficient and conformation contribution are

```text
kappa = kMAD * Q / maximum Q       (zero when maximum Q is zero)
conformation diffusion = kappa * laplacian_A(A)
```

This is a coefficient multiplying the Laplacian, not a divergence of a variable-coefficient gradient. The result is transformed into log variables in the conformation eigenbasis, using logarithmic divided differences with their coincident-eigenvalue limit.

`kMAD=0` disables this contribution in the polymer stage equations.
