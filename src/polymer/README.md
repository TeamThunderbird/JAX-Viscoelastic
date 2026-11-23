````markdown
# Polymer and log-conformation

`polymer.py` evaluates polymer transport, stretching, relaxation, stress and the polymer stage solves.

## Conformation and stress

The stored tensor is the symmetric logarithm of conformation:

$$
\boldsymbol\Psi=\log\mathbf A,
\qquad
\mathbf A=\exp\boldsymbol\Psi.
$$

`polymerMatrix` and `polymerVector` convert between a symmetric tensor and its six independent components: **xx, yy, zz, xy, xz, yz**. Face transport uses all nine tensor entries.

`polymerValues` recovers conformation by exponentiating the log-conformation eigenvalues. `matrix_exp_3x3` performs the same operation for one tensor:

$$
\boldsymbol\Psi=R\,\mathrm{diag}(\mu_i)R^T,
\qquad
\mathbf A=R\,\mathrm{diag}(e^{\mu_i})R^T.
$$

Here, `R` contains the eigenvectors and the eigenvalues of log-conformation are $\mu_i$.

The FENE-P factor and polymer stress are

$$
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf A)},
\qquad
\boldsymbol\tau=f\mathbf A-\mathbf I.
$$

`L` controls finite extensibility. At equilibrium, $\mathbf A=\mathbf I$ and $f=1$. Large `L` gives the Oldroyd-B limit.

`tau_stress` applies the `eps` floor to the denominator. The momentum equation supplies the separate multiplier $(1-\beta)/(Re\,Wi)$.

## Stretching, relaxation and advection

The conformation equation is

$$
\partial_t\mathbf A+\mathbf u\cdot\nabla\mathbf A
=(\nabla\mathbf u)\mathbf A
+\mathbf A(\nabla\mathbf u)^T
-\frac{f\mathbf A-\mathbf I}{Wi}
+\mathbf D_A.
$$

`polymerStretch` evaluates stretching in log variables. It rotates the velocity gradient into the conformation eigenbasis, evaluates stretching, then rotates back. `log_stretch_pair` handles the off-diagonal terms, including coincident eigenvalues.

The velocity gradient comes from `gradient`, using the supplied conservative face flux.

Relaxation in log variables is

$$
\mathbf{relaxation}
=\frac{\mathbf A^{-1}-f\mathbf I}{Wi}.
$$

`polymerReaction` adds stretching and relaxation.

`polymerAdvection` evaluates conservative transport using the divergence theorem:

$$
\mathbf{advection}_{\mathrm{cell}}
=\frac{1}{V_{\mathrm{cell}}}
\sum_{\mathrm{faces}}
F_{\mathrm{outward}}\boldsymbol\Psi_{\mathrm{face}}.
$$

`F` is the volume flux. Face values use the selected advection scheme and polymer boundary data.

`polymerRhs` combines these terms:

```text
polymer RHS = stretching + relaxation - advection + optional diffusion
```

## Implicit polymer solve

`implicitPolymer` solves the stage equation

$$
\boldsymbol\Psi_{\mathrm{stage}}
=\boldsymbol\Psi_{\mathrm{known}}
+h\,\mathbf{RHS}(\boldsymbol\Psi_{\mathrm{stage}}).
$$

The known tensor and stage size `h` are supplied by the timestepper. Velocity, its gradient and face flux remain fixed during this solve.

Picard iterations update the advection linearisation and optional diffusion contribution. Inner Newton iterations use right-preconditioned GMRES with local six-component reaction blocks.

`polymerJacobian` differentiates relaxation analytically and stretching by central differences. The line search requires a decreasing residual, finite positive conformation eigenvalues and trace below `L²`.

The final residual target is

```text
target = POLYMER_ATOL + POLYMER_RTOL * max(1, largest absolute known value)
```

Iteration limits are set by `POLYMER_MAX_PICARD` and `POLYMER_MAX_NEWTON`. The function returns the updated tensors, polymer RHS, convergence flag and residual.

## Explicit-transport option

`fene_stage1` and `fene_stage2` are used when `USE_IMPLICIT_POLYMER=False`. They use explicit advection, stretching and optional diffusion, with implicit relaxation.

Writing the non-relaxation contribution as

```text
non-relaxation RHS = stretching - advection + optional diffusion
```

the first-stage known tensor is

$$
\boldsymbol\Psi_{\mathrm{known},1}
=\boldsymbol\Psi_n
+\gamma\Delta t\,\mathbf{RHS}_{\mathrm{nonrelaxation},n}.
$$

The second-stage known tensor is

$$
\begin{aligned}
\boldsymbol\Psi_{\mathrm{known},2}
={}&\boldsymbol\Psi_n\\
&+\Delta t\left[
\delta\,\mathbf{RHS}_{\mathrm{nonrelaxation},n}
+(1-\delta)\,\mathbf{RHS}_{\mathrm{nonrelaxation},1}
+(1-\gamma)\frac{\mathbf A_1^{-1}-f_1\mathbf I}{Wi}
\right].
\end{aligned}
$$

The functions use the supplied ARS222 coefficients. `implicit_log_relaxation` solves for the log-conformation eigenvalues using safeguarded Newton iterations and bracketing, then reconstructs the tensors.

## Polymer stress divergence

`div_tau` reconstructs the nine stress components at faces using the existing quadratic polymer operators. These include the gradient, Hessian and face-area averaging terms.

Connected faces blend the owner and neighbour reconstructions using `interp_weight`. Both cells use the same face stress.

At a prescribed material boundary, stress is calculated from `A_bc` using `tau_stress`. Other boundaries use the owner-side quadratic reconstruction with the existing reconstruction constraints.

An unconstrained wall receives no prescribed stress or homogeneous normal derivative. Symmetry uses the existing tensor reflection treatment.

The polymer force follows directly from the divergence theorem:

$$
(\nabla\cdot\boldsymbol\tau)_{\mathrm{cell}}
=\frac{1}{V_{\mathrm{cell}}}
\sum_{\mathrm{faces}}
\boldsymbol\tau_{\mathrm{face}}\mathbf S_{\mathrm{outward}}.
$$

The code calculates face traction, sums it conservatively and divides by cell volume:

```text
face traction = face stress × oriented face area vector
polymer force = signed sum of face tractions / cell volume
```

`face_divergence` adds each internal traction to the owner and subtracts it from the neighbour. Internal face forces therefore cancel in the global balance, up to roundoff.

Pseudo-2D removes the extrusion component of `Sf` from this calculation.

The momentum multiplier `(1-beta)/(Re*Wi)` remains outside `div_tau`.

## Optional diffusion

`MAD_diffusion` sums the gradient magnitudes of the nine conformation components to obtain the local measure `Q`.

```text
kappa = kMAD * Q / maximum Q
conformation diffusion = kappa * laplacian_A(A)
```

When the maximum `Q` is zero, `kappa` is zero.

This is a coefficient multiplying the Laplacian. The result is transformed into log variables in the conformation eigenbasis using logarithmic divided differences and their coincident-eigenvalue limit.

`kMAD=0` disables this contribution in the polymer stage equations.
````
