# Polymer and log-conformation

This is the mathematics evaluated by `polymer.py`. Tensor equations below are evaluated independently in each cell unless a face sum is shown.

## 1. Conformation and its logarithm

`polymerMatrix` expands six components in the order **xx, yy, zz, xy, xz, yz** into a symmetric tensor. `polymerVector` extracts those same components. Face transport uses all nine entries in row order.

`polymerValues` diagonalises log-conformation:

$$
\boldsymbol\Psi=R\,\mathrm{diag}(\mu_1,\mu_2,\mu_3)R^T,
\qquad \lambda_i=\exp(\mu_i),
$$

$$
\mathbf A=R\,\mathrm{diag}(\lambda_1,\lambda_2,\lambda_3)R^T.
$$

Here $R$ contains the eigenvectors, $\mu_i$ are log-conformation eigenvalues, and $\lambda_i$ are conformation eigenvalues. `matrix_exp_3x3` performs the same exponential for one tensor.

## 2. FENE-P factor, stress and relaxation

The conformation equation represented by these terms is

$$
\partial_t\mathbf A+\mathbf u\cdot\nabla\mathbf A
=(\nabla\mathbf u)\mathbf A+\mathbf A(\nabla\mathbf u)^T
-\frac{f\mathbf A-\mathbf I}{Wi}+\mathbf D_A.
$$

`L` controls finite extensibility. The factor used in `polymerReaction` is

$$
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf A)}.
$$

Equilibrium is $\mathbf A=\mathbf I$, giving $f=1$. In the Oldroyd-B limit, $L\rightarrow\infty$ and $f\rightarrow1$.

`tau_stress` returns the dimensionless tensor

$$
\boldsymbol\tau=f\mathbf A-\mathbf I,
\qquad f=\frac{L^2-3}{\max(L^2-\mathrm{tr}(\mathbf A),\texttt{eps})}.
$$

The `eps` floor belongs to this stress evaluation. The reaction calculation uses the unfloored factor above. The calling momentum equation supplies the multiplier $(1-\beta)/(Re\,Wi)$; it is not included in `tau_stress` or `div_tau`.

In log variables, the relaxation contribution is

$$
\mathbf{relaxation}=\frac{\mathbf A^{-1}-f\mathbf I}{Wi},
\qquad
\mathbf A^{-1}=R\,\mathrm{diag}(1/\lambda_i)R^T.
$$

## 3. Log-conformation stretching

`gradient` supplies $\nabla\mathbf u$, with entry $\partial u_i/\partial x_j$. The velocity boundary values and conservative face flux are passed to that existing gradient operator.

`polymerStretch` rotates the gradient into the conformation eigenbasis:

$$
M=R^T(\nabla\mathbf u)R.
$$

Its diagonal stretching entries are $2M_{ii}$. For each pair $i<j$, `log_stretch_pair` uses

$$
d=\log\lambda_j-\log\lambda_i,\qquad a=|d|,\qquad q=\exp(-a).
$$

For $a>0$, the pair factor is $a/(1-\exp(-a))$, evaluated with `expm1`. At $a=0$ its value is 1. The off-diagonal stretching entry is

$$
W_{ij}=W_{ji}=
\begin{cases}
\dfrac{a}{1-\exp(-a)}(M_{ij}+qM_{ji}),&d>0,\\
M_{ij}+M_{ji},&d=0,\\
\dfrac{a}{1-\exp(-a)}(qM_{ij}+M_{ji}),&d<0.
\end{cases}
$$

Together with $W_{ii}=2M_{ii}$, this gives

$$
\mathbf{stretching}=RWR^T.
$$

The explicit-stage functions store the off-diagonal part as `W` and the diagonal part as `2*B`. Their sum is the same stretching tensor. `polymerReaction` adds stretching and relaxation.

## 4. Log-conformation advection

`polymerAdvection` passes the nine log-tensor entries to `divergence_advection` and extracts the six symmetric entries afterwards. Component by component, the existing advection module evaluates

$$
\mathbf{advection}_c=\frac{1}{V_c}\sum_{f\in c}s_{cf}F_f\boldsymbol\Psi_f.
$$

$F_f$ is the supplied volume flux; $s_{cf}$ is +1 for the owner and −1 for the neighbour. Face values use the selected advection scheme and the polymer boundary data.

`polymerRhs` evaluates

$$
\mathbf{RHS}=\mathbf{stretching}+\mathbf{relaxation}
-\mathbf{advection}+\mathbf D_\Psi.
$$

The conservative advection form represents $\mathbf u\cdot\nabla\boldsymbol\Psi$ when the supplied flux satisfies discrete continuity.

## 5. Optional conformation diffusion

`MAD_diffusion` reconstructs gradients of the nine conformation entries. It sums their gradient magnitudes:

$$
Q_c=\sum_{i,j}\sqrt{\sum_k(\partial_k A_{ij})_c^2},
\qquad Q_{\max}=\max_c Q_c.
$$

The local coefficient is

$$
\kappa_c=
\begin{cases}
\texttt{kMAD}\,Q_c/Q_{\max},&Q_{\max}>0,\\
0,&Q_{\max}=0.
\end{cases}
$$

The conformation contribution is specifically

$$
\mathbf D_A=\kappa_c\,\texttt{laplacian\_A}(\mathbf A).
$$

This is a cell coefficient multiplying the Laplacian; the code does not evaluate $\nabla\cdot(\kappa\nabla\mathbf A)$.

To transform it into log variables, the code rotates $\mathbf D_A$ into the conformation eigenbasis and multiplies each entry by

$$
G_{ij}=
\begin{cases}
\dfrac{\log\lambda_i-\log\lambda_j}{\lambda_i-\lambda_j},
&|\lambda_i-\lambda_j|\ge\texttt{eps},\\
\dfrac{2}{\lambda_i+\lambda_j},&|\lambda_i-\lambda_j|<\texttt{eps}.
\end{cases}
$$

$$
\mathbf D_\Psi=R\left[G\odot(R^T\mathbf D_A R)\right]R^T.
$$

$\odot$ means entrywise multiplication. `kMAD=0` disables this contribution in the stage equations. The diffusion-gradient call uses the conformation boundary values, polymer masks and zero prescribed normal derivatives.

## 6. Local reaction Jacobian

`polymerJacobian` returns a 6×6 derivative in each cell. Each column corresponds to one of the six symmetric log-tensor components.

For a unit perturbation tensor $Z$, let $\widehat Z=R^TZR$. The inverse-exponential divided difference is

$$
C_{ij}=\max(1/\lambda_i,1/\lambda_j)
\begin{cases}
\dfrac{1-\exp(-|\mu_i-\mu_j|)}{|\mu_i-\mu_j|},&\mu_i\ne\mu_j,\\
1,&\mu_i=\mu_j.
\end{cases}
$$

The positive quantity stored as `inverseDerivative` is

$$
R(C\odot\widehat Z)R^T.
$$

The trace and FENE-factor derivatives are

$$
\delta\mathrm{tr}(\mathbf A)=\sum_i\lambda_i\widehat Z_{ii},
\qquad
\delta f=\frac{f\,\delta\mathrm{tr}(\mathbf A)}{L^2-\mathrm{tr}(\mathbf A)}.
$$

The relaxation derivative is therefore

$$
\delta\mathbf{relaxation}
=-\frac{R(C\odot\widehat Z)R^T+\delta f\,\mathbf I}{Wi}.
$$

Stretching is differentiated by a central difference in the selected six-component direction:

$$
\delta\mathbf{stretching}\approx
\frac{\mathbf{stretching}(P+\eta e_j)-\mathbf{stretching}(P-\eta e_j)}{2\eta},
$$

$$
\eta=\epsilon_{\mathrm{machine}}^{1/3}(1+|P_j|).
$$

Here $P$ is the six-component log-conformation vector and $e_j$ selects one component. The two derivatives are added to form the reaction Jacobian. `jax.lax.map` evaluates its six columns.

## 7. Fully implicit polymer stage

`implicitPolymer` receives `known`, a guess, velocity, face flux and the stage size `h`. It computes the velocity gradient once, then holds velocity and flux fixed during the nonlinear solve.

The full residual is

$$
r(P)=P-\texttt{known}-h\,\mathbf{RHS}(P).
$$

The convergence norm is the largest absolute component over all cells. Its target is

$$
\texttt{target}=\texttt{POLYMER\_ATOL}
+\texttt{POLYMER\_RTOL}\max(1,\|\texttt{known}\|_\infty).
$$

At each Picard iteration, `base` is the current iterate. Advection is linearised there using a JAX Jacobian-vector product:

$$
\mathbf{advection}(P)\approx
\mathbf{advection}(\texttt{base})
+\mathbf{advection}'(\texttt{base})(P-\texttt{base}).
$$

Optional diffusion is held at `base` during that Picard iteration. Reaction is evaluated at the current Newton iterate. This defines the `frozenResidual` used by the inner Newton solve.

For a correction $Z$, the Newton matrix action is

$$
Z+h\,\mathbf{advection}'(\texttt{base})Z-h\,J_{\mathrm{reaction}}Z.
$$

The preconditioner solves the local 6×6 systems

$$
(I_6-hJ_{\mathrm{reaction}})z=v.
$$

Right-preconditioned GMRES solves the residual equation after scaling its right-hand side by the residual's Euclidean norm. The returned correction is scaled back afterwards. Its settings are `tol=1e-11`, `atol=0`, `restart=30`, `maxiter=10`. The separately checked linear residual must satisfy

$$
\|\mathrm{matrix\ action}(\mathrm{change})+\mathrm{frozenResidual}\|_2
\le10^{-8}\|\mathrm{frozenResidual}\|_2.
$$

The line search starts with the full correction and halves it up to 20 times. Acceptance requires a finite, strictly smaller maximum residual and, in every cell,

$$
\lambda_i>0,\qquad\lambda_i\text{ finite},\qquad\sum_i\lambda_i<L^2.
$$

Inner Newton iterations target `0.1*target`. The outer loop recomputes the full nonlinear residual and uses `POLYMER_MAX_PICARD`; the inner loop uses `POLYMER_MAX_NEWTON`. A failed linear solve or line search marks the stage unsuccessful. Final success also requires admissibility and the full residual no larger than `target`.

The function returns the six-component log tensor, conformation, eigenvalues/eigenvectors, full polymer RHS, success flag and maximum residual.

## 8. Explicit-transport polymer stages

`fene_stage1` and `fene_stage2` are the path used when `USE_IMPLICIT_POLYMER=False`. Transport, stretching and optional diffusion are explicit; relaxation remains implicit.

Write their non-relaxation RHS as

$$
\mathbf H=-\mathbf{advection}+\mathbf{stretching}+\mathbf D_\Psi.
$$

The first stage forms

$$
\boldsymbol\Psi_{\mathrm{known},1}
=\boldsymbol\Psi_n+\gamma\,\Delta t\,\mathbf H_n.
$$

It diagonalises this known tensor and applies `implicit_log_relaxation` with `coe = gamma*dt/Wi`. The relaxed eigenvalues and the known tensor's eigenvectors reconstruct both $\boldsymbol\Psi_1$ and $\mathbf A_1$.

The second stage forms

$$
\boldsymbol\Psi_{\mathrm{known},2}=\boldsymbol\Psi_n
+\Delta t\left[\delta\mathbf H_n+(1-\delta)\mathbf H_1
+(1-\gamma)\frac{\mathbf A_1^{-1}-f_1\mathbf I}{Wi}\right].
$$

It uses the same relaxation stage size. The supplied ARS222 coefficients are $\gamma=1-1/\sqrt2$ and $\delta=1-1/(2\gamma)$. Each function uses its supplied stage velocity and conservative flux for stretching and transport. If `U_bc` is omitted, the stored velocity boundary values are used.

## 9. Implicit eigenvalue relaxation

`implicit_log_relaxation` solves, for each eigenvalue,

$$
\mu_i-\mu_{\mathrm{known},i}
=c\left(\frac{1}{\lambda_i}-f\right),
\qquad \lambda_i=\exp(\mu_i),\qquad c=\texttt{coe}.
$$

For a trial $f$, the code sets

$$
a_i=\log c-\mu_{\mathrm{known},i}+cf
$$

and solves

$$
\exp(z_i)+z_i=a_i,\qquad\lambda_i=c\exp(-z_i).
$$

Eight Newton updates use derivative $\exp(z_i)+1$. The initial $z_i$ is $a_i$ when $a_i\le1$ and $\log(\max(a_i,10^{-30}))$ otherwise.

The remaining scalar equation is

$$
G(f)=\sum_i\lambda_i-\left[L^2-\frac{L^2-3}{f}\right]=0,
$$

with derivative

$$
G'(f)=-\sum_i\frac{c\lambda_i^2}{\lambda_i+c}-\frac{L^2-3}{f^2}.
$$

The lower bound starts at $(L^2-3)/L^2$ and the upper bound at 2. The upper bound is doubled where $G(f)>0$, for 30 expansion passes. The initial trial is the bracket midpoint.

Thirty safeguarded Newton passes update the bracket according to the sign of $G$. A finite Newton trial strictly inside the updated bracket is used; otherwise the midpoint is used. Iterates are retained once

$$
|G(f)|<10^{-12}\left(L^2+\sum_i\lambda_i\right).
$$

One final Newton correction is accepted if finite and inside the bracket, including its endpoints. The function returns $\mu_i=\log\lambda_i$, the eigenvalues and $f$.

Its success test requires finite trace and $f$, $f\ge(L^2-3)/L^2$, $0<\sum_i\lambda_i<L^2$, and

$$
\frac{|G(f)|}{L^2+\sum_i\lambda_i}<10^{-10}.
$$

The reported diagnostics are the maximum known/final traces and the corresponding minimum extensibility gaps, `L² - maximum trace`.

## 10. Polymer stress divergence

`div_tau` first recovers cell conformation from the supplied stress:

$$
f=1+\frac{\mathrm{tr}(\boldsymbol\tau)}{L^2},
\qquad \mathbf A=\frac{\boldsymbol\tau+\mathbf I}{f}.
$$

This inversion corresponds to the unfloored FENE-P stress relation in the admissible range.

The existing polymer reconstruction matrices produce the two face-side conformation values:

```text
owner face value     = E[0] * cell conformation + EB[0] * boundary conformation
neighbour face value = E[1] * cell conformation + EB[1] * boundary conformation
```

Connected faces use `interp_weight * owner + (1-interp_weight) * neighbour`. Boundary faces use prescribed conformation where `psi_dirichlet_faces` is true, and the reconstructed owner-side value elsewhere.

Tensor symmetry removes normal–tangential cross entries. On a general symmetry plane, `tensor_boundary` applies reflection averaging:

$$
\mathbf A_f\leftarrow\tfrac12(\mathbf A_f+T\mathbf A_fT),
\qquad T=\mathbf I-2\mathbf n\mathbf n^T.
$$

Here $\mathbf n$ is the unit normal. The axis-aligned path zeros the entries selected by `tensor_symmetry_odd`.

The signed face sums evaluate each derivative:

$$
(\partial_k A_{ij})_c\approx
\frac{1}{V_c}\sum_{f\in c}s_{cf}(A_{ij})_f(S_f)_k.
$$

$\mathbf S_f$ is the oriented face area vector. Pseudo-2D sets every derivative in the extrusion direction to zero. The code then forms

$$
(\nabla\cdot\mathbf A)_i=\sum_j\partial_j A_{ij},
\qquad (\nabla\mathrm{tr}\mathbf A)_k=\sum_j\partial_k A_{jj},
$$

$$
\nabla f=\frac{f^2}{L^2-3}\nabla\mathrm{tr}(\mathbf A),
\qquad
\mathbf{force}=f\nabla\cdot\mathbf A+\mathbf A\nabla f.
$$

These are the operations used for $\nabla\cdot\boldsymbol\tau$. The code applies the product rule to reconstructed conformation derivatives; it does not directly sum a separately reconstructed face stress. The three force components are returned separately.

## References supplied with the solver

- Fattal and Kupferman (2004), *Constitutive laws for the matrix-logarithm of the conformation tensor*: log-conformation formulation.
- Yamani and McKinley (2023), *Master curves for FENE-P fluids in steady shear flow*: FENE-P constitutive model.
- Richter, Iaccarino and Shaqfeh (2010), *Simulations of three-dimensional viscoelastic flows past a circular cylinder at moderate Reynolds numbers*: conformation transport and diffusion context. That paper uses constant conformation diffusivity; the optional locally scaled `MAD_diffusion` above is the implementation in this module.
