# Polymer

This module contains log-conformation transport, FENE-P relaxation, polymer stress and the implicit polymer stage solve. Existing function names and stage coefficients are retained.

## Conformation and stress

The stored tensor is the symmetric logarithm of conformation:

$$
\boldsymbol\Psi=\log\mathbf A,\qquad\mathbf A=\exp\boldsymbol\Psi.
$$

`polymerMatrix` and `polymerVector` convert between a symmetric tensor and its six independent components: xx, yy, zz, xy, xz and yz. `polymerValues` recovers conformation by exponentiating the eigenvalues of log-conformation. `matrix_exp_3x3` performs the same recovery for one tensor.

The FENE-P factor and dimensionless stress are

$$
f=\frac{L^2-3}{L^2-\mathrm{tr}(\mathbf A)},\qquad
\boldsymbol\tau=f\mathbf A-\mathbf I.
$$

`tau_stress` uses the existing `eps` floor in the denominator. The momentum equation applies the stress coefficient separately. Large `L` gives the Oldroyd-B limit.

## Stretching, relaxation and transport

`polymerStretch` evaluates stretching in the conformation eigenbasis. `log_stretch_pair` includes the limit for coincident eigenvalues.

In log variables, relaxation is

$$
\frac{\mathbf A^{-1}-f\mathbf I}{Wi}.
$$

`polymerReaction` combines stretching and relaxation. `polymerAdvection` transports the nine log-tensor components using the selected advection scheme, then returns the six symmetric components.

`polymerRhs` combines these contributions:

```text
polymer RHS = stretching + relaxation - advection + optional diffusion
```

Velocity gradients use the existing `gradient` function with the supplied conservative face flux.

## Implicit stage

`implicitPolymer` solves

```text
stage value - known value - h * polymer RHS = 0
```

Velocity and face flux remain fixed during this solve. Picard iterations update the advection linearization; Newton corrections use right-preconditioned GMRES and local six-component reaction blocks.

`polymerJacobian` differentiates relaxation analytically and stretching by central differences. The existing line search requires a decreasing residual, positive finite conformation eigenvalues and trace below `L²`. The final stage is checked against `POLYMER_ATOL` and `POLYMER_RTOL`.

`fene_stage1` and `fene_stage2` retain the explicit transport/stretching path selected when `USE_IMPLICIT_POLYMER=False`. Its relaxation is solved by `implicit_log_relaxation`, using safeguarded Newton iterations and bracketing.

## Polymer force

`div_tau` reconstructs conformation at faces with the existing polymer operators. Connected faces blend the two reconstructions; boundary faces use prescribed or reconstructed values with tensor symmetry applied.

Face sums give conformation derivatives. The force is evaluated using

$$
\nabla\cdot(f\mathbf A-\mathbf I)
=f\,\nabla\cdot\mathbf A+\mathbf A\nabla f.
$$

Pseudo-2D removes derivatives in the extrusion direction.

## Optional diffusion

When `kMAD` is nonzero, `MAD_diffusion` scales `laplacian_A` using the local conformation-gradient magnitude relative to its domain maximum. The resulting conformation diffusion is transformed into log variables using eigenvalue divided differences, including their coincident-eigenvalue limit. With `kMAD=0`, this contribution is disabled.

