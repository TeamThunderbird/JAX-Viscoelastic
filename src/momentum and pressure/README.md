# Momentum and pressure

`momentum.py` contains momentum prediction, Oliveira face momentum, Ham pressure correction, pressure recovery and their linear solves. The timestepper supplies stage histories and stage sizes.

## Momentum terms

`explicitMomentum` evaluates polymer force, optional momentum advection and imposed forcing:

$$
\mathbf E=\frac{1-\beta}{Re\,Wi}\nabla\cdot\boldsymbol\tau
-\nabla\cdot(\mathbf u\mathbf u)+\mathbf{forcing}.
$$

The advection term is included only when `USE_MOMENTUM_CONVECTION=True`, using the selected advection scheme.

`momentum_viscosity` applies the complete existing linear operator:

$$
\mathbf V(\mathbf U)=\frac{L\mathbf U-(1-\beta)K\mathbf U}{Re}.
$$

Here `L` is the quadratic velocity Laplacian. `K` uses reconstructed face-centroid gradients internally and the same physical-boundary diffusion treatment. Both include their prescribed boundary-value contributions and coupled boundary corrections.

For stage size `h`, `lhs_operator_ars` applies the homogeneous operator

$$
\mathbf U-h\mathbf V_0(\mathbf U).
$$

The subscript 0 means zero prescribed boundary values. `momentum_predictor` solves this equation with the supplied right-hand side. Boundary lifts are added separately in the stage assembly.

## Face flux and pressure gradient

`faceAverage` interpolates cell vectors to faces, including boundary contributions when supplied. `velocity_flux_linear` evaluates the cell-velocity part of the volume flux; `reconstruct_F` adds prescribed boundary contributions:

$$
F_f=\mathbf U_f\cdot\mathbf S_f.
$$

$\mathbf S_f$ is the oriented face area vector. Slip and symmetry faces have zero normal flux.

`facePressure` starts with the adjacent-cell average of the cell pressure gradient. It corrects that vector so its normal flux matches the existing Ham pressure flux:

$$
(\nabla p)_f=\overline{\nabla p}_f
+\frac{\mathbf d_f}{\mathbf S_f\cdot\mathbf d_f}
\left[J_f(p)-\overline{\nabla p}_f\cdot\mathbf S_f\right].
$$

$\mathbf d_f$ joins the cell centres internally and runs from owner centre to face centroid at a boundary. `J` is the assembled Ham pressure face-flux operator, including prescribed pressure contributions when supplied.

`pressure_poisson` applies the assembled matrix corresponding to minus the signed face divergence of `J`, with the existing pressure-reference treatment.

## Oliveira face momentum

The independent face velocity is `W`; its volume flux is `W dot Sf`. `buildFaceMomentum` obtains cell momentum coefficients from the negative diagonal of `L/Re` and interpolates them to faces. Tilted coupled boundaries retain their existing 3×3 blocks.

The total face momentum balance used by the stage equations is

$$
\partial_t\mathbf W
=I(\mathbf E+\mathbf V)+a_f I\mathbf U-a_f\mathbf W-(\nabla p)_f.
$$

`I` denotes `faceAverage` without prescribed-value additions, and $a_f$ is the face momentum coefficient or block. `faceWeighted` evaluates $a_f I\mathbf U$; `face_drag` evaluates $a_f\mathbf W$. `faceRhs` supplies the implicit part; the timestepper adds the explicit force interpolation.

`faceStageVelocity` evaluates the corresponding stage equation:

$$
(\mathbf I+h a_f)\mathbf W
=\mathbf W_{\mathrm{known}}-I\mathbf U_{\mathrm{known}}
+I\mathbf U+h a_f I\mathbf U
-h\left[(\nabla p)_f-I\nabla p\right].
$$

`face_solve` solves the diagonal or coupled face system. `faceBoundary` applies prescribed velocity components and removes normal velocity at impermeable faces. Coupled slip/symmetry blocks are solved in the tangential plane.

`steadyFace` evaluates the zero-time-derivative face balance. `prepareState` adds face history when required and matches its normal flux to the stored conservative flux.

## Coupled pressure correction

`solveFaceStage` solves the actual stage momentum equation together with face continuity:

$$
\mathbf U-h\mathbf V(\mathbf U)+h\nabla p
=\mathbf U_{\mathrm{known}},
\qquad D F=0.
$$

`D` is the signed face-to-cell sum. Boundary lifts are included in the momentum equation. `faceCorrection`, `faceStageChange` and `faceCorrectionBatch` evaluate and solve the corresponding homogeneous increments.

The correction updates cell velocity and pressure together. Here $\Delta\mathbf v$ is the velocity increment and $\phi$ is the pressure increment:

$$
\mathbf U\leftarrow\mathbf U+h(\Delta\mathbf v-\nabla\phi),
\qquad p\leftarrow p+\phi.
$$

The stage face velocity and conservative flux are then reevaluated. Success requires both the momentum and continuity residuals to converge.

The retained `coupled_pressure_correction` path uses the cell-velocity flux reconstruction. Its flux update is

$$
F_{\mathrm{new}}=F_{\mathrm{pred}}
+h\,F_0(\Delta\mathbf v)-hJ(\phi).
$$

$F_0$ is `velocity_flux_linear`. Its pressure increment is scaled by `h/pressure_step`, preserving the supplied stage pressure interval. `momentum_stage` retains the existing explicit-polymer stage path and its ARS coefficients.

## Endpoint pressure

`recoverFacePressure` differentiates face continuity using the current momentum forces and face history. Prescribed face-velocity derivatives come from `velocity_bcs` through a JAX directional derivative. Prescribed pressure contributions are included as a separate boundary lift.

It forms the pressure right-hand side from that face acceleration and solves it with `compactPressure`. This recovers endpoint pressure separately from the stage pressure.

`recover_pressure` retains the cell-velocity recovery path. It checks the reconstructed continuity residual against its roundoff estimate, applies the existing velocity projection if needed, and solves the cell pressure equation formed from momentum forces and boundary time derivatives.

`endpoint_pressure` returns stored endpoint pressure when available, otherwise uses the existing recovery path.

## Linear solves and pressure reference

Momentum prediction uses GMRES with the velocity multigrid preconditioner. Coupled corrections use right-preconditioned GMRES and the existing continuity-row scaling. Pressure solves use the pressure AMG hierarchy; cell pressure recovery can use the configured cached direct solver.

The routines check the true equation residual and retain the existing tolerances and correction-batch limits. Cell pressure solves project out the supplied nullspace modes and enforce compatibility. Pressure updates use the existing `normalise_pressure` reference convention.

