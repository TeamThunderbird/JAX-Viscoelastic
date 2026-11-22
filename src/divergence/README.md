# Advection

`divergence_advection` selects the transport scheme used for momentum and polymer advection. Exactly one option must be enabled:

```python
USE_CUBISTA = True
USE_SOU = False
USE_MUSCL = False
USE_UPWIND = False
```

Momentum advection remains controlled by `USE_MOMENTUM_CONVECTION`.

## Conservative flux sum

Every scheme evaluates the same finite-volume transport term:

$$
\nabla\cdot(\mathbf u\phi)\approx
\frac{1}{V_c}\sum_{f\in c}s_{cf}F_f\phi_f.
$$

$F_f$ is the supplied integrated volume flux, $\phi_f$ the transported face value, and $V_c$ the cell volume. The sign is +1 for the owner and −1 for the neighbour. The scheme determines $\phi_f$; the shared flux and signed cell sum provide conservation.

## Available schemes

| Function | Face interpolation used |
|---|---|
| `divergence_upwind` | Donor-cell value selected by the sign of the face flux |
| `divergence_SOU` | Upwind quadratic reconstruction, including gradient, Hessian and face covariance |
| `divergence_muscl` | Blend of central and upwind quadratic face reconstructions using `theta` |
| `divergence_cubista` | Nonuniform CUBISTA piecewise interpolation with a reconstructed upstream point and a face-skew correction |

SOU uses the quadratic face average:

$$
\phi_f=\phi_{\mathrm{upwind}}+\nabla\phi_{\mathrm{upwind}}\cdot\Delta\mathbf x
+\tfrac12\Delta\mathbf x^TH_{\mathrm{upwind}}\Delta\mathbf x
+\tfrac12H_{\mathrm{upwind}}:\Sigma_f.
$$

The displacement runs from the upwind cell centre to the face centroid. The Hessian describes curvature, and the face covariance supplies the quadratic averaging correction.

MUSCL uses:

```text
face value = theta * central reconstruction
           + (1-theta) * upwind reconstruction
```

The central reconstruction uses `interp_weight` to blend the two cell-side reconstructions. MUSCL expects a multicomponent field; the momentum and polymer paths supply three and nine components respectively.

CUBISTA reconstructs a virtual upstream value from the upwind gradient and applies the nonuniform-mesh formula with normalised upwind position 0.5. The stencil is shifted through the actual face to account for skewness. Normalised values outside (0, 1) retain the shifted upwind value; invalid geometry falls back to the donor-cell value.

## Optional Venkat limiter

`USE_VENKATAKRISHNAN_LIMITER=True` limits SOU and MUSCL. It does not modify CUBISTA or first-order upwind.

`neighbour_bounds` obtains local field minima and maxima from connected cells and prescribed Dirichlet values. The limiter compares the proposed high-order correction `delta_HO` with the available change to the appropriate bound, `delta_lim`:

```text
limiter = (delta_lim² + 2*delta_lim*delta_HO + eps2)
        / (delta_lim² + delta_lim*delta_HO + 2*delta_HO² + eps2)
```

Here `eps2 = (K*h_U)**3`, `K=0.1`, and `h_U = limiter_volume**(1/3)`. Pseudo-2D uses the supplied in-plane `limiter_volumes`; 3D uses cell volumes. A zero correction receives limiter 1.

The smallest face limiter for each cell/component is applied to its reconstructed correction. Prescribed Dirichlet faces and pseudo-2D caps do not reduce that cell limiter.

## Boundary values

Dirichlet values override the boundary reconstruction. Other boundaries use the owner-side reconstruction, with Venkat limiting where enabled. First-order upwind uses the owner value on those boundaries.

Internal and periodic connections use the flux direction to select the donor. The supplied conservative flux remains unchanged by all four schemes.

