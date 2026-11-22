# Laplacian

This module evaluates quadratic diffusion for velocity, scalar fields and conformation tensors. It uses the existing WLS reconstruction and signed face-to-cell sum.

## Conservative diffusion

The Laplacian is evaluated from integrated normal-gradient fluxes:

$$
\nabla^2\phi\approx\frac{1}{V_c}\sum_{f\in c}s_{cf}\,\mathrm{flux}_f.
$$

Each connected face has one shared flux. The owner receives it with a positive sign and the neighbour with a negative sign.

## Momentum diffusion

`laplacian_momentum_quadratic` applies the assembled velocity Laplacian and its boundary-value contribution:

```text
Laplacian = cell operator * velocity + boundary operator * prescribed velocity
```

Components share an operator when their boundary treatments match. Otherwise, separate component operators are used. Coupled slip and symmetry boundaries include their assembled corrections.

## Reconstructed diffusion

`laplacian_quadratic` evaluates the flux directly from the reconstructed gradients and Hessians:

```text
flux = alpha * (neighbour value - owner value - curvature correction)
     + face gradient dot k
```

`alpha` is the orthogonal diffusion coefficient. `k` is the nonorthogonal part of the face area vector. On a boundary, the prescribed value replaces the neighbour value.

The gradient at a face centroid includes the Hessian contribution. Connected faces blend the owner and neighbour gradients using `interp_weight`.

The curvature correction accounts for the quadratic displacement from each cell centre. Boundary fluxes also include the face-covariance correction for face averaging. For three-component fields, boundary gradients and Hessians use `q_internal`, matching the assembled velocity boundary treatment. Interior reconstruction is unchanged.

## Boundary fluxes

- **Dirichlet:** use the prescribed face value in the reconstructed flux.
- **Neumann:** use the prescribed normal derivative multiplied by face area.
- **Tensor symmetry:** retain the flux components allowed by reflection symmetry.
- **Coupled slip/symmetry:** combine the reconstructed normal velocity flux with the prescribed tangential derivative flux.

Other unassigned boundary fluxes are zero. The resulting fluxes are summed and divided by cell volume.

## Conformation diffusion

`laplacian_A` reshapes the conformation tensor into nine components, applies `laplacian_quadratic` with the polymer boundary data, and restores the tensor shape.

These functions return the Laplacian itself. Viscosity and other diffusion coefficients are applied by the calling equations.

