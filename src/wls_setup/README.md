# Quadratic weighted least-squares reconstruction

`build_wls` prepares a local quadratic polynomial for each cell. The polynomial describes how a field changes around the cell centre, using neighbouring values and the prescribed boundary conditions.

## 1. Describe the local variation

For a field such as velocity, pressure or log-conformation, use a quadratic expansion:

$$
\phi(\mathbf{x}_c+\Delta\mathbf{x})\approx
\phi_c+\nabla\phi_c\cdot\Delta\mathbf{x}
+\frac12\Delta\mathbf{x}^{T}H_c\Delta\mathbf{x}.
$$

- $\phi_c$ is the value at the cell centre $\mathbf{x}_c$.
- $\Delta\mathbf{x}$ is the displacement from that centre.
- $\nabla\phi_c$ is the gradient: the local slope.
- $H_c$ is the Hessian: the second derivatives describing curvature.

The cell value is fixed. The fit determines the slope and curvature.

In 3D there are three gradient components and six independent Hessian components. In pseudo-2D, only the x and y slopes and the xx, yy and xy curvature terms are fitted.

## 2. Choose neighbouring cells

Start with two rings of connected neighbours. Expand the stencil if more samples or independent directions are needed. Periodic neighbours are evaluated at their translated positions.

The neighbour positions must contain enough information to distinguish all fitted terms. If they do not, the code raises an error rather than silently reducing the polynomial order.

## 3. Fit the neighbour values

Choose the slope and curvature that minimise the weighted squared differences between the polynomial and the neighbouring cell values:

$$
\min\sum_{\text{neighbours}}w^2
\left(\text{predicted value}-\text{neighbour value}\right)^2.
$$

Closer neighbours receive more weight. The code first scales distances by the local cell length:

$$
h=V^{1/3},\qquad
\text{scaled distance}=\frac{\|\Delta\mathbf{x}\|}{h},\qquad
w=\frac{1}{\max(\text{scaled distance},10^{-10})}.
$$

Here $V$ is the cell volume. Scaling keeps the polynomial terms better conditioned; the physical gradient and Hessian correspond to division of the fitted scaled coefficients by $h$ and $h^2$ respectively.

## 4. Enforce the boundary conditions

Boundary conditions are imposed as constraints on the same polynomial, rather than treated as approximate neighbour samples.

**Prescribed value — Dirichlet:** the polynomial's face-average value must equal the prescribed boundary value.

$$
\text{average reconstructed value on the face}
=\text{prescribed value}.
$$

A quadratic varies across a face, so its average includes a curvature contribution:

$$
\text{face average}=\text{value at face centroid}
+\frac12 H_c:\Sigma_f.
$$

$\Sigma_f$ is the face covariance: its second spatial moment about the face centroid. The colon means summing the products of matching matrix entries.

**Prescribed normal derivative — Neumann:** the slope in the outward normal direction must equal the prescribed derivative.

$$
\mathbf{n}\cdot\nabla\phi
=\left(\frac{\partial\phi}{\partial n}\right)_{bc}.
$$

$\mathbf{n}$ is the outward unit normal. In the scaled polynomial, the prescribed derivative is multiplied by $h$.

Pieces of the same parent face, physical tag and constraint type are combined using face-area weights. Pseudo-2D cap constraints are omitted because the fitted polynomial already has zero z derivative. Overlapping or dependent boundary constraints raise an error.

## 5. Solve using QR factorisation

The weighted polynomial matrix is column-scaled and factored using QR. QR separates independent directions in the fit and allows its coefficients to be obtained with triangular solves, without forming normal equations.

A second QR factorisation separates the directions fixed by boundary conditions from those still determined by neighbouring cells. The resulting coefficient calculation has two contributions:

```text
polynomial coefficients = contribution from neighbouring values
                        + contribution from prescribed boundary data
```

The code stores these maps as `inverse` and `lifting`. Despite its name, `inverse` is the coefficient map for the free fit, not a directly inverted normal matrix. The geometry factors are computed once for each field's boundary masks.

## Stored data

| Name | Meaning |
|---|---|
| `q_ids` | Neighbour cell indices |
| `q_bf` | Boundary face indices |
| `q_ai` | Weighted samples transformed by QR |
| `q_h` | Local cell lengths |
| `q_rO`, `q_rN` | Face displacements from owner and neighbour centres, including periodic images |
| `q_pressure` | Fit using the pressure boundary masks |
| `q_velocity` | Fits using the velocity component masks |
| `q_polymer` | Fit using the log-conformation masks |
| `q_internal` | Fit without boundary constraints |
| `q_tau` | The same fit as `q_polymer`; their boundary masks must match |
