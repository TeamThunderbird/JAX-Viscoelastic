# Backpropagation

Custom derivatives for the solver, together with a transient gradient check and synthetic Wi recovery example.

| File | Contents |
| --- | --- |
| `derivatives.py` | Implicit adjoints, transposed preconditioners and analytical tensor derivatives |
| `check_backprop.py` | Finite-difference comparison and synthetic parameter recovery |

## Implicit adjoints

The fluid, pressure and polymer solves satisfy a residual equation:

$$
\mathrm{residual}(\mathrm{solution},\mathrm{inputs})=0.
$$

The backward pass solves:

$$
\left(\frac{\partial\mathrm{residual}}{\partial\mathrm{solution}}\right)^T
\mathrm{adjoint}
=
\frac{\partial\mathrm{loss}}{\partial\mathrm{solution}}.
$$

The resulting input gradient is:

$$
\frac{d\mathrm{loss}}{d\mathrm{inputs}}
=
-\left(\frac{\partial\mathrm{residual}}{\partial\mathrm{inputs}}\right)^T
\mathrm{adjoint}.
$$

Output expressions with direct input dependence also contribute their direct derivative. JAX supplies matrix-free transpose products, and GMRES uses the existing transposed preconditioners. The original adjoint residual is checked after the solve.

The code contains separate rules for coupled pressure correction, Oliveira face momentum stages, endpoint pressure recovery and the implicit polymer stage. The converged equations are differentiated rather than their iterative solver histories.

## Tensor derivatives

Conformation is recovered from log-conformation:

$$
A=\exp\Psi.
$$

The analytical rules differentiate the matrix exponential, polymer stretching, relaxation and the conversion of conformation contributions to log-conformation. Calculations use the local eigenbasis and rotate the tensor result back.

For repeated eigenvalues, the derivative coefficients use their continuous limits. For example:

$$
\lim_{b\to a}\frac{e^a-e^b}{a-b}=e^a.
$$

These rules avoid differentiating the eigenvector basis of the physical tensor map.

## Parameter recovery test

Run from the directory containing the solver and its mesh:

```bash
python backprop/check_backprop.py
```

Set the mesh, boundary conditions and numerical switches in `Backprop_Channel.py`. The test uses `ENABLE_BACKPROP=True` and explicit runtime parameters in the order `(Wi, L, Re, mus, mup, Sc)`.

The tester advances 10 fixed timesteps of 0.001 and observes the final conformation-trace field. It starts every evaluation from the same initial state and does not run the production time loop.

The loss is the volume-weighted squared difference from synthetic observations. It is normalized by the target field's departure from equilibrium. The generating Wi is the solver's configured value, and recovery starts at 80% of that value.

Wi is represented as `exp(log_Wi)` to keep it positive. Both AD and centred finite differences therefore evaluate the derivative with respect to log_Wi:

$$
\frac{d\mathrm{loss}}{d\log Wi}
\approx
\frac{\mathrm{loss}(\log Wi+\epsilon)-\mathrm{loss}(\log Wi-\epsilon)}{2\epsilon}.
$$

BFGS uses the AD gradient to recover Wi. The script prints the gradient comparisons, recovered Wi, relative parameter error and optimizer termination message.

### Channel result

| Quantity | Result |
| --- | --- |
| Generating Wi | 10 |
| Starting Wi | 8 |
| Recovered Wi | 9.90349 |
| Relative recovery error | 0.965% |
| Smallest AD–FD relative discrepancy | 1.23e−8 |

This result uses the transient channel configuration with Oliveira coupling, implicit polymer transport, CUBISTA and no polymer diffusion. Other switch combinations require their own checks.

## Loading the derivative file

`derivatives.py` uses the solver's existing namespace, including its forward functions, `mesh_jit` and operator data. It is loaded once after the forward functions are defined and before initial-state evaluation. The supplied isolated `Backprop_Channel.py` already contains this loading step and has the relocated definitions removed.

The forward function names, signatures and equations are unchanged. This packages the derivative code in the supplied transient source; the separate steady-adjoint implementation is not substituted into it.

