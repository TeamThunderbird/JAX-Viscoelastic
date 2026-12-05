# Backpropagation

This folder contains the solver's custom derivatives and a small parameter-recovery test.

| File | Contents |
| --- | --- |
| `derivatives.py` | Shared implicit backward solve and tensor derivative formulas |
| `check_backprop.py` | Checks the Wi gradient against finite differences, then recovers Wi from synthetic data |

## Differentiating the solves

The forward calculation solves the existing momentum, pressure and polymer equations. The backward calculation finds how their converged solutions change when the inputs change, without differentiating through every solver iteration.

`implicit_backward` uses these code variables:

- `residual`: the equation being solved, written with zero on the right-hand side.
- `z`: the converged solution of that equation.
- `x`: its inputs, such as the known stage fields and physical parameters.
- `g`: the gradient arriving from the rest of the backward calculation.
- `a`: the adjoint computed by the backward linear solve.

The forward solution satisfies:

```math
\mathrm{residual}(z,x)=0.
```

The backward solve in `implicit_backward` is:

```math
\left(\frac{\partial\,\mathrm{residual}}{\partial z}\right)^T a=g.
```

The gradient returned to the inputs is:

```math
-\left(\frac{\partial\,\mathrm{residual}}{\partial x}\right)^T a.
```

JAX evaluates the transpose products without assembling the full Jacobian. GMRES solves for `a` using the existing transposed preconditioner. The code checks the residual of this backward equation before returning the gradient. Output expressions that also depend directly on the inputs contribute their direct derivative separately.

The file groups the rules for coupled pressure correction, Oliveira face momentum, endpoint pressure recovery and the implicit polymer stage into separate commented sections.

## Analytical tensor derivatives

The solver stores log-conformation `Psi` and recovers conformation `A` through the matrix exponential:

```math
A=\exp(\Psi).
```

The tensor rules differentiate this operation, polymer stretching, relaxation and the conversion of conformation contributions into log-conformation contributions.

The calculation is performed in the tensor's eigenvector basis and rotated back. When eigenvalues coincide, the code uses the continuous derivative limit rather than dividing by their difference. For the matrix exponential, the coefficient at equal eigenvalues is simply the exponential of that common eigenvalue.

## Wi gradient check and recovery

Run from the directory containing the solver and mesh:

```bash
python backprop/check_backprop.py
```

Set the mesh, boundaries and numerical switches in `main.py`, with `ENABLE_BACKPROP=True`.

The tester uses the configured Wi to generate a synthetic target. It advances 10 fixed timesteps of 0.001 and records the final conformation trace in each cell. Every evaluation starts from the same initial state; the production time loop is not run.

`loss` measures the volume-weighted squared difference between the predicted and target trace fields. The difference is normalized by the target field's departure from equilibrium, where the conformation trace is 3.

Wi is represented as `exp(log_Wi)` so that it stays positive. The automatic gradient is checked against centred finite differences of the same loss with respect to `log_Wi`, using three perturbation sizes. BFGS then uses that gradient to recover Wi, starting from 80% of its generating value.

The script prints the gradient comparisons, recovered Wi, relative parameter error and optimizer termination message.

### Measured channel result

| Quantity | Result |
| --- | --- |
| Generating Wi | 10 |
| Starting Wi | 8 |
| Recovered Wi | 9.90349 |
| Relative recovery error | 0.965% |
| Smallest AD–FD relative discrepancy | 1.23e−8 |

This result uses transient Oliveira coupling, implicit polymer transport, CUBISTA and no polymer diffusion. Other switch combinations can be checked with the same script but require separate runs.

## Modular solver connection

`main.py` defines the backprop settings and supplies the runtime parameter vector to the existing module builders. Its entries are `Wi`, `L`, `Re`, `mus`, `mup` and `Sc`. The viscosity fraction is calculated as `mus/(mus + mup)`.

`polymer.py` registers the tensor and implicit polymer backward rules. `momentum.py` registers the fluid and pressure backward rules. These rules stay beside the local functions they differentiate; both modules import the shared maths from `backprop/derivatives.py`.

`timestepper.py` supplies `fixed_run`. The tester calls this prescribed trajectory directly, regardless of the production driver's `DYNAMIC_LOOP` setting. In a normal simulation, `DYNAMIC_LOOP=True` retains adaptive stepping; `False` selects `FIXED_DT` and `FIXED_STEPS`.

This update connects the tested transient derivative path. The existing steady forward solver remains separate; its implicit adjoint is not added by this module update.
