# Lid-driven cavity

A small transient viscoelastic cavity example for running the solver and viewing its output in ParaView.

## Mesh

The unit-square cavity is divided into 16 × 16 cells and extruded through one layer, giving **256 hexahedral cells**. The spanwise thickness is 0.1. Use `PSEUDO_2D=True` for this planar case.

## Boundary conditions

| Mesh group | Boundary condition |
| --- | --- |
| `lid` | Prescribed horizontal moving-wall velocity |
| `walls` | Stationary no-slip walls |
| `symmetry` | Spanwise symmetry planes |

The smooth lid option uses `16*x**2*(1-x)**2` on the unit cavity, with maximum speed 1 and zero speed at its ends. The uniform lid option is available through the boundary settings. Use the selected profile consistently when comparing results.

There is no inlet or outlet. Pressure is determined up to an additive constant, handled by the solver's pressure-reference constraint. Polymer starts relaxed, with `A = I` and zero polymer stress.

## Run

Generate `cavity_quickstart.msh` using the accompanying mesh script. Select that mesh in the case solver and use:

```python
PSEUDO_2D = True
DYNAMIC_LOOP = True
ENABLE_BACKPROP = False
```

Run the case's Python solver script in your JAX environment. The supplied transient run advances to `t*=30` and writes `cavity_quickstart.vtu`, together with intermediate snapshots. Open the VTU files in ParaView to inspect velocity, pressure and conformation trace.

## Example run

The transient run reaches **t*=30 in about 19 minutes** on an RTX 5080.

This coarse example demonstrates running the solver and visualising the flow. Quantitative cavity benchmark comparisons are documented separately in the validation cases.

