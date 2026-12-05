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

## Viewing results in ParaView

### Open the solution

1. Open `cavity_quickstart.vtu` and click **Apply**.
2. Select **Surface** and click **+Z** to view the cavity from above.
3. Colour by `velocity_magnitude`, `pressure` or `traceA`.
4. Click **Rescale to Data Range** to update the colour scale.

To animate the transient, open the numbered `flow_*.vtu` files as a file series and use the playback controls.

### Velocity streamlines

1. Select the solution and apply **Cell Data to Point Data**.
2. With that filter selected, apply **Stream Tracer**.
3. Set **Vectors** to `velocity` and **Integration Direction** to **Both**.
4. Select **Line** as the seed type.
5. Place the seed line inside the cavity, at the middle of its spanwise thickness.

For the supplied unit cavity with thickness 0.1, use:

- Point 1: `(0.05, 0.5, 0.05)`
- Point 2: `(0.95, 0.5, 0.05)`
- Resolution: `30`

Click **Apply**. Increase **Maximum Streamline Length** if the curves stop before showing the circulation.

Keep the original velocity-magnitude surface visible underneath. Colour the streamlines with a solid contrasting colour and increase their line width if needed.

These streamlines show the instantaneous velocity field, rather than particle trajectories through the transient flow.

### Polymer stretch

Select the original solution and colour by `traceA`.

The relaxed conformation has trace 3. Higher values indicate greater polymer extension. Keep the cell-data view to see the computed resolution; **Cell Data to Point Data** provides an interpolated display.

### Export figures

Use **File → Save Screenshot** to export the render without the ParaView interface. Include the colour legend and use the same colour range when comparing different times.

