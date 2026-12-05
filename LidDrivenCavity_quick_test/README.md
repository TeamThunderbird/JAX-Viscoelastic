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

### Open and colour the solution

1. Open `cavity_quickstart.vtu` and click **Apply**.
2. Select **+Z** for the planar view.
3. Colour by `velocity_magnitude`, `pressure` or `traceA`, then **Rescale to Data Range**.

Open the numbered `flow_*.vtu` files as a series to animate the transient.

### Streamlines over the velocity field

1. Apply **Cell Data to Point Data** to the solution.
2. From that output, apply **Stream Tracer**. Select `velocity` and integration direction **Both**.
3. Choose a **Line** seed with endpoints `(0.05, 0.5, 0.05)` and `(0.95, 0.5, 0.05)`, and resolution `30`.
4. Increase **Maximum Streamline Length** if needed. Untick **Show Line** to hide the seed guide.
5. Select **Cell Data to Point Data** again and create a **Slice** with origin `(0.5, 0.5, 0.05)` and normal `(0, 0, 1)`.
6. Colour the slice by `velocity_magnitude`. Show the slice and streamlines, and hide the full-volume surfaces so they do not obscure the lines.

The streamlines show the instantaneous velocity field.

### Direction arrows

1. Select **Stream Tracer** and apply **Glyph**.
2. Choose **Arrow**, set **Orientation Array** to `velocity`, and select **No scale array** for equal-sized arrows.
3. Use the Glyph filter's point sampling to reduce clutter; start with about 30–50 sample points and adjust the scale factor.
4. Keep the streamlines visible underneath.

If lines or arrows flicker against the slice, set their **Display → Transform → Translation** Z value to `0.001`. This changes only their displayed position.

### Export images

Use **File → Save Screenshot** to save the render without the interface. Include the colour legend.

Cell-to-point conversion smooths the display through interpolation; the underlying mesh remains 16 × 16 cells.
