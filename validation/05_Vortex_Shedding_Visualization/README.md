# Vortex Shedding – Newtonian and Viscoelastic Flow

Simulations of Newtonian and FENE-P viscoelastic flow past a
circular cylinder, demonstrating the solver's ability to capture
unsteady flow separation, inertial instabilities and vortex shedding.

## Simulation Parameters

| Parameter | Newtonian | Viscoelastic |
|---|---:|---:|
| Reynolds number (Re) | 100 | 100 |
| Weissenberg number (Wi) | — | 10 |
| Hexahedral elements | 89,920 | 89,920 |
| Final nondimensional time | 50 | 30 |

## Newtonian Flow (Re = 100)

### Velocity Magnitude

![Velocity](figures/Newtonian_velocity.png)

### Pressure

![Pressure](figures/Newtonian_pressure.png)

### Vorticity

![Vorticity](figures/Newtonian_vorticity.png)

### Q-Criterion

![Q-Criterion](figures/Newtonian_Q.png)

## Viscoelastic Flow (Re = 100, Wi = 10)

### Velocity Magnitude

![Velocity](figures/Viscoelastic_velocity.png)

### Pressure

![Pressure](figures/Viscoelastic_pressure.png)

### Vorticity

![Vorticity](figures/Viscoelastic_vorticity.png)

### Q-Criterion

![Q-Criterion](figures/Viscoelastic_Q.png)

### Polymer Stretching

The trace of the conformation tensor provides a measure of
polymer stretching and illustrates its spatial distribution
around the cylinder and throughout the unsteady wake.

![Polymer Stretching](figures/Viscoelastic_traceA.png)

## Remarks

Both simulations capture the formation of a von Kármán vortex
street. The viscoelastic simulation additionally demonstrates
the solver's ability to resolve coupled inertial and elastic
flow dynamics at a Weissenberg number of 10.

All contours correspond to the final saved state of each
simulation. These cases serve as qualitative demonstrations
rather than formal quantitative validation studies.
