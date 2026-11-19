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

![Velocity](Newtonian_velocity.png)

### Pressure

![Pressure](Newtonian_pressure.png)

### Vorticity

![Vorticity](Newtonian_vorticity.png)

### Q-Criterion

![Q-Criterion](Newtonian_Q.png)

## Viscoelastic Flow (Re = 100, Wi = 10)

### Velocity Magnitude

![Velocity](Viscoelastic_velocity.png)

### Pressure

![Pressure](Viscoelastic_pressure.png)

### Vorticity

![Vorticity](Viscoelastic_vorticity.png)

### Q-Criterion

![Q-Criterion](Viscoelastic_Q.png)

### Polymer Stretching

The trace of the conformation tensor provides a measure of
polymer stretching and illustrates its spatial distribution
around the cylinder and throughout the unsteady wake.

![Polymer Stretching](Viscoelastic_traceA.png)

## Remarks

Both simulations capture the formation of a von Kármán vortex
street. The viscoelastic simulation additionally demonstrates
the solver's ability to resolve coupled inertial and elastic
flow dynamics at a Weissenberg number of 10.

All contours correspond to the final saved state of each
simulation. These cases serve as qualitative demonstrations
rather than formal quantitative validation studies.
