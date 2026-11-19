# Unsteady Flow Past a Circular Cylinder

Simulations of Newtonian and FENE-P viscoelastic flow past a
circular cylinder, demonstrating the solver's ability to capture
unsteady flow separation and vortex shedding.

## Simulation Parameters

| Parameter | Newtonian | Viscoelastic |
|---|---:|---:|
| Reynolds number | 100 | 100 |
| Mesh elements | 89,920 | 89,920 |
| Final nondimensional time | 50 | 30 |

## Newtonian Flow

### Velocity Magnitude

![Velocity](Newtonian_velocity.png)

### Vorticity

![Vorticity](Newtonian_vorticity.png)

## Viscoelastic Flow

### Velocity Magnitude

![Velocity](Viscoelastic_velocity.png)

### Vorticity

![Vorticity](Viscoelastic_vorticity.png)

### Trace of the Conformation Tensor

![Polymer stretching](Viscoelastic_traceA.png)

## Remarks

Both simulations capture the formation of a von Kármán vortex
street. These cases serve as qualitative demonstrations of the
solver's ability to resolve unsteady Newtonian and viscoelastic
flow dynamics.
