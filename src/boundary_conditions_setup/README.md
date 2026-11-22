# Boundary conditions

`boundary.py` builds the boundary masks and prescribed values. Set the physical patch names in the mesh, choose the case settings, and define the required values in `velocity_bcs`, `p_bc` and `A_bc`.

## Available boundaries

| Mesh patch | Treatment | Setup |
|---|---|---|
| `inlet` | Prescribed velocity and conformation; zero pressure normal derivative | Set `Uin`, `Vin`, `Win` and the required inlet profile |
| `outlet` | Zero velocity and material normal derivatives; prescribed pressure | Pressure is set through `p_bc`, currently zero |
| `walls`, `cylinder` | Stationary no-slip; zero pressure normal derivative | Tag the relevant surfaces; no material Dirichlet/Neumann mask is imposed |
| `slip` | Zero normal velocity; zero normal derivative of tangential velocity | Tag the slip surfaces |
| `symmetry` | Velocity reflection symmetry and tensor parity | Tag symmetry surfaces; pseudo-2D caps are assigned automatically |
| `lid` | Prescribed moving-wall velocity | Assign the required lid velocity on `lid_faces` inside `velocity_bcs`; the tag alone does not set motion |
| Periodic pair | Connected faces, excluded from physical boundary conditions | Enable `USE_PERIODIC_BCS` and set `PERIODIC_PATCH_A`, `PERIODIC_PATCH_B` and the translation if required |

Slip/symmetry masks identify axis-aligned component constraints and tilted faces needing normal/tangential coupling. Symmetry tensor components with one normal and one tangential index are identified by `tensor_symmetry_odd` for axis-aligned faces.

## Velocity profiles

- **Uniform inlet:** use a unit `inlet_profile` and set the amplitudes with `Uin`, `Vin`, `Win`.
- **Parabolic inlet:** the supplied profile is `1.5*(1-((y-centre_y)/H1)**2)`. With this profile, `Uin` is the continuous mean inlet speed. `H1` and `centre_y` are obtained from the inlet geometry and symmetry masks.
- **Moving lid:** apply the desired constant or spatially varying velocity on `lid_faces`. The available regularised profile is `16*x**2*(1-x)**2` for a unit-width cavity. It is not automatically applied by the supplied inlet-only `velocity_bcs`.
- **Startup ramp:** set `INLET_RAMP_TIME > 0` for the existing smooth amplitude ramp; zero applies the configured amplitudes immediately.

Profiles are chosen in the boundary-value code; there are no separate profile-selection switches in this module. All prescribed values must use the solver's nondimensional scales.

## Pressure-driven flow

Set `PRESSURE_DRIVEN=True` and configure the imposed forcing in the case settings. Both openings then use prescribed pressure, currently zero, and the velocity-inlet mask is disabled. Without pressure-Dirichlet faces, `pressure_has_nullspace=True`.

## Material inlet

**Relaxed polymer is the default:**

```python
DEVELOPED_POLYMER_INLET = False
```

This sets `A_bc = I` and `psi_bc = 0`: polymer enters unstressed. Velocity, pressure and outlet masks are unchanged.

For an inlet representing an already developed channel flow, select:

```python
DEVELOPED_POLYMER_INLET = True
```

Pass the choice to the builder as `DEVELOPED_POLYMER_INLET=DEVELOPED_POLYMER_INLET`. It is an optional keyword argument; omitting it selects relaxed polymer.

The developed option retains the existing Oldroyd-B tensor for the parabolic inlet:

```text
g = Wi * (-3*Uin*(y-centre_y)/H1**2)
Axx = 1 + 2*g**2
Axy = Ayx = g
Ayy = Azz = 1
```

This option uses the configured `Uin`, not the ramped amplitude. Use it only with the corresponding developed channel inlet; the previous developed-inlet benchmarks require this option enabled.

Both options compute `psi_bc = log(A_bc)` through the tensor eigendecomposition and store nine components per face. Incoming conformation is prescribed only on the existing material-inlet mask. The outlet treatment is unchanged.

