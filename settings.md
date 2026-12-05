# Solver settings

Case settings are defined near the top of `main.py`.

## Mesh

| Setting | Meaning |
| --- | --- |
| `MESH_FILE` | Path to the Gmsh mesh |
| `PSEUDO_2D` | `True` for a single-layer x–y mesh; `False` for 3D |
| `MESH_IS_NONDIMENSIONAL` | Whether mesh coordinates are already nondimensional |
| `REFERENCE_LENGTH` | Length used to divide dimensional mesh coordinates |

Supported boundary names are `inlet`, `outlet`, `walls`, `cylinder`, `lid`, `slip` and `symmetry`. Only include the groups needed by the case.

## Physical parameters

| Setting | Meaning |
| --- | --- |
| `Re` | Reynolds number |
| `De` | Elasticity value supplied by the user |
| `DEFINE_DE` | Convert `De` using the reference-scale ratios when `True`; otherwise use it directly as `Wi` |
| `DE_LENGTH_RATIO` | Deborah-number reference length divided by solver reference length |
| `DE_VELOCITY_RATIO` | Deborah-number reference velocity divided by solver reference velocity |
| `L` | FENE extensibility parameter; the conformation trace must remain below `L²` |
| `mus`, `mup` | Solvent and polymer viscosity inputs |
| `beta` | Calculated as `mus/(mus + mup)` |

With `DEFINE_DE=True`:

```python
Wi = De * DE_LENGTH_RATIO / DE_VELOCITY_RATIO
```

Use consistent length and velocity scales for the mesh, boundary velocities, `Re` and `Wi`.

## Inlet and pressure forcing

| Setting | Meaning |
| --- | --- |
| `Uin`, `Vin`, `Win` | Inlet velocity components |
| `INLET_PROFILE` | `"uniform"` or the existing `"parabolic"` profile varying with y |
| `INLET_RAMP_TIME` | Smooth inlet startup duration; `0` applies the velocity immediately |
| `PRESSURE_DRIVEN` | Enable the imposed pressure-gradient forcing |
| `dpdx` | Imposed streamwise pressure gradient |
| `DEVELOPED_POLYMER_INLET` | Use the existing developed-channel inlet option instead of relaxed polymer |

Relaxed incoming polymer has `A = I`, zero log-conformation and zero polymer stress. Use the developed inlet option only for its matching channel setup.

## Moving walls and lids

| Setting | Meaning |
| --- | --- |
| `LID_VELOCITY` | Moving-wall velocity vector |
| `LID_PROFILE` | `"uniform"` or `"smooth"` |
| `LID_PROFILE_AXIS` | Coordinate used by the smooth profile: x=`0`, y=`1`, z=`2` |
| `LID_RAMP_TIME` | Smooth moving-wall startup duration; `0` applies the velocity immediately |

For example:

```python
LID_VELOCITY = (1.0, 0.0, 0.0)
LID_PROFILE = "uniform"
LID_RAMP_TIME = 0.0
```

These settings apply to the `lid` patch. Stationary walls and cylinders remain no-slip. On a stationary impermeable mesh, prescribe moving-wall velocity tangent to the boundary.

## Periodic boundaries

| Setting | Meaning |
| --- | --- |
| `USE_PERIODIC_BCS` | Enable periodic connectivity |
| `PERIODIC_PATCH_A`, `PERIODIC_PATCH_B` | Names of the paired patches |
| `R_periodic`, `t_periodic` | Rotation and translation mapping the periodic patches |

## Numerical options

| Setting | Meaning |
| --- | --- |
| `USE_OLIVEIRA` | Enable Oliveira face momentum coupling |
| `USE_IMPLICIT_POLYMER` | Treat polymer transport implicitly; otherwise use the explicit-transport path with implicit relaxation |
| `USE_MOMENTUM_CONVECTION` | Include momentum advection |
| `ENABLE_DIFFUSION` | Enable optional MAD conformation diffusion |
| `Sc` | Controls MAD diffusion strength |
| `USE_VENKATAKRISHNAN_LIMITER` | Enable the limiter in the supported reconstruction schemes |

Disabling momentum convection retains transient inertia.

Select exactly one advection scheme:

```python
USE_CUBISTA = True
USE_SOU = False
USE_MUSCL = False
USE_UPWIND = False
```

## Transient runs

| Setting | Meaning |
| --- | --- |
| `DYNAMIC_LOOP` | `True` for adaptive stepping; `False` for a fixed-step trajectory |
| `t_end` | Final time for the adaptive run |
| `dt` | Initial adaptive timestep |
| `dt_max` | Maximum adaptive timestep |
| `FIXED_DT` | Timestep for the fixed-step run |
| `FIXED_STEPS` | Number of fixed steps |
| `RESTART_FILE` | Compatible checkpoint to load; leave empty for a fresh run |

The fixed-step path uses `FIXED_DT` and `FIXED_STEPS`, rather than `t_end`.

### Adaptive controls

| Setting | Meaning |
| --- | --- |
| `USE_CFL_DT` | Enable CFL-based timestep selection |
| `CFL_max` | Target CFL value |
| `USE_ELASTIC_CFL` | Include the elastic contribution to the CFL control |
| `USE_FENE_DT` | Enable the conformation-growth timestep control |
| `USE_EXTENSIBILITY_DT` | Limit the timestep as conformation approaches finite extensibility |
| `USE_LAMBDA_DT` | Enable the conformation eigenvalue-growth rejection check |
| `lambda_growth_max` | Allowed eigenvalue-growth factor |
| `USE_GAP_RATIO_REJECTION` | Enable the additional extensibility-gap rejection check |

## Steady runs

| Setting | Meaning |
| --- | --- |
| `USE_STEADY_INITIALISATION` | Solve the steady equations before transient stepping |
| `STEADY_ONLY` | Stop after the steady solve |
| `STEADY_TOL` | Steady convergence tolerance |
| `STEADY_MAX_ITER` | Maximum steady iterations |
| `STEADY_REPORT_INTERVAL` | Steady reporting frequency |
| `STEADY_OUTPUT_FILE` | Steady output filename |

## Backpropagation

| Setting | Meaning |
| --- | --- |
| `ENABLE_BACKPROP` | Enable the custom backward rules |

Use `False` for an ordinary forward simulation.

The recovery example is run separately:

```bash
python backprop/check_backprop.py
```

Its `SOURCE`, `DT` and `STEPS` settings select the solver and trajectory. It uses fixed timesteps independently of the production `DYNAMIC_LOOP` setting.

## Reporting and solver tolerances

| Setting | Meaning |
| --- | --- |
| `REPORT_INTERVAL` | Number of accepted steps between transient reports |
| `CORRECTION_RTOL` | Coupled correction convergence tolerance |
| `CORRECTION_MAX_BATCHES` | Maximum correction batches |
| `POLYMER_ATOL`, `POLYMER_RTOL` | Absolute and relative polymer tolerances |
| `POLYMER_MAX_PICARD`, `POLYMER_MAX_NEWTON` | Polymer iteration limits |

Keep the validated tolerances unless deliberately studying solver convergence.
