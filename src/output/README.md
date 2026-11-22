# Snapshots and restart files

`output.py` contains the existing `save_snapshot`, `scan_snapshot` and `restartState` functions. File formats, field names and state layouts are unchanged.

## VTU snapshots

`save_snapshot` writes the mesh and cell fields using `meshio`:

- `velocity` and `velocity_magnitude`
- endpoint `pressure`
- `divergence`
- `traceA`
- `A11`, `A12`, `A13`, `A22`, `A23` and `A33`

The derived fields use

```python
velocity = np.column_stack((u_np, v_np, w_np))
velocity_mag = np.linalg.norm(velocity, axis=1)
traceA_np = np.trace(An_np, axis1=1, axis2=2)
```

If `divergence` is not supplied, it is calculated from the conservative flux:

```python
face_to_cell_sum(F)/cell_volumes
```

Pressure comes from `endpoint_pressure(state)`. Fields are grouped by `cell_ids` to match the mesh element blocks. The existing VTU read-back is retained.

## Rotating checkpoints

`scan_snapshot` writes `flow_00000.vtu`, `flow_00001.vtu`, and so on in `snapshot_dir`.

It also alternates between `checkpoint_0.npz` and `checkpoint_1.npz`, using the snapshot number modulo two. Each checkpoint stores:

- Every state entry as `s0`, `s1`, …, including face history when Oliveira is enabled.
- `An_prev`, `dt_prev`, `dt`, `retry_cap`, `t` and `i`.
- The next snapshot number and scheduled save time.
- Numerical switches, physical parameters, mesh signature and boundary signature.

The checkpoint is written to a temporary file and then renamed with `os.replace`. Arrays retain their existing precision. The VTU contains visualisation fields; the NPZ contains the complete restart state.

## Loading a restart

`restartState` loads the arrays without pickle and restores them as JAX arrays. It checks mesh sizes, numerical switches, physical parameters, boundary signature and mesh signature.

Oliveira requires 23 state entries, including face history of shape `(Nfaces, 3)`. The other layout requires 22 entries.

A matching `legacyBoundarySignature` remains accepted with the existing warning: the fields can be loaded, but the corrected reconstruction represents a numerical transition rather than an exact continuation of the older trajectory.

The function returns the state and checkpoint metadata. It does not advance time or change the saved fields.

