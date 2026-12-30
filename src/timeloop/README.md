# Main time loop

`time_loop.py` contains `scan_active`, `scan_attempt`, `scan_run` and `scan_record_history`. Numerical stepping is performed by `timestep`; this module controls attempts, retries, diagnostics and saving.

## Execution modes

With `DYNAMIC_LOOP=True`, the solver uses adaptive timestep selection, trial-state acceptance checks, automatic retries, diagnostics and scheduled snapshots.

With `DYNAMIC_LOOP=False`, `fixed_run` advances the solution using `FIXED_DT` and `FIXED_STEPS`, without the adaptive driver's intermediate reporting and snapshot callbacks.

## Loop state

The loop carries these values between attempts:

```text
state, t, i, An_prev, dt_prev, dt, retry_cap,
next_save_time, snapshot_id, stopped
```

`scan_active` continues while `t < t_end` and `stopped` is false. `scan_run` uses `jax.lax.scan` in chunks of `SCAN_CHUNK_SIZE`, inside a `jax.lax.while_loop`. Only the current carry is retained; the scan does not stack full solution histories.

## Timestep attempt

`scan_attempt` gets the proposal from `adaptive_dt` and applies the retry and maximum-step limits:

```python
dt = jnp.minimum(jnp.minimum(dt_new, retry_cap), dt_max)
dt_step = jnp.minimum(dt, t_end - t)
state_new, diagnostics = timestep(state_old, i, dt_step)
```

The final step is shortened to reach `t_end`.

`accept_or_reject` checks final conformation growth and extensibility. The loop also requires a finite positive first-stage gap, both polymer-stage success flags and both fluid success flags.

For transient momentum, the final fluid flag includes endpoint-pressure recovery. For implicit Stokes flow, the stage success flags include convergence of the iterative fluid-polymer coupling.

When `USE_GAP_RATIO_REJECTION` is enabled, the first-stage gap ratio must be at least `0.25` and also limits the retry timestep.

## Rejection and acceptance

On rejection, the old solution, physical time, accepted-step count and previous conformation remain unchanged. Both `dt` and `retry_cap` become `dt_retry`. The rejection log includes stage traces, gaps and convergence flags.

On acceptance:

```python
t_new = t + dt_step
```

The accepted-step count increases by one. `An_prev` becomes the pre-step conformation, and `dt_prev` becomes `dt_step`.

A finite retry cap recovers gradually:

```python
cap_new = jnp.minimum(dt_max, 1.25*retry_cap)
```

An infinite cap remains infinite.

The existing NaN check runs on accepted trials when `i % 50 == 0`. If it detects a NaN, it stores the trial state and sets `stopped=True` before advancing `t` or `i`.

## Snapshot scheduling

A frame is saved when the accepted time reaches `next_save_time`. During an enabled inlet ramp, accepted steps within the ramp also produce frames.

`scan_snapshot` receives the accepted state, divergence and the next restart/controller values through an ordered callback. A scheduled save increases `next_save_time` by `save_interval`; a ramp-only frame does not change that schedule. Each saved frame increases `snapshot_id` by one.

## Diagnostics and timing

The loop computes

```python
div = face_to_cell_sum(state_new[4])/cell_volumes
CFL = 0.5*dt_step*flux_sum/cell_volumes
```

`flux_sum` is the sum of absolute active face fluxes adjacent to each cell, counting each periodic connection once. This reported CFL uses the transported volume flux; the optional elastic contribution belongs to the timestep proposal in `adaptive_dt`.

An ordered callback sends scalar diagnostics to `scan_record_history`. It appends the accepted time, timestep, maximum absolute velocity components, maximum absolute pressure, maximum absolute divergence, maximum conformation trace and maximum CFL to the history lists.

Printing follows `REPORT_INTERVAL` and also reports extensibility gaps, FENE factor, eigenvalue bounds and timestep proposals. The printed `u`, `v` and `w` are absolute component maxima.

`report_time` and `report_step` retain the reporting clock between callbacks. The printed step time is elapsed reporting time divided by the number of accepted steps since the previous report.
