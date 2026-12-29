# Numerical functions and setup moved from the supplied solver.

def build_time_loop(An_prev, DYNAMIC_LOOP, FIXED_DT, FIXED_STEPS, INLET_RAMP_TIME, L, Ncells, REPORT_INTERVAL, SCAN_CHUNK_SIZE, STEADY_ONLY,
    USE_GAP_RATIO_REJECTION, USE_STEADY_INITIALISATION, USE_VTU_RESTART, accept_or_reject, adaptive_dt, cfl_hist, divmax_hist, dt, dt_hist,
    dt_max, dt_prev, eps, face_to_cell_sum, fixed_run, i, jax, jnp, next_save_time, operators, pmax_hist, retry_cap, save_interval,
    scan_snapshot, snapshot_id, state, t, t_end, time, time_hist, timestep, traceA_hist, umax_hist, vmax_hist, wmax_hist):
    # Record scalar diagnostics and print at the requested interval.
    def scan_record_history(t_now, dt_step, iteration, started, values):
        """Record scalar diagnostics and print at the requested interval."""
        nonlocal report_time, report_step
        # Only scalar diagnostics cross to the host on ordinary accepted steps.
        umax, vmax, wmax, pmax, divmax, tracemax, cflmax, min_gap, max_f, lambda_min, lambda_max, dt_cfl, dt_fene, dt_L = map(float, values)
        t_now, dt_step, iteration = float(t_now), float(dt_step), int(iteration)
        time_hist.append(t_now)
        umax_hist.append(umax)
        vmax_hist.append(vmax)
        wmax_hist.append(wmax)
        pmax_hist.append(pmax)
        divmax_hist.append(divmax)
        traceA_hist.append(tracemax)
        cfl_hist.append(cflmax)
        dt_hist.append(dt_step)
        if iteration % REPORT_INTERVAL != 0:
            return
        now = time.perf_counter()
        step_time = (now - report_time) / (iteration - report_step)
        report_time = now
        report_step = iteration
        print(
            f"{iteration:6d}",
            f"t*={t_now:.5f}",
            f"dt*={dt_step:.3e}",
            f"t={step_time:.3f}s",
            f"u={umax:.4f}",
            f"v={vmax:.4f}",
            f"w={wmax:.4f}",
            f"p={pmax:.4f}",
            f"div={divmax:.2e}",
            f"TrA={tracemax:.3f}",
            f"CFL={cflmax:.3f}",
        )
        print("dt", dt_step, "CFL", cflmax, "u", umax, "min_gap", min_gap, "max_f", max_f, "lambda_min", lambda_min, "lambda_max", lambda_max)
        print("dt_cfl", dt_cfl, "dt_fene", dt_fene, "dt_L", dt_L)


    def scan_active(carry):
        """Check whether the adaptive driver still has time and iteration budget to advance."""
        return (carry[1] < t_end) & ~carry[9]


    # Attempt one native timestep, then accept it or retry with a smaller timestep.
    def scan_attempt(carry, mesh_data):
        """Attempt one native timestep, then accept it or retry with a smaller timestep."""
        state, t, i, An_prev, dt_prev, dt, retry_cap, next_save_time, snapshot_id, stopped = carry
        step_t0 = 0.0  # Retain the existing logging argument; no clock callback needed.
        dt_new, dt_cfl, dt_fene, dt_L = adaptive_dt(state, An_prev, dt_prev, dt, mesh_data=mesh_data)
        dt = jnp.minimum(jnp.minimum(dt_new, retry_cap), dt_max)
        dt_step = jnp.minimum(dt, t_end - t)
        state_old = state
        An_old = state_old[15]
        state_new, diagnostics = timestep(state_old, i, dt_step, mesh_data=mesh_data)
        Tknown1, Tfinal1, gapknown1, gapfinal1, newtonok1, Tknown2, Tfinal2, gapknown2, gapfinal2, newtonok2, linear_ok1, linear_ok2 = (
            diagnostics
        )
        accept, dt_retry, lambda_growth, gap_ratio = accept_or_reject(state_old, state_new, dt_step)
        gap_old = L**2 - jnp.max(jnp.trace(state_old[15], axis1=1, axis2=2))
        stage1_gap_ratio = gapfinal1 / jnp.maximum(gap_old, 1e-12)
        stage1_ok = jnp.isfinite(stage1_gap_ratio) & (gapfinal1 > 0.0) & ((not USE_GAP_RATIO_REJECTION) | (stage1_gap_ratio >= 0.25))
        accept = accept & stage1_ok & newtonok1 & newtonok2 & linear_ok1 & linear_ok2
        stage1_reduction = jnp.clip(0.8 * stage1_gap_ratio / 0.25, 0.1, 0.5)
        stage1_reduction = jnp.where(jnp.isfinite(stage1_reduction), stage1_reduction, 0.25)
        if USE_GAP_RATIO_REJECTION:
            dt_retry = jnp.maximum(1e-12, jnp.minimum(dt_retry, dt_step * stage1_reduction))

        def reject(_):
            jax.debug.print(
                "REJECT step {i}: lambda_growth={lg:.2f}x, gap_ratio={gr:.2f}, "
                "retry dt={d:.3e} linear=({l1},{l2}) | "
                "S1 Tknown={tk1:.6f} Tfinal={tf1:.6f} gknown={gk1:.3e} gfinal={gf1:.3e} ok={ok1} | "
                "S2 Tknown={tk2:.6f} Tfinal={tf2:.6f} gknown={gk2:.3e} gfinal={gf2:.3e} ok={ok2}",
                i=i,
                lg=lambda_growth,
                gr=gap_ratio,
                d=dt_retry,
                l1=linear_ok1,
                l2=linear_ok2,
                tk1=Tknown1,
                tf1=Tfinal1,
                gk1=gapknown1,
                gf1=gapfinal1,
                ok1=newtonok1,
                tk2=Tknown2,
                tf2=Tfinal2,
                gk2=gapknown2,
                gf2=gapfinal2,
                ok2=newtonok2,
                ordered=True,
            )
            return (state_old, t, i, An_prev, dt_prev, dt_retry, dt_retry, next_save_time, snapshot_id, stopped)

        def accept_step(_):
            def check_nan(_):
                return jnp.any(jnp.stack([jnp.any(jnp.isnan(x)) for x in state_new]))

            has_nan = jax.lax.cond(i % 50 == 0, check_nan, lambda _: jnp.asarray(False), None)

            def stop_nan(_):
                jax.debug.print("NaN detected at iteration {i}, t*={t:.6f}", i=i, t=t, ordered=True)
                return (state_new, t, i, An_prev, dt_prev, dt, retry_cap, next_save_time, snapshot_id, jnp.asarray(True))

            def finish_step(_):
                t_new = t + dt_step
                cap_new = jax.lax.cond(
                    jnp.isfinite(retry_cap), lambda cap: jnp.minimum(dt_max, 1.25 * cap), lambda _: jnp.asarray(jnp.inf), retry_cap
                )
                ramp_frame = (INLET_RAMP_TIME > 0.0) & (t_new <= INLET_RAMP_TIME)
                scheduled_frame = t_new >= next_save_time
                div = face_to_cell_sum(state_new[4], mesh_data=mesh_data) / mesh_data["cell_volumes"]

                def save_frame(_):
                    restart_data = (
                        An_old,
                        dt_step,
                        cap_new,
                        t_new,
                        i + 1,
                        snapshot_id + 1,
                        jnp.where(scheduled_frame, next_save_time + save_interval, next_save_time),
                    )
                    jax.debug.callback(scan_snapshot, snapshot_id, state_new, div, restart_data, ordered=True)
                    jax.debug.print("Saved snapshot {n} at t*={t:.4f}", n=snapshot_id, t=t_new, ordered=True)
                    return (snapshot_id + 1, jnp.where(scheduled_frame, next_save_time + save_interval, next_save_time))

                saved_id, saved_time = jax.lax.cond(scheduled_frame | ramp_frame, save_frame, lambda _: (snapshot_id, next_save_time), None)

                u, v, w, p, F = state_new[:5]
                An, eigvals_A = state_new[15:17]
                traceA = jnp.trace(An, axis1=1, axis2=2)
                absF = jnp.abs(F) * mesh_data["active_faces"]
                flux_sum = jax.ops.segment_sum(absF, mesh_data["owners"], num_segments=Ncells) + jax.ops.segment_sum(
                    absF * mesh_data["is_connected"], mesh_data["N_safe"], num_segments=Ncells
                )
                CFL = 0.5 * dt_step * flux_sum / mesh_data["cell_volumes"]
                gap = L**2 - traceA
                values = jnp.stack(
                    (
                        jnp.max(jnp.abs(u)),
                        jnp.max(jnp.abs(v)),
                        jnp.max(jnp.abs(w)),
                        jnp.max(jnp.abs(p)),
                        jnp.max(jnp.abs(div)),
                        jnp.max(traceA),
                        jnp.max(CFL),
                        jnp.min(gap),
                        jnp.max((L**2 - 3) / jnp.maximum(gap, eps)),
                        jnp.min(eigvals_A),
                        jnp.max(eigvals_A),
                        dt_cfl,
                        dt_fene,
                        dt_L,
                    )
                )
                jax.debug.callback(scan_record_history, t_new, dt_step, i, step_t0, values, ordered=True)
                return (state_new, t_new, i + 1, An_old, dt_step, dt_step, cap_new, saved_time, saved_id, stopped)

            return jax.lax.cond(has_nan, stop_nan, finish_step, None)

        return jax.lax.cond(accept, accept_step, reject, None)


    # Repeat fixed-size timestep chunks until the end time or stop condition.
    @jax.jit
    def scan_run(carry, mesh_data):
        """Repeat fixed-size timestep chunks until the end time or stop condition."""

        def scan_slot(carry, _):
            carry = jax.lax.cond(scan_active(carry), lambda c: scan_attempt(c, mesh_data), lambda c: c, carry)
            return carry, None  # No mesh-sized history is stacked by scan.

        def scan_chunk(carry):
            return jax.lax.scan(scan_slot, carry, xs=None, length=SCAN_CHUNK_SIZE)[0]

        return jax.lax.while_loop(scan_active, scan_chunk, carry)


    scan_carry = (
        state,
        jnp.asarray(t, dtype=jnp.float64),
        jnp.asarray(i, dtype=jnp.int32),
        An_prev,
        jnp.asarray(dt_prev, dtype=jnp.float64),
        jnp.asarray(dt, dtype=jnp.float64),
        jnp.asarray(retry_cap, dtype=jnp.float64),
        jnp.asarray(next_save_time, dtype=jnp.float64),
        jnp.asarray(snapshot_id, dtype=jnp.int32),
        jnp.asarray(False),
    )
    if USE_VTU_RESTART or not (USE_STEADY_INITIALISATION and STEADY_ONLY):
        report_time = time.perf_counter()
        report_step = int(i) - 1
        if DYNAMIC_LOOP:
            scan_carry = scan_run(scan_carry, operators)
        else:
            state, fixed_diagnostics = fixed_run(state, jnp.asarray(FIXED_DT), FIXED_STEPS, mesh_data=operators)
            scan_carry = (
                state,
                scan_carry[1] + FIXED_STEPS * FIXED_DT,
                scan_carry[2] + FIXED_STEPS,
                scan_carry[3],
                jnp.asarray(FIXED_DT),
                jnp.asarray(FIXED_DT),
                scan_carry[6],
                scan_carry[7],
                scan_carry[8],
                scan_carry[9],
            )
    jax.block_until_ready(scan_carry)
    jax.effects_barrier()  # Finish snapshots, logs and history before final output.
    state, t, i, An_prev, dt_prev, dt, retry_cap, next_save_time, snapshot_id, scan_stopped = scan_carry
    u, v, w, p, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A = state[:18]
    return (An, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, state, u, v, w,)
