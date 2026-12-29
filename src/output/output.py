# Numerical functions and setup moved from the supplied solver.

def build_vtu_reader(L, Ncells, cell_records, jnp, meshio, np, points):
    # VTU warm restart: import cell fields and reconstruct the missing face history.
    def readVTUFields(path):
        saved = meshio.read(path)
        if not np.array_equal(saved.points, np.asarray(points)):
            raise ValueError("VTU restart point coordinates/order differ from the mesh.")

        fields = ("velocity", "pressure", "A11", "A22", "A33", "A12", "A13", "A23")
        values = {name: np.empty((Ncells, 3) if name == "velocity" else Ncells) for name in fields}
        for ctype in dict.fromkeys(ct for ct, _ in cell_records):
            ids = np.array([i for i, (ct, _) in enumerate(cell_records) if ct == ctype])
            cells = np.asarray([cell_records[i][1] for i in ids])
            if not np.array_equal(saved.cells_dict.get(ctype), cells):
                raise ValueError(f"VTU restart {ctype} connectivity/order differs.")
            for name in fields:
                values[name][ids] = saved.get_cell_data(name, ctype).reshape(values[name][ids].shape)

        A = np.empty((Ncells, 3, 3))
        for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
            A[:, i, j] = A[:, j, i] = values[f"A{i+1}{j+1}"]
        if not all(np.isfinite(x).all() for x in values.values()):
            raise ValueError("Nonfinite VTU restart fields.")
        eigenvalues, R = np.linalg.eigh(A)
        if np.any(eigenvalues <= 0.0) or np.any(np.trace(A, axis1=1, axis2=2) >= L**2):
            raise ValueError("VTU restart conformation is not admissible.")
        Psi = (R * np.log(eigenvalues)[:, None, :]) @ R.transpose(0, 2, 1)
        return tuple(map(jnp.asarray, (values["velocity"], values["pressure"], A, Psi, eigenvalues, R)))
    return (readVTUFields,)


def build_restart(Gamma_psi, L, Ncells, Nfaces, PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    boundarySignature, cell_volumes, compactPressureNative, dt, faceAverage, faceBoundary, face_to_cell_sum, jnp, kMAD, legacyBoundarySignature,
    meshSignature, normalise_pressure, np, operators, readVTUFields, tau_stress, velocity_bcs):
    # Load a checkpoint after checking mesh, physics and boundary compatibility.
    def restartState(path, initial):
        """Load a checkpoint after checking mesh, physics and boundary compatibility."""
        with np.load(path, allow_pickle=False) as file:
            data = {name: file[name] for name in file.files}
        scheme = str(data.get("stress_reconstruction", "quadratic-stress-v1"))
        if scheme not in ("quadratic-stress-v1", "admissible-stress-v1", "bounded-mapped-stress-v1", "linear-stress-v1"):
            raise ValueError("Unknown checkpoint stress reconstruction.")
        if scheme != "linear-stress-v1":
            print("Restart: switching face stress reconstruction; retaining the saved Oliveira face history.", flush=True)
        count = int(data["state_length"])
        result = tuple(jnp.asarray(data[f"s{k}"]) for k in range(count))
        if result[0].shape != (Ncells,) or result[4].shape != (Nfaces,):
            raise ValueError("Checkpoint mesh size does not match this mesh.")
        if "model" not in data or "boundarySignature" not in data:
            raise ValueError("Checkpoint lacks model/boundary metadata; an exact restart cannot be certified.")
        if "model" in data:
            expected = np.array([USE_OLIVEIRA, USE_IMPLICIT_POLYMER], dtype=bool)
            if not np.array_equal(data["model"], expected):
                raise ValueError("Checkpoint numerical switches differ; this is not an exact restart.")
            if not np.array_equal(data["parameters"], np.asarray([Re, Wi, beta, L, kMAD, Sc, Gamma_psi, USE_MOMENTUM_CONVECTION, PSEUDO_2D])):
                raise ValueError("Checkpoint physical parameters differ.")
            if str(data["boundarySignature"]) not in (boundarySignature, legacyBoundarySignature):
                raise ValueError("Checkpoint boundary data or face discretization differs.")
            if str(data["boundarySignature"]) == legacyBoundarySignature:
                print(
                    "Loaded saved fields with corrected face-average reconstruction; numerical transition, not exact old trajectory.",
                    flush=True,
                )
            if str(data["meshSignature"]) != meshSignature:
                raise ValueError("Checkpoint mesh geometry differs.")
        if USE_OLIVEIRA and count != 23:
            raise ValueError("Oliveira restart requires saved vector face history. A legacy checkpoint is not an exact restart.")
        if USE_OLIVEIRA and result[22].shape != (Nfaces, 3):
            raise ValueError("Checkpoint vector face history has the wrong shape.")
        if not USE_OLIVEIRA and count != 22:
            raise ValueError("Checkpoint state layout differs from the selected model.")
        return result, data

    def restartVTU(path, time_n):
        U, p, A, Psi, eigenvalues, R = readVTUFields(path)
        time_n = jnp.asarray(time_n, dtype=jnp.float64)
        p = normalise_pressure(p)
        Ubc = jnp.stack(velocity_bcs(time_n, mesh_data=operators), axis=1)
        W = faceBoundary(faceAverage(U, Ubc), Ubc)
        Sf = operators["Sf"]
        D = operators["face_divergence"]
        J = operators["pressure_face_matrix"]

        # Existing pressure operator is -D @ J. Project only the missing face history.
        for _ in range(3):
            F = jnp.sum(W * Sf, axis=1)
            divergence = float(jnp.max(jnp.abs((D @ F) / cell_volumes)))
            if divergence <= 1e-8:
                break
            phi, ok = compactPressureNative(-(D @ F), jnp.zeros_like(p))
            if not bool(ok):
                raise RuntimeError("VTU restart face projection did not converge.")
            W = faceBoundary(W - ((J @ phi) / jnp.sum(Sf * Sf, axis=1))[:, None] * Sf, Ubc)

        F = jnp.sum(W * Sf, axis=1)
        divergence = float(jnp.max(jnp.abs(face_to_cell_sum(F) / cell_volumes)))
        if not np.isfinite(divergence) or divergence > 1e-8:
            raise RuntimeError(f"VTU restart face divergence too large: {divergence:.3e}")

        # Reinitialise unavailable caches; the adaptive driver starts with A_prev = A.
        result = (*U.T, p, F, *Psi.reshape(Ncells, 9).T, tau_stress(A, L, 0), A, eigenvalues, R, jnp.zeros_like(U), time_n, p, jnp.asarray(dt),)
        print(f"Approximate VTU restart at t*={float(time_n):.8f}; max divergence={divergence:.3e}", flush=True)
        return result + (W,) if USE_OLIVEIRA else result
    return (restartState, restartVTU,)


def build_output(cell_ids, cell_volumes, endpoint_pressure, face_to_cell_sum, meshio, np, output_cells, points):
    def save_snapshot(filename, state, *, divergence=None):
        """Transfer solution fields for writing a VTU snapshot; numerical stepping is elsewhere."""
        u, v, w, p, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A = state[:18]

        p = endpoint_pressure(state)
        u_np, v_np, w_np, p_np = map(np.asarray, (u, v, w, p))
        An_np = np.asarray(An)
        div_np = np.asarray(face_to_cell_sum(F) / cell_volumes if divergence is None else divergence)
        traceA_np = np.trace(An_np, axis1=1, axis2=2)

        velocity = np.column_stack((u_np, v_np, w_np))
        velocity_mag = np.linalg.norm(velocity, axis=1)

        fields = {
            "velocity": velocity,
            "velocity_magnitude": velocity_mag,
            "pressure": p_np,
            "divergence": div_np,
            "traceA": traceA_np,
            "A11": An_np[:, 0, 0],
            "A12": An_np[:, 0, 1],
            "A13": An_np[:, 0, 2],
            "A22": An_np[:, 1, 1],
            "A23": An_np[:, 1, 2],
            "A33": An_np[:, 2, 2],
        }

        output_cell_data = {name: [data[ids] for ids in cell_ids] for name, data in fields.items()}
        output_mesh = meshio.Mesh(points=np.asarray(points), cells=output_cells, cell_data=output_cell_data)
        meshio.write(filename, output_mesh)

        # Read the VTU straight back from disk
        check_mesh = meshio.read(filename)

        traceA_written = np.concatenate([np.asarray(block) for block in check_mesh.cell_data["traceA"]])
    return (save_snapshot,)


def build_snapshot_callback(Gamma_psi, L, PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    boundarySignature, kMAD, meshSignature, np, os, save_snapshot, snapshot_dir):
    # Write a snapshot and its full restart/controller state.
    def scan_snapshot(snapshot_number, solution, divergence, restart_data):
        # All callback inputs are host arrays; never launch nested GPU operations.
        """Write a snapshot and its full restart/controller state."""
        filename = os.path.join(snapshot_dir, f"flow_{int(snapshot_number):05d}.vtu")
        solution = tuple(np.asarray(x) for x in solution)
        An_prev, dt_prev, retry_cap, t, i, next_id, next_save = restart_data
        data = {f"s{k}": x for k, x in enumerate(solution)}
        data.update(
            state_length=np.asarray(len(solution)),
            An_prev=np.asarray(An_prev),
            dt_prev=np.asarray(dt_prev),
            dt=np.asarray(dt_prev),
            retry_cap=np.asarray(retry_cap),
            t=np.asarray(t),
            i=np.asarray(i),
            snapshot_id=np.asarray(next_id),
            next_save_time=np.asarray(next_save),
        )
        data.update(
            model=np.asarray([USE_OLIVEIRA, USE_IMPLICIT_POLYMER], dtype=bool),
            parameters=np.asarray([Re, Wi, beta, L, kMAD, Sc, Gamma_psi, USE_MOMENTUM_CONVECTION, PSEUDO_2D]),
            meshSignature=np.asarray(meshSignature),
            boundarySignature=np.asarray(boundarySignature),
            stress_reconstruction=np.asarray("linear-stress-v1"),
        )
        path = os.path.join(snapshot_dir, f"checkpoint_{int(snapshot_number) % 2}.npz")
        with open(path + ".tmp", "wb") as file:
            np.savez(file, **data)
        os.replace(path + ".tmp", path)
        save_snapshot(filename, solution, divergence=np.asarray(divergence))
    return (scan_snapshot,)


def build_postprocessing(An, F, STEADY_ONLY, STEADY_OUTPUT_FILE, USE_STEADY_INITIALISATION, USE_VTU_RESTART, cell_ids, cell_volumes,
    endpoint_pressure, face_to_cell_sum, jnp, meshio, np, os, output_cells, points, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32,
    psi33, run_t0, snapshot_dir, state, time, u, v, w):
    print(f"Total runtime = {time.time()-run_t0:.1f}s")

    # Final solution
    p = endpoint_pressure(state)
    u = np.asarray(u)
    v = np.asarray(v)
    w = np.asarray(w)
    p = np.asarray(p)

    psi11 = np.asarray(psi11)
    psi12 = np.asarray(psi12)
    psi13 = np.asarray(psi13)
    psi21 = np.asarray(psi21)
    psi22 = np.asarray(psi22)
    psi23 = np.asarray(psi23)
    psi31 = np.asarray(psi31)
    psi32 = np.asarray(psi32)
    psi33 = np.asarray(psi33)

    div = np.asarray(face_to_cell_sum(F) / cell_volumes)

    traceA = np.asarray(jnp.trace(An, axis1=1, axis2=2))

    velocity = np.column_stack((u, v, w))
    velocity_mag = np.linalg.norm(velocity, axis=1)

    # Global cell-centred fields
    fields = {
        "velocity": np.asarray(velocity),
        "velocity_magnitude": np.asarray(velocity_mag),
        "pressure": np.asarray(p),
        "divergence": np.asarray(div),
        "A11": np.asarray(An[:, 0, 0]),
        "A12": np.asarray(An[:, 0, 1]),
        "A13": np.asarray(An[:, 0, 2]),
        "A21": np.asarray(An[:, 1, 0]),
        "A22": np.asarray(An[:, 1, 1]),
        "A23": np.asarray(An[:, 1, 2]),
        "A31": np.asarray(An[:, 2, 0]),
        "A32": np.asarray(An[:, 2, 1]),
        "A33": np.asarray(An[:, 2, 2]),
        "A": np.asarray(An),
        "traceA": np.asarray(traceA),
        "psi11": np.asarray(psi11),
        "psi12": np.asarray(psi12),
        "psi13": np.asarray(psi13),
        "psi21": np.asarray(psi21),
        "psi22": np.asarray(psi22),
        "psi23": np.asarray(psi23),
        "psi31": np.asarray(psi31),
        "psi32": np.asarray(psi32),
        "psi33": np.asarray(psi33),
    }

    # meshio requires one data array per cell block
    output_cell_data = {name: [data[ids] for ids in cell_ids] for name, data in fields.items()}

    output_mesh = meshio.Mesh(points=np.asarray(points), cells=output_cells, cell_data=output_cell_data)

    output_file = STEADY_OUTPUT_FILE if USE_STEADY_INITIALISATION and STEADY_ONLY else "Habla_M3_steady.vtu"
    if USE_VTU_RESTART:
        output_file = os.path.join(snapshot_dir, "Habla.vtu")
    meshio.write(output_file, output_mesh)

    print(f"Saved {output_file}")
