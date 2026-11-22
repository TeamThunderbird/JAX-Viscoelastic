"""Existing VTU snapshots, rotating checkpoints and restart loading."""
import os
import meshio
import numpy as np
import jax.numpy as jnp


def build_restart(
    Gamma_psi, L, Ncells, Nfaces,
    PSEUDO_2D, Re, Sc, USE_IMPLICIT_POLYMER,
    USE_MOMENTUM_CONVECTION, USE_OLIVEIRA, Wi, beta,
    boundarySignature, kMAD, legacyBoundarySignature, meshSignature,
):
    #Load the saved state and check restart compatibility.
    def restartState(path, initial):
        with np.load(path, allow_pickle=False) as file:
            data = {name: file[name] for name in file.files}
        count = int(data['state_length'])
        result = tuple(jnp.asarray(data[f's{k}']) for k in range(count))
        if result[0].shape != (Ncells,) or result[4].shape != (Nfaces,):
            raise ValueError('Checkpoint mesh size does not match this mesh.')
        if 'model' not in data or 'boundarySignature' not in data:
            raise ValueError('Checkpoint lacks model/boundary metadata; an exact restart cannot be certified.')
        if 'model' in data:
            expected = np.array([USE_OLIVEIRA,USE_IMPLICIT_POLYMER], dtype=bool)
            if not np.array_equal(data['model'], expected):
                raise ValueError('Checkpoint numerical switches differ; this is not an exact restart.')
            if not np.array_equal(data['parameters'], np.asarray([Re,Wi,beta,L,kMAD,Sc,Gamma_psi,USE_MOMENTUM_CONVECTION,PSEUDO_2D])):
                raise ValueError('Checkpoint physical parameters differ.')
            if str(data['boundarySignature']) not in (boundarySignature, legacyBoundarySignature):
                raise ValueError('Checkpoint boundary data or face discretization differs.')
            if str(data['boundarySignature']) == legacyBoundarySignature:
                print(
                    'Loaded saved fields with corrected face-average reconstruction; numerical transition, not exact old trajectory.',
                    flush=True
                )
            if str(data['meshSignature']) != meshSignature:
                raise ValueError('Checkpoint mesh geometry differs.')
        if USE_OLIVEIRA and count != 23:
            raise ValueError('Oliveira restart requires saved vector face history. A legacy checkpoint is not an exact restart.')
        if USE_OLIVEIRA and result[22].shape != (Nfaces, 3):
            raise ValueError('Checkpoint vector face history has the wrong shape.')
        if not USE_OLIVEIRA and count != 22:
            raise ValueError('Checkpoint state layout differs from the selected model.')
        return result, data


    return restartState


def build_output(
    Gamma_psi, L, PSEUDO_2D, Re,
    Sc, USE_IMPLICIT_POLYMER, USE_MOMENTUM_CONVECTION, USE_OLIVEIRA,
    Wi, beta, boundarySignature, cell_ids,
    cell_volumes, endpoint_pressure, face_to_cell_sum, kMAD,
    meshSignature, output_cells, points, snapshot_dir,
):
    #Write the existing cell fields and mesh to VTU.
    def save_snapshot(filename, state, *, divergence=None):
        u, v, w, p, F, psi11, psi12, psi13, psi21, psi22, psi23, psi31, psi32, psi33, tau_n, An, eigvals_A, R_A = state[:18]

        p = endpoint_pressure(state)
        u_np, v_np, w_np, p_np = map(np.asarray, (u, v, w, p))
        An_np = np.asarray(An)
        div_np = np.asarray(face_to_cell_sum(F)/cell_volumes if divergence is None else divergence)
        traceA_np = np.trace(An_np, axis1=1, axis2=2)

        velocity = np.column_stack((u_np, v_np, w_np))
        velocity_mag = np.linalg.norm(velocity, axis=1)

        fields = {
            "velocity": velocity,
            "velocity_magnitude": velocity_mag,
            "pressure": p_np,
            "divergence": div_np,
            "traceA": traceA_np,
            "A11": An_np[:,0,0],
            "A12": An_np[:,0,1],
            "A13": An_np[:,0,2],
            "A22": An_np[:,1,1],
            "A23": An_np[:,1,2],
            "A33": An_np[:,2,2]
        }

        output_cell_data = {name: [data[ids] for ids in cell_ids] for name, data in fields.items()}
        output_mesh = meshio.Mesh(points=np.asarray(points), cells=output_cells, cell_data=output_cell_data)
        meshio.write(filename, output_mesh)

        # Read the VTU straight back from disk
        check_mesh = meshio.read(filename)

        traceA_written = np.concatenate([np.asarray(block) for block in check_mesh.cell_data["traceA"]])


    #Write the snapshot and alternating full-state checkpoint.
    def scan_snapshot(snapshot_number, solution, divergence, restart_data):
        # All callback inputs are host arrays; never launch nested GPU operations.
        filename = os.path.join(snapshot_dir, f"flow_{int(snapshot_number):05d}.vtu")
        solution = tuple(np.asarray(x) for x in solution)
        An_prev, dt_prev, retry_cap, t, i, next_id, next_save = restart_data
        data = {f"s{k}": x for k, x in enumerate(solution)}
        data.update(state_length=np.asarray(len(solution)), An_prev=np.asarray(An_prev), dt_prev=np.asarray(dt_prev),
            dt=np.asarray(dt_prev), retry_cap=np.asarray(retry_cap), t=np.asarray(t), i=np.asarray(i), snapshot_id=np.asarray(next_id),
            next_save_time=np.asarray(next_save))
        data.update(model=np.asarray([USE_OLIVEIRA,USE_IMPLICIT_POLYMER], dtype=bool),
            parameters=np.asarray([Re,Wi,beta,L,kMAD,Sc,Gamma_psi,USE_MOMENTUM_CONVECTION,PSEUDO_2D]),
            meshSignature=np.asarray(meshSignature), boundarySignature=np.asarray(boundarySignature))
        path = os.path.join(snapshot_dir, f"checkpoint_{int(snapshot_number) % 2}.npz")
        with open(path + ".tmp", "wb") as file:
            np.savez(file, **data)
        os.replace(path + ".tmp", path)
        save_snapshot(filename, solution, divergence=np.asarray(divergence))


    return save_snapshot, scan_snapshot


