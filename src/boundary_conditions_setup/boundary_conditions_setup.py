# Numerical functions and setup moved from the supplied solver.

def build_boundaries(
    INLET_RAMP_TIME,
    LID_DRIVEN,
    Nfaces,
    PRESSURE_DRIVEN,
    PSEUDO_2D,
    USE_PARABOLIC_INLET,
    Uin,
    Vin,
    Win,
    cylinder_faces,
    face_centroids,
    face_entries,
    inlet_faces,
    is_connected,
    jax,
    jnp,
    lid_faces,
    normals_oriented_unit,
    np,
    outlet_faces,
    periodic_faces,
    points,
    slip_faces,
    symmetry_faces,
    wall_faces,
):
    known_faces = inlet_faces | outlet_faces | wall_faces | cylinder_faces | slip_faces | symmetry_faces | periodic_faces | lid_faces
    if np.any(np.asarray((~is_connected) & ~known_faces)):
        raise ValueError("Unclassified boundary faces; define their physical tags before solving.")
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # CENTRAL BOUNDARY DEFINITIONS — edit masks and values here.
    # Periodic faces are connections, so every physical BC excludes them.
    # These masks also constrain normal flux inside the existing kernels.

    slip_faces = slip_faces & ~periodic_faces
    symmetry_faces = symmetry_faces & ~periodic_faces
    noslip_faces = (wall_faces | cylinder_faces) & ~periodic_faces
    inlet_open = inlet_faces & ~periodic_faces
    outlet_open = outlet_faces & ~periodic_faces
    slip_bc = slip_faces & ~periodic_faces
    symmetry_bc = symmetry_faces & ~periodic_faces
    velocity_inlet = inlet_open if not PRESSURE_DRIVEN else jnp.zeros_like(inlet_open)
    pressure_openings = (inlet_open | outlet_open) if PRESSURE_DRIVEN else outlet_open

    impermeable_bc = slip_bc | symmetry_bc
    plane_normals = np.asarray(normals_oriented_unit)[np.asarray(impermeable_bc)]
    tilted_faces = impermeable_bc & (jnp.sort(jnp.abs(normals_oriented_unit), axis=1)[:, -2] > 1e-12)
    coupled_boundary = bool(jnp.any(tilted_faces))
    slip_normal_components = (slip_bc & ~tilted_faces)[:, None] & (jnp.abs(normals_oriented_unit) > 1.0 - 1e-12)
    symmetry_normal_components = (symmetry_bc & ~tilted_faces)[:, None] & (jnp.abs(normals_oriented_unit) > 1.0 - 1e-12)
    velocity_dirichlet_faces = (jnp.repeat((velocity_inlet | noslip_faces | lid_faces)[:, None], 3, axis=1) | slip_normal_components | symmetry_normal_components)

    velocity_neumann_faces = jnp.repeat((impermeable_bc | outlet_open)[:, None], 3, axis=1) & ~velocity_dirichlet_faces

    pressure_dirichlet_faces = pressure_openings
    pressure_neumann_faces = (~is_connected) & ~pressure_dirichlet_faces

    pressure_has_nullspace = not bool(jnp.any(pressure_dirichlet_faces))
    p_bc = jnp.zeros(Nfaces)

    psi_dirichlet_faces = velocity_inlet
    psi_neumann_faces = (outlet_open | noslip_faces | lid_faces if LID_DRIVEN else outlet_open)

    tau_dirichlet_faces = psi_dirichlet_faces
    tau_neumann_faces = psi_neumann_faces
    boundary_faces = ~is_connected

    if np.any(np.asarray(inlet_open)):
        inlet_nodes = np.unique(np.concatenate([face_entries[f]["nodes"] for f in np.flatnonzero(np.asarray(inlet_open))]))
        inlet_y = points[inlet_nodes, 1]
        centre_faces = np.asarray(symmetry_bc) & (np.abs(np.asarray(normals_oriented_unit)[:, 1]) > 1.0 - 1e-12)
        centre_y = (float(np.mean(np.asarray(face_centroids)[centre_faces, 1])) if np.any(centre_faces) else 0.5 * float(inlet_y.min() + inlet_y.max()))
        H1 = float(np.max(np.abs(inlet_y - centre_y)))
        inlet_profile = (1.5 * (1.0 - ((face_centroids[:, 1] - centre_y) / H1) ** 2) if USE_PARABOLIC_INLET else jnp.ones(Nfaces))
    else:
        centre_y = 0.0
        H1 = 1.0
        inlet_profile = jnp.ones(Nfaces)  # Unused: there is no velocity inlet.
    # Reflection symmetry zeros tensor entries with one normal/tangential index.
    normal_component = jnp.abs(normals_oriented_unit) > 1.0 - 1e-12
    tensor_symmetry_odd = (symmetry_bc[:, None, None] & (normal_component[:, :, None] != normal_component[:, None, :])).reshape(Nfaces, 9)
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================


    # This function can be tweaked to implement different inlet velocity profiles.
    @jax.jit
    def inlet_velocity(t, amplitude=None):
        """This function can be tweaked to implement different inlet velocity profiles."""
        amplitude = Uin if amplitude is None else amplitude
        if PRESSURE_DRIVEN:
            return jnp.asarray(0.0), jnp.asarray(0.0)
        if INLET_RAMP_TIME <= 0.0:
            return jnp.asarray(amplitude), jnp.asarray(0.0)
        r = jnp.clip(t / INLET_RAMP_TIME, 0.0, 1.0)
        speed = amplitude * r**3 * (10.0 + r * (-15.0 + 6.0 * r))
        speed_dt = amplitude * 30.0 * r**2 * (1.0 - r) ** 2 / INLET_RAMP_TIME
        return speed, speed_dt

    if LID_DRIVEN and not PSEUDO_2D:
        x = face_centroids[:, 0]
        z = face_centroids[:, 2]
        lid_profile = 256.0 * x**2 * (1.0 - x)**2 * z**2 * (1.0 - z)**2

    elif LID_DRIVEN and PSEUDO_2D:
        lid_profile = 16.0 * face_centroids[:, 0] ** 2 * (1.0 - face_centroids[:, 0]) ** 2

    else:
        lid_profile = jnp.zeros(Nfaces)

    # sets the velocity BCs for the simulation.
    @jax.jit
    def velocity_bcs(t=0.0, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = {
                "inlet_faces": inlet_faces,
                "periodic_faces": periodic_faces,
                "inlet_profile": inlet_profile,
                "lid_faces": lid_faces if LID_DRIVEN else None,
                "lid_profile": lid_profile if LID_DRIVEN else None,
            }

        mask = (mesh_data["inlet_faces"] & ~mesh_data["periodic_faces"] & (not PRESSURE_DRIVEN))

        u_value, _ = inlet_velocity(t, Uin)
        v_value, _ = inlet_velocity(t, Vin)
        w_value, _ = inlet_velocity(t, Win)

        u = jnp.where(mask, u_value * mesh_data["inlet_profile"], 0.0)
        v = jnp.where(mask, v_value * mesh_data["inlet_profile"], 0.0)
        w = jnp.where(mask, w_value * mesh_data["inlet_profile"], 0.0)

        if LID_DRIVEN:
            lid_ramp = 0.5 * (1.0 + jnp.tanh(8.0 * (t - 0.5)))
            u = jnp.where(mesh_data["lid_faces"], lid_ramp * mesh_data["lid_profile"], u)

        return u, v, w


    u_bc, v_bc, w_bc = velocity_bcs()

    # Relaxed polymer inlet: A = I, Psi = 0 and polymer stress = 0.
    A_bc = jnp.broadcast_to(jnp.eye(3).reshape(1, 9), (Nfaces, 9))
    # Derive log-conformation from the same A_bc so material BCs stay consistent.
    psi_bc = jnp.zeros((Nfaces, 9), dtype=A_bc.dtype)
    # ================= END CENTRAL BOUNDARY DEFINITIONS =================
    return (
        A_bc,
        coupled_boundary,
        impermeable_bc,
        inlet_profile,
        inlet_velocity,
        lid_profile,
        p_bc,
        pressure_dirichlet_faces,
        pressure_has_nullspace,
        pressure_neumann_faces,
        psi_bc,
        psi_dirichlet_faces,
        psi_neumann_faces,
        slip_faces,
        symmetry_faces,
        tau_dirichlet_faces,
        tau_neumann_faces,
        tensor_symmetry_odd,
        tilted_faces,
        u_bc,
        v_bc,
        velocity_bcs,
        velocity_dirichlet_faces,
        velocity_neumann_faces,
        w_bc,
    )
