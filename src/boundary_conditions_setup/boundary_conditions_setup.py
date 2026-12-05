"""Boundary masks, prescribed values and inlet conformation."""
import numpy as np
import jax
import jax.numpy as jnp


def build_boundaries(
    INLET_RAMP_TIME, Nfaces, PRESSURE_DRIVEN, Uin,
    Vin, Wi, Win, cylinder_faces,
    face_centroids, face_entries, inlet_faces, is_connected,
    lid_faces, normals_oriented_unit, outlet_faces, periodic_faces,
    points, slip_faces, symmetry_faces, wall_faces,
    *, DEVELOPED_POLYMER_INLET=False, INLET_PROFILE="parabolic",
    LID_VELOCITY=(1.0, 0.0, 0.0), LID_PROFILE="uniform", LID_PROFILE_AXIS=0, LID_RAMP_TIME=0.0,
):
    if INLET_PROFILE not in ("uniform", "parabolic"):
        raise ValueError('INLET_PROFILE must be "uniform" or "parabolic".')
    if LID_PROFILE not in ("uniform", "smooth"):
        raise ValueError('LID_PROFILE must be "uniform" or "smooth".')
    if LID_PROFILE_AXIS not in (0, 1, 2):
        raise ValueError('LID_PROFILE_AXIS must be 0, 1 or 2.')
    if len(LID_VELOCITY) != 3 or LID_RAMP_TIME < 0.0:
        raise ValueError('Set a three-component LID_VELOCITY and nonnegative LID_RAMP_TIME.')

    lid_faces = lid_faces & ~periodic_faces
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
    tilted_faces = impermeable_bc & (jnp.sort(jnp.abs(normals_oriented_unit), axis=1)[:,-2] > 1e-12)
    coupled_boundary = bool(jnp.any(tilted_faces))
    slip_normal_components = (slip_bc & ~tilted_faces)[:,None] & (jnp.abs(normals_oriented_unit) > 1.0 - 1e-12)
    symmetry_normal_components = (symmetry_bc & ~tilted_faces)[:,None] & (jnp.abs(normals_oriented_unit) > 1.0 - 1e-12)
    velocity_dirichlet_faces = (jnp.repeat((velocity_inlet | noslip_faces | lid_faces)[:,None], 3, axis=1) | slip_normal_components | symmetry_normal_components)

    velocity_neumann_faces = jnp.repeat((impermeable_bc | outlet_open)[:,None], 3, axis=1) & ~velocity_dirichlet_faces

    pressure_dirichlet_faces = pressure_openings
    pressure_neumann_faces = (~is_connected) & ~pressure_dirichlet_faces

    pressure_has_nullspace = not bool(jnp.any(pressure_dirichlet_faces))
    p_bc = jnp.zeros(Nfaces)

    psi_dirichlet_faces = velocity_inlet
    psi_neumann_faces = outlet_open

    tau_dirichlet_faces = psi_dirichlet_faces
    tau_neumann_faces = psi_neumann_faces
    boundary_faces = ~is_connected

    if np.any(np.asarray(inlet_open)):
        inlet_nodes = np.unique(np.concatenate([face_entries[f]['nodes'] for f in np.flatnonzero(np.asarray(inlet_open))]))
        inlet_y = points[inlet_nodes,1]
        centre_faces = np.asarray(symmetry_bc) & (np.abs(np.asarray(normals_oriented_unit)[:,1]) > 1. - 1e-12)
        centre_y = (float(np.mean(np.asarray(face_centroids)[centre_faces,1])) if np.any(centre_faces) else 0.5*float(inlet_y.min() + inlet_y.max()))
        H1 = float(np.max(np.abs(inlet_y - centre_y)))
        if INLET_PROFILE == "parabolic":
            if H1 <= 0.0:
                raise ValueError('The parabolic inlet requires a nonzero y extent; use a uniform inlet otherwise.')
            inlet_profile = 1.5*(1. - ((face_centroids[:,1] - centre_y)/H1)**2)
        else:
            inlet_profile = jnp.ones(Nfaces)
    else:
        centre_y = 0.0
        H1 = 1.0
        inlet_profile = jnp.ones(Nfaces)  # Unused: there is no velocity inlet.
    # Reflection symmetry zeros tensor entries with one normal/tangential index.
    normal_component = jnp.abs(normals_oriented_unit) > 1.0 - 1e-12
    tensor_symmetry_odd = (symmetry_bc[:,None,None] & (normal_component[:,:,None] != normal_component[:,None,:])).reshape(Nfaces, 9)
    #===========================================================================================================================================================

    #===========================================================================================================================================================

    #This function can be tweaked to implement different inlet velocity profiles.
    @jax.jit
    def inlet_velocity(t, amplitude=None):
        amplitude = Uin if amplitude is None else amplitude
        if PRESSURE_DRIVEN:
            return jnp.asarray(0.0), jnp.asarray(0.0)
        if INLET_RAMP_TIME <= 0.0:
            return jnp.asarray(amplitude), jnp.asarray(0.0)
        r = jnp.clip(t/INLET_RAMP_TIME, 0.0, 1.0)
        speed = amplitude*r**3*(10.0 + r*(-15.0 + 6.0*r))
        speed_dt = amplitude*30.0*r**2*(1.0 - r)**2/INLET_RAMP_TIME
        return speed, speed_dt

    #A uniform moving wall is the default; the smooth profile is optional.
    lid_profile = jnp.ones(Nfaces)
    if LID_PROFILE == "smooth" and np.any(np.asarray(lid_faces)):
        lid_nodes = np.unique(np.concatenate([face_entries[f]['nodes'] for f in np.flatnonzero(np.asarray(lid_faces))]))
        position = np.asarray(points)[lid_nodes,LID_PROFILE_AXIS]
        length = float(position.max() - position.min())
        if length <= 0.0:
            raise ValueError('Choose LID_PROFILE_AXIS along the moving wall.')
        coordinate = (face_centroids[:,LID_PROFILE_AXIS] - float(position.min()))/length
        lid_profile = 16.0*coordinate**2*(1.0 - coordinate)**2

    #sets the velocity BCs for the simulation.
    @jax.jit
    def velocity_bcs(t=0.0, *, mesh_data=None):

        if mesh_data is None:
            mesh_data = {
                'inlet_faces': inlet_faces,
                'periodic_faces': periodic_faces,
                'inlet_profile': inlet_profile,
                'lid_faces': lid_faces,
                'lid_profile': lid_profile
            }

        mask = mesh_data['inlet_faces'] & ~mesh_data['periodic_faces'] & ~PRESSURE_DRIVEN #Velocity BCs can only be set at the inlet and only if the simulation is not pressure driven. Periodic faces are excluded from the velocity BCs.

        u_value, _ = inlet_velocity(t, Uin)
        v_value, _ = inlet_velocity(t, Vin)
        w_value, _ = inlet_velocity(t, Win)

        u = jnp.where(mask, u_value*mesh_data['inlet_profile'], 0.0)
        v = jnp.where(mask, v_value, 0.0)
        w = jnp.where(mask, w_value, 0.0)

        #Apply moving-wall data independently of inlet and pressure-driven settings.
        ramp = 1.0
        if LID_RAMP_TIME > 0.0:
            r = jnp.clip(t/LID_RAMP_TIME, 0.0, 1.0)
            ramp = r**3*(10.0 + r*(-15.0 + 6.0*r))
        moving = mesh_data['lid_faces'] & ~mesh_data['periodic_faces']
        profile = ramp*mesh_data['lid_profile']
        u = jnp.where(moving, LID_VELOCITY[0]*profile, u)
        v = jnp.where(moving, LID_VELOCITY[1]*profile, v)
        w = jnp.where(moving, LID_VELOCITY[2]*profile, w)
        return u, v, w

    u_bc, v_bc, w_bc = velocity_bcs()

    # Relaxed incoming polymer by default; optionally use the developed channel tensor.
    shear_inlet = jnp.zeros(Nfaces)
    A_bc = jnp.broadcast_to(jnp.eye(3), (Nfaces, 3, 3))
    if DEVELOPED_POLYMER_INLET:
        shear_inlet = -3.0*Uin*(face_centroids[:,1] - centre_y)/H1**2
        shear_inlet = jnp.where(inlet_open, Wi*shear_inlet, 0.0)
        A_bc = A_bc.at[:,0,0].set(1.0 + 2.0*shear_inlet**2)
        A_bc = A_bc.at[:,0,1].set(shear_inlet).at[:,1,0].set(shear_inlet)
    # Derive log-conformation from the same A_bc so material BCs stay consistent.
    eig_bc, R_bc = jnp.linalg.eigh(A_bc)
    psi_bc = jnp.einsum('fik,fk,fjk->fij', R_bc, jnp.log(eig_bc), R_bc).reshape(Nfaces, 9)
    A_bc = A_bc.reshape(Nfaces, 9)

    return (
        slip_faces, symmetry_faces, noslip_faces, inlet_open,
        outlet_open, slip_bc, symmetry_bc, velocity_inlet,
        pressure_openings, impermeable_bc, tilted_faces, coupled_boundary,
        slip_normal_components, symmetry_normal_components, velocity_dirichlet_faces, velocity_neumann_faces,
        pressure_dirichlet_faces, pressure_neumann_faces, pressure_has_nullspace, p_bc,
        psi_dirichlet_faces, psi_neumann_faces, tau_dirichlet_faces, tau_neumann_faces,
        boundary_faces, centre_y, H1, inlet_profile,
        tensor_symmetry_odd, inlet_velocity, lid_profile, velocity_bcs,
        u_bc, v_bc, w_bc, shear_inlet,
        A_bc, psi_bc,
    )
