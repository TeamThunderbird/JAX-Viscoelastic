# Numerical functions and setup moved from the supplied solver.

def build_mesh(MESH_FILE, MESH_IS_NONDIMENSIONAL, PERIODIC_PATCH_A, PERIODIC_PATCH_B, PRESSURE_DRIVEN, PSEUDO_2D, REFERENCE_LENGTH, R_periodic,
    USE_PERIODIC_BCS, Win, jnp, meshio, np, t_periodic):
    mesh = meshio.read(MESH_FILE)

    if (
        not MESH_IS_NONDIMENSIONAL
    ):  # set True if .msh is generated using nondimensional units, else set False and specify REFERENCE_LENGTH in mesh units
        if REFERENCE_LENGTH <= 0.0:
            raise ValueError("REFERENCE_LENGTH must be positive.")
        mesh.points = mesh.points / REFERENCE_LENGTH
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # reads the .msh file and determines the available physical tags for boundary conditions
    field_data = mesh.field_data
    inlet_id = field_data["inlet"][0] if "inlet" in field_data else None
    outlet_id = field_data["outlet"][0] if "outlet" in field_data else None
    walls_id = field_data["walls"][0] if "walls" in field_data else None
    cylinder_id = field_data["cylinder"][0] if "cylinder" in field_data else None
    slip_id = field_data["slip"][0] if "slip" in field_data else None
    symmetry_id = field_data["symmetry"][0] if "symmetry" in field_data else None
    lid_id = field_data["lid"][0] if "lid" in field_data else None
    points = mesh.points

    # dictionary containing the node numbers for each allowed cell type, and the local face definitions for each cell type
    CELL_FACES = {
        "tetra": [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        "wedge": [[0, 1, 2], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]],
        "pyramid": [[0, 1, 2, 3], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        "hexahedron": [[0, 1, 2, 3], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    }
    points = mesh.points
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # This block determines if the unstructured mesh is made up of supported elements. Polyhedrals are currently not supported.
    # Even 2D simulations require a volume mesh with a one cell extrusion so that the solver can reconstruct the 3D geometry for the surface integrals.
    # The solver will raise an error if the mesh is not suitable. Nothing will vary in the single cell extrusion direction so it's essentially 2D
    unsupported = sorted({block.type for block in mesh.cells if block.dim == 3 and block.type not in CELL_FACES})
    if unsupported:
        raise ValueError(f"Unsupported volume elements {unsupported}; supported linear types are {list(CELL_FACES)}.")
    unsupported_surface = sorted({block.type for block in mesh.cells if block.dim == 2 and block.type not in ("triangle", "quad", "polygon")})
    if unsupported_surface:
        raise ValueError(f"Unsupported boundary elements {unsupported_surface}; use linear surface faces.")
    if not any(block.dim == 3 for block in mesh.cells):
        raise ValueError("A volume mesh is required; pseudo-2D uses one extruded hex/prism layer.")
    cell_records = []

    for cell_type, local_faces in CELL_FACES.items():
        if cell_type not in mesh.cells_dict:
            continue

        for nodes in mesh.cells_dict[cell_type]:
            cell_records.append((cell_type, np.asarray(nodes, dtype=int)))
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # This block checks whether the face in question is a quadrilateral or a triangle and collects quads and triangles present in the mesh.
    # To make mixed element meshes compatible in terms of connectivity, quadrilateral faces are split into two triangles. Triangular faces are stored for later use.
    has_quad_faces = any(any(len(face) == 4 for face in CELL_FACES[ctype]) for ctype, _ in cell_records)
    triangular_faces = {tuple(sorted(int(j) for j in face)) for face in mesh.cells_dict.get("triangle", [])} if has_quad_faces else set()
    if has_quad_faces and any(ctype != "hexahedron" for ctype, _ in cell_records):
        for ctype, nodes in cell_records:
            for face in CELL_FACES[ctype]:
                if len(face) == 3:
                    triangular_faces.add(tuple(sorted(int(nodes[j]) for j in face)))
    face_parts = {}
    # ===========================================================================================================================================================


    # ===========================================================================================================================================================
    # Determines whether a quadrilateral face is planar or not. If planar, the face is split into triangles else it is stored as is.
    # Use global vertex IDs to identify a face independently of ordering.
    # Preserve previously chosen triangulations across adjacent cells.
    # Test coplanarity using the fourth vertex's distance from the first-three plane.
    # Match existing triangular connectivity; otherwise triangulate warped quads deterministically.
    def mesh_face_parts(node_ids):
        """Determines whether a quadrilateral face is planar or not. If planar, the face is split into triangles else it is stored as is. Use global vertex IDs to identify a face independently of ordering. Preserve previously chosen triangulations across adjacent cells. Test coplanarity using the fourth vertex's distance from the first-three plane. Match existing triangular connectivity; otherwise triangulate warped quads deterministically."""
        nodes = tuple(int(j) for j in node_ids)  # contains the node numbers for the face in question
        if len(nodes) != 4:  # return nodes if the face is not a quadrilateral face. Return the face unchanged.
            return (nodes,)
        key = tuple(
            sorted(nodes)
        )  # identifies the face uniquely by sorting the node numbers in ascending order. Ensures uniqueness of the face being processed.
        if key in face_parts:
            return face_parts[key]
        xyz = points[np.asarray(nodes)]  # xyz is a 4x3 array containing the coordinates of the four nodes of the quadrilateral face.
        # Each row corresponds to a node, and each column corresponds to a coordinate (x, y, z).
        scale = max(1.0, float(np.max(np.abs(xyz))))
        tolerance = 256.0 * np.finfo(float).eps * scale
        normal = np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])
        norm = np.linalg.norm(normal)
        planar = (
            norm > 0.0 and abs(np.dot(xyz[3] - xyz[0], normal)) <= tolerance * norm
        )  # checks whether the quadrilateral face is planar or not. If planar, it is split.
        parts = None
        for start in (0, 1):  # This loop checks the possible diagonals of the quad face in question. Checks candidate splits for the face.
            face = nodes[start:] + nodes[:start]
            candidate = ((face[0], face[1], face[2]), (face[0], face[2], face[3]))
            if all(tuple(sorted(part)) in triangular_faces for part in candidate):
                parts = candidate
                break
        if parts is None and not planar:
            # A geometric choice is invariant to owner orientation and translations.
            start = min(range(4), key=lambda j: tuple(xyz[j]))
            face = nodes[start:] + nodes[:start]
            parts = ((face[0], face[1], face[2]), (face[0], face[2], face[3]))
        if parts is not None:
            face_parts[key] = parts
            return parts
        return (nodes,)


    # Fan-triangulate the polygon around the vertex-average reference point.
    # Sum oriented triangle area vectors to obtain the face area vector.
    # Compute the projected-area-weighted polygon centroid.
    # Integrate the exact second moment of each triangle about the face centroid.
    # Sum triangle moments to obtain the face covariance for quadratic averaging.
    def polygon_geometry(node_ids):
        """Fan-triangulate the polygon around the vertex-average reference point. Sum oriented triangle area vectors to obtain the face area vector. Compute the projected-area-weighted polygon centroid. Integrate the exact second moment of each triangle about the face centroid. Sum triangle moments to obtain the face covariance for quadratic averaging."""
        xyz = points[np.asarray(node_ids)]
        reference = np.mean(xyz, axis=0)
        next_xyz = np.roll(xyz, -1, axis=0)
        triangle_Sf = 0.5 * np.cross(xyz - reference, next_xyz - reference)
        Sf = np.sum(triangle_Sf, axis=0)
        if not np.all(np.isfinite(Sf)) or np.linalg.norm(Sf) <= 0.0:
            raise ValueError(f"Degenerate face with nodes {list(node_ids)}.")

        weights = (triangle_Sf @ Sf) / np.dot(Sf, Sf)
        triangle_centroids = (reference + xyz + next_xyz) / 3.0
        xf = np.sum(weights[:, None] * triangle_centroids, axis=0)

        # A quadratic face average is its centroid value plus 0.5 * Hessian:covariance.
        r0, r1, r2 = reference - xf, xyz - xf, next_xyz - xf
        total = r0 + r1 + r2
        triangle_moment = (
            np.outer(r0, r0)[None, :, :]
            + r1[:, :, None] * r1[:, None, :]
            + r2[:, :, None] * r2[:, None, :]
            + total[:, :, None] * total[:, None, :]
        ) / 12.0
        covariance = np.einsum("t,tij->ij", weights, triangle_moment)
        return xf, Sf, np.linalg.norm(Sf), covariance


    # Use the vertex average as an interior reference for tetrahedral decomposition.
    # Subdivide each cell face into triangles and connect them to the interior point.
    # Compute each tetrahedron's volume using the scalar triple product.
    # Accumulate tetrahedron volumes and volume-weighted centroids.
    # Divide the first volume moment by total volume to obtain the cell centroid.
    def poly_cell_geometry(cell_nodes, local_faces):
        """Use the vertex average as an interior reference for tetrahedral decomposition. Subdivide each cell face into triangles and connect them to the interior point. Compute each tetrahedron's volume using the scalar triple product. Accumulate tetrahedron volumes and volume-weighted centroids. Divide the first volume moment by total volume to obtain the cell centroid."""
        xyz = points[np.asarray(cell_nodes)]

        # interior reference
        xref = np.mean(xyz, axis=0)

        volume = 0.0
        centroid_sum = np.zeros(3)

        for lf in local_faces:
            for face in mesh_face_parts(np.asarray(cell_nodes)[lf]):
                face_xyz = points[np.asarray(face)]
                xf = np.mean(face_xyz, axis=0)
                for i in range(len(face_xyz)):
                    a = face_xyz[i]
                    b = face_xyz[(i + 1) % len(face_xyz)]
                    tet_vol = abs(np.dot(xf - xref, np.cross(a - xref, b - xref))) / 6.0
                    tet_centroid = (xref + xf + a + b) / 4.0
                    volume += tet_vol
                    centroid_sum += tet_vol * tet_centroid
        if not np.isfinite(volume) or volume <= 0.0:
            raise ValueError("Degenerate volume cell.")

        centroid = centroid_sum / volume

        return centroid, volume


    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # This block computes the cell centroids and volumes for each cell in the mesh.
    Ncells = len(cell_records)

    cell_centroids = np.zeros((Ncells, 3))
    cell_volumes = np.zeros(Ncells)

    for cid, (ctype, nodes) in enumerate(cell_records):
        cell_centroids[cid], cell_volumes[cid] = poly_cell_geometry(nodes, CELL_FACES[ctype])

    face_dict = {}
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # builds face connectivity for the mesh. Each face is associated with an owner and a neighbour cell. If a face is a boundary face, it is only associated with an owner cell and the neighbour is set to -1.
    for cell_id, (ctype, cell) in enumerate(cell_records):
        for local_face in CELL_FACES[ctype]:
            parent = tuple(sorted(int(cell[j]) for j in local_face))
            for face_nodes in mesh_face_parts(tuple(cell[j] for j in local_face)):
                key = tuple(sorted(face_nodes))
                if (
                    key not in face_dict
                ):  # The first cell to encounter a particular face becomes the owner of that face. Any subsequent cell that encounters the same face become neighbours.
                    face_dict[key] = {"nodes": face_nodes, "owner": cell_id, "neighbour": -1}
                    if key != parent:
                        face_dict[key]["parent"] = parent
                else:
                    if face_dict[key]["neighbour"] != -1:
                        raise ValueError(
                            f"Non-manifold face {key}: more than two cells."
                        )  # A single face can only be connected to two cells. One owner and one neighbour.
                    face_dict[key]["neighbour"] = cell_id

    face_entries = list(face_dict.values())
    owners = np.array([f["owner"] for f in face_entries])
    neighbours = np.array([f["neighbour"] for f in face_entries])
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # This block computes the face centroids, face area vectors, face areas, and face covariance matrices for each face in the mesh.
    face_centroids = np.zeros((len(face_entries), 3))
    Sf_raw = np.zeros((len(face_entries), 3))
    face_areas = np.zeros(len(face_entries))
    face_covariance = np.zeros((len(face_entries), 3, 3))

    for i, f in enumerate(face_entries):
        xf, sf, area, face_covariance[i] = polygon_geometry(f["nodes"])
        face_centroids[i] = xf
        Sf_raw[i] = sf
        face_areas[i] = area

    # orient the face normals consistently. For internal face d=xN-xO, if its a boundary face d=xF-xO.
    for i in range(len(face_entries)):

        O = owners[i]
        N = neighbours[i]

        target = cell_centroids[N] - cell_centroids[O] if N != -1 else face_centroids[i] - cell_centroids[O]

        if np.dot(Sf_raw[i], target) < 0.0:
            Sf_raw[i] *= -1.0

    # Hessian and Covariance matrices are symmetric, so the face second moment is stored as a 6-component vector for each face. The components are [xx, yy, zz, xy, xz, yz].
    Sf = Sf_raw
    # Contract with Hessians stored as [xx, yy, zz, xy, xz, yz].
    face_second_moment = np.column_stack(
        (
            face_covariance[:, 0, 0],
            face_covariance[:, 1, 1],
            face_covariance[:, 2, 2],
            2.0 * face_covariance[:, 0, 1],
            2.0 * face_covariance[:, 0, 2],
            2.0 * face_covariance[:, 1, 2],
        )
    )
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # Checks if all the faces form a valid, properly enclosed cell volume.
    # Faces along with their outward area vectors encode the cell volume.
    geometry_closure = np.zeros((Ncells, 3))
    geometry_moment = np.zeros((Ncells, 3, 3))
    geometry_scale = np.zeros(Ncells)
    geometry_face_count = np.bincount(owners, minlength=Ncells)
    geometry_face_count += np.bincount(neighbours[neighbours >= 0], minlength=Ncells)
    for begin in range(0, len(owners), 8000):
        ids = np.arange(begin, min(begin + 8000, len(owners)))
        for cells, sign in ((owners[ids], 1.0), (neighbours[ids], -1.0)):
            use = cells >= 0
            cell = cells[use]
            face = ids[use]
            r = face_centroids[face] - cell_centroids[cell]
            np.add.at(geometry_closure, cell, sign * Sf[face])
            np.add.at(geometry_moment, cell, sign * r[:, :, None] * Sf[face, None, :])
            np.add.at(geometry_scale, cell, face_areas[face] * np.linalg.norm(r, axis=1))
    geometry_error = np.max(np.abs(geometry_moment - cell_volumes[:, None, None] * np.eye(3)), axis=(1, 2))
    geometry_area = np.zeros(Ncells)
    np.add.at(geometry_area, owners, face_areas)
    use = neighbours >= 0
    np.add.at(geometry_area, neighbours[use], face_areas[use])
    geometry_tolerance = (
        1024.0 * np.finfo(float).eps * (np.maximum(geometry_scale, cell_volumes) + geometry_area * np.max(np.abs(cell_centroids), axis=1))
    )
    bad = (geometry_error > geometry_tolerance) | (np.max(np.abs(geometry_closure), axis=1) > 1024.0 * np.finfo(float).eps * geometry_area)
    if np.any(bad):
        cell = int(np.flatnonzero(bad)[0])
        raise ValueError(f"Cell {cell}: inconsistent closed-surface/volume geometry; check cell ordering and validity.")
    del (geometry_closure, geometry_moment, geometry_scale, geometry_error, geometry_tolerance, geometry_area, bad)
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    boundary_elements = []

    # If a certain boundary condition is not present in the mesh, the corresponding array will be empty. The arrays are used to identify which faces belong to which boundary condition during the simulation.
    for stype in ("triangle", "quad", "polygon"):
        if stype not in mesh.cells_dict:
            continue

        scells = mesh.cells_dict[stype]
        sphys = mesh.cell_data_dict["gmsh:physical"][stype]

        for nodes, phys in zip(scells, sphys):
            boundary_elements.append((nodes, phys))

    face_to_index = {tuple(sorted(f["nodes"])): i for i, f in enumerate(face_entries)}

    Nfaces = len(face_entries)

    # Fills separate arrays for each boundary condition type. Each array is a boolean mask indicating which faces belong to that boundary condition.
    inlet_faces = np.zeros(Nfaces, dtype=bool)
    outlet_faces = np.zeros(Nfaces, dtype=bool)
    wall_faces = np.zeros(Nfaces, dtype=bool)
    cylinder_faces = np.zeros(Nfaces, dtype=bool)
    slip_faces = np.zeros(Nfaces, dtype=bool)
    lid_faces = np.zeros(Nfaces, dtype=bool)
    symmetry_faces = np.zeros(Nfaces, dtype=bool)

    face_physical_ids = np.full(Nfaces, -1, dtype=int)
    for face_nodes, phys in boundary_elements:
        key = tuple(sorted(face_nodes))
        keys = (key,) if key in face_to_index else tuple(tuple(sorted(part)) for part in face_parts.get(key, ()))
        if not keys:
            raise ValueError(f"Boundary element {key} is not a volume face.")
        for child in keys:
            face = face_to_index[child]
            if face_physical_ids[face] not in (-1, phys):
                raise ValueError(f"Face {child} has conflicting physical boundary tags.")
            face_physical_ids[face] = phys
            if phys == inlet_id:
                inlet_faces[face] = True
            elif phys == outlet_id:
                outlet_faces[face] = True
            elif phys == walls_id:
                wall_faces[face] = True
            elif phys == cylinder_id:
                cylinder_faces[face] = True
            elif phys == slip_id:
                slip_faces[face] = True
            elif phys == symmetry_id:
                symmetry_faces[face] = True
            elif phys == lid_id:
                lid_faces[face] = True

    normals_oriented_unit = Sf / (np.linalg.norm(Sf, axis=1)[:, None] + 1e-30)
    # ===========================================================================================================================================================


    # ===========================================================================================================================================================
    # This block sets up the periodic boundary conditions for the mesh. It checks if periodic patches are present in the mesh file.
    def build_periodic_connectivity(owners, face_centroids, faces_A, faces_B, R, t, tol=1e-8):
        """Pair matching translated patches; t maps patch B into patch A."""
        from scipy.spatial import cKDTree

        # Current implementation only supports translational periodicity (R=I). The function checks if the rotation matrix R is close to the identity matrix. If not, it raises a ValueError indicating that only translational periodicity is supported.
        if not np.allclose(R, np.eye(3), rtol=0.0, atol=1e-14):
            raise ValueError("This componentwise solver supports translational periodicity (R=I).")
        A, B = np.flatnonzero(faces_A), np.flatnonzero(faces_B)
        if not len(A) or len(A) != len(B) or np.any(faces_A & faces_B):
            raise ValueError("Periodic patches must be nonempty, disjoint and have matching face counts.")
        transformed = (
            face_centroids[B] @ R.T + t
        )  # maps the centroids of faces in patch B to the coordinate system of patch A using the rotation matrix R and translation vector t.
        distance, index = cKDTree(transformed).query(face_centroids[A])
        if np.any(distance > tol) or len(np.unique(index)) != len(B):
            raise ValueError("Periodic faces do not form a one-to-one translated match.")
        B = B[index]
        # Check actual polygons as well as their centroids; a centroid match alone
        # does not establish a conforming periodic face.
        for fA, fB in zip(A, B):
            xa = points[np.asarray(face_entries[fA]["nodes"])]
            xb = points[np.asarray(face_entries[fB]["nodes"])] @ R.T + t
            distance_v, index_v = cKDTree(xb).query(xa)
            if len(xa) != len(xb) or np.max(distance_v) > tol or len(np.unique(index_v)) != len(xa):
                raise ValueError("Periodic face polygons do not match under the translation.")
        if not np.allclose(Sf[A], -Sf[B], rtol=1e-9, atol=1e-12):
            raise ValueError("Periodic face area vectors must be equal and opposite.")
        periodic = np.zeros(len(owners), dtype=bool)
        partner = np.full(len(owners), -1, dtype=np.int32)
        periodic[A] = True
        periodic[B] = True
        partner[A] = B
        partner[B] = A
        R_face = np.tile(np.eye(3), (len(owners), 1, 1))
        t_face = np.zeros((len(owners), 3))
        R_face[A] = R
        R_face[B] = R.T
        t_face[A] = t
        t_face[B] = -(R.T @ t)
        return periodic, partner, R_face, t_face


    periodic_faces = np.zeros(Nfaces, dtype=bool)
    periodic_partner = np.full(Nfaces, -1, dtype=np.int32)
    periodic_R = np.tile(np.eye(3), (Nfaces, 1, 1))
    periodic_t = np.zeros((Nfaces, 3))

    # Checks if periodicity is enabled up top and also checks if the faces set as periodic are present in the mesh file.
    if USE_PERIODIC_BCS:
        if PERIODIC_PATCH_A not in field_data or PERIODIC_PATCH_B not in field_data:
            raise ValueError("Configured periodic patch name is absent from the mesh.")
        periodic_faces_a = face_physical_ids == field_data[PERIODIC_PATCH_A][0]
        periodic_faces_b = face_physical_ids == field_data[PERIODIC_PATCH_B][0]
        if not np.any(periodic_faces_a) or not np.any(periodic_faces_b):
            raise ValueError("Configured periodic patch has no boundary faces.")
        periodic_shift = (
            face_centroids[periodic_faces_a].mean(axis=0) - face_centroids[periodic_faces_b].mean(axis=0)
            if t_periodic is None
            else np.asarray(t_periodic, dtype=float)
        )
        periodic_faces, periodic_partner, periodic_R, periodic_t = build_periodic_connectivity(
            owners, face_centroids, periodic_faces_a, periodic_faces_b, R_periodic, periodic_shift
        )
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # Establish internal and periodic cell connectivity, treating each periodic
    # face pair as a single shared face with opposite owner-neighbour orientations.
    # Assemble per-cell face indices, orientation signs, and face counts.
    N_safe = np.where(neighbours != -1, neighbours, 0)
    N_safe[periodic_faces] = owners[periodic_partner[periodic_faces]]
    is_internal = neighbours != -1
    is_connected = is_internal | periodic_faces
    face_ids_np = np.arange(Nfaces)
    periodic_master = periodic_faces & (face_ids_np < periodic_partner)
    active_faces = (~periodic_faces) | periodic_master
    topological_connected = is_internal | periodic_master
    if USE_PERIODIC_BCS:
        periodic_slave_faces = np.flatnonzero(periodic_faces & ~periodic_master)
        # Identical geometry is represented with exactly opposite oriented vectors.
        Sf[periodic_slave_faces] = -Sf[periodic_partner[periodic_slave_faces]]
        face_areas[periodic_slave_faces] = face_areas[periodic_partner[periodic_slave_faces]]
        normals_oriented_unit = Sf / np.linalg.norm(Sf, axis=1)[:, None]

    max_faces_per_cell = int(np.max(geometry_face_count))

    cell_faces = np.zeros((Ncells, max_faces_per_cell), dtype=np.int32)
    cell_face_sign = np.zeros((Ncells, max_faces_per_cell), dtype=np.float64)
    cell_face_count = np.zeros(Ncells, dtype=np.int32)

    for f in range(Nfaces):

        if not active_faces[f]:
            continue

        O = owners[f]

        j = cell_face_count[O]
        cell_faces[O, j] = f
        cell_face_sign[O, j] = 1.0
        cell_face_count[O] += 1

        if is_internal[f]:
            N = neighbours[f]
        elif periodic_master[f]:
            N = owners[periodic_partner[f]]
        else:
            N = -1

        if N != -1:
            j = cell_face_count[N]
            cell_faces[N, j] = f
            cell_face_sign[N, j] = -1.0
            cell_face_count[N] += 1
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # convert to jax arrays for JIT and XLA compatibility. These arrays are used in the solver for various computations related to the mesh and boundary conditions.
    N_safe = jnp.asarray(N_safe)
    periodic_faces = jnp.asarray(periodic_faces)
    periodic_partner = jnp.asarray(periodic_partner)
    periodic_R = jnp.asarray(periodic_R)
    periodic_t = jnp.asarray(periodic_t)
    periodic_master = jnp.asarray(periodic_master)
    active_faces = jnp.asarray(active_faces)
    topological_connected = jnp.asarray(topological_connected)
    is_internal = jnp.asarray(is_internal)
    face_areas = jnp.asarray(face_areas)
    cell_volumes = jnp.asarray(cell_volumes)
    Sf = jnp.asarray(Sf)
    normals_oriented_unit = jnp.asarray(normals_oriented_unit)

    inlet_faces = jnp.asarray(inlet_faces)
    outlet_faces = jnp.asarray(outlet_faces)
    wall_faces = jnp.asarray(wall_faces)
    cylinder_faces = jnp.asarray(cylinder_faces)
    slip_faces = jnp.asarray(slip_faces)
    symmetry_faces = jnp.asarray(symmetry_faces)
    lid_faces = jnp.asarray(lid_faces)

    cell_faces = jnp.asarray(cell_faces)
    cell_face_sign = jnp.asarray(cell_face_sign)
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # CONSTANTS USED THROUGHOUT
    Ncells = cell_volumes.shape[0]
    Nfaces = face_areas.shape[0]

    outlet_cells = owners[outlet_faces]
    inlet_cells = owners[inlet_faces]
    wall_cells = owners[wall_faces]
    cyl_cells = owners[cylinder_faces]

    plane_tol = 128 * np.finfo(float).eps * max(1.0, float(np.max(np.abs(points))))
    z_span = float(np.ptp(np.asarray(cell_centroids)[:, 2]))
    pseudo_2d_faces = jnp.zeros(Nfaces, dtype=bool)
    limiter_volumes = cell_volumes

    # This block checks if the mesh is pseudo-2D and ensures that the mesh is suitable for pseudo-2D simulations.
    # Raises errors if unsuitable conditions are detected, such as non-coplanar cell centers or periodic translations that are not in the x-y plane.
    if PSEUDO_2D:
        if z_span > plane_tol:
            raise ValueError("PSEUDO_2D requires one extruded layer with coplanar x-y cell centres.")
        if np.any(np.abs(np.asarray(periodic_t)[:, 2]) > plane_tol):
            raise ValueError("PSEUDO_2D uses front/back auxiliary planes; periodic translations must lie in x-y.")
        pseudo_2d_faces = (~is_connected) & (jnp.abs(normals_oriented_unit[:, 2]) > 1.0 - 1e-12)
        cap_counts = np.bincount(np.asarray(owners)[np.asarray(pseudo_2d_faces)], minlength=Ncells)
        front = np.asarray(pseudo_2d_faces) & (np.asarray(normals_oriented_unit)[:, 2] < 0.0)
        back = np.asarray(pseudo_2d_faces) & (np.asarray(normals_oriented_unit)[:, 2] > 0.0)
        front_counts = np.bincount(np.asarray(owners)[front], minlength=Ncells)
        back_counts = np.bincount(np.asarray(owners)[back], minlength=Ncells)
        if not np.all((front_counts > 0) & (back_counts > 0)):
            raise ValueError("PSEUDO_2D requires front and back auxiliary cap surfaces for every cell.")
        if not PRESSURE_DRIVEN and Win != 0.0:
            raise ValueError("PSEUDO_2D requires Win=0.")
        # These are auxiliary planes in a planar problem, not extra no-slip walls.
        wall_faces = wall_faces & ~pseudo_2d_faces
        cylinder_faces = cylinder_faces & ~pseudo_2d_faces
        slip_faces = slip_faces & ~pseudo_2d_faces
        symmetry_faces = symmetry_faces | pseudo_2d_faces
        depth = float(np.ptp(np.asarray(points)[:, 2]))
        # Keep the existing Venkat formula with h=sqrt(in-plane cell area).
        # Its volume argument is h^3; physical finite-volume masses remain unchanged.
        limiter_volumes = (cell_volumes / depth) ** 1.5
    elif z_span <= plane_tol:
        raise ValueError("Cell centres have no z variation: set PSEUDO_2D=True for an x-y planar problem.")
    return (N_safe, Ncells, Nfaces, Sf, active_faces, cell_centroids, cell_face_sign, cell_faces, cell_records, cell_volumes, cylinder_faces,
            face_areas, face_centroids, face_covariance, face_entries, face_physical_ids, face_second_moment, i, inlet_faces, is_connected,
            is_internal, lid_faces, limiter_volumes, neighbours, normals_oriented_unit, outlet_faces, owners, periodic_R, periodic_faces,
            periodic_master, periodic_partner, periodic_shift if USE_PERIODIC_BCS else None, periodic_t, plane_tol, points, pseudo_2d_faces,
            slip_faces, symmetry_faces, topological_connected, wall_faces,)


def build_face_geometry(N_safe, Ncells, Sf, cell_centroids, cell_volumes, dt_pseudo, face_centroids, is_connected, jnp, neighbours, owners,
    periodic_R, periodic_faces, periodic_t, topological_connected):
    # ===========================================================================================================================================================

    # ===========================================================================================================================================================
    # ===========================================================================================================================================================
    # Face distances and interpolation weights
    # These distances are used by the gradients, diffusion fluxes and face interpolation.
    # ===========================================================================================================================================================
    xN = cell_centroids[N_safe]
    xN_periodic = jnp.einsum("fij,fj->fi", periodic_R, xN) + periodic_t
    xN = jnp.where(periodic_faces[:, None], xN_periodic, xN)
    d_owner = jnp.linalg.norm(face_centroids - cell_centroids[owners], axis=1)
    d_neigh = jnp.where(is_connected, jnp.linalg.norm(face_centroids - xN, axis=1), 1.0)
    interp_weight = d_neigh / (d_owner + d_neigh)
    d = jnp.where(is_connected[:, None], xN - cell_centroids[owners], face_centroids - cell_centroids[owners])
    d_dot_Sf = jnp.sum(d * Sf, axis=1)
    alpha = jnp.sum(Sf * Sf, axis=1) / (d_dot_Sf + 1e-30)
    k = Sf - alpha[:, None] * d
    weight = 1.0 / (jnp.linalg.norm(d, axis=1) + 1e-12)

    d_cell_pseudo = jnp.full_like(cell_volumes, dt_pseudo)
    d_face_pseudo = jnp.full_like(alpha, dt_pseudo)
    g_pseudo = dt_pseudo * alpha
    boundary_cells = jnp.unique(owners[~is_connected])
    interior_cells = jnp.ones(Ncells, dtype=bool).at[boundary_cells].set(False)

    is_connected = jnp.asarray(is_connected)
    owners = jnp.asarray(owners)
    neighbours = jnp.asarray(neighbours)
    cell_centroids = jnp.asarray(cell_centroids)
    face_centroids = jnp.asarray(face_centroids)
    cell_degree = jnp.zeros(Ncells, dtype=jnp.float64)
    cell_degree = cell_degree.at[owners].add(topological_connected.astype(jnp.float64))
    cell_degree = cell_degree.at[N_safe].add(topological_connected.astype(jnp.float64))
    cell_degree = jnp.maximum(cell_degree, 1.0)
    # ===========================================================================================================================================================
    return (alpha, cell_centroids, d, face_centroids, interp_weight, is_connected, k, neighbours, owners, weight, xN,)
