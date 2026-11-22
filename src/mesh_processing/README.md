# Mesh processing

`build_mesh` reads the mesh and constructs cell geometry, face geometry, connectivity and boundary masks.

## Supported elements

- Volume cells: linear tetrahedra, wedges, pyramids and hexahedra.
- Boundary faces: triangles, quads and polygons.
- General polyhedral volumes and higher-order elements are rejected.
- Pseudo-2D requires a single extruded layer of volume cells.

## Coordinates and boundary tags

If `MESH_IS_NONDIMENSIONAL=False`, coordinates are divided by `REFERENCE_LENGTH` before processing.

Physical tags identify inlet, outlet, wall, cylinder, slip, symmetry and lid faces. Unclassified boundary faces raise an error.

## Face splitting and connectivity

Faces are matched by sorted vertex IDs. The first adjacent cell is the owner; the second is the neighbour. Boundary faces have neighbour `-1`.

Planar quads remain intact unless they must match two existing triangles at a mixed-element interface. Warped quads are split using a deterministic diagonal. Splits are cached so adjacent cells use identical faces.

`cell_faces` stores each cell's face indices. `cell_face_sign` is positive for the owner and negative for the neighbour.

## Geometry

| Quantity | Calculation |
|---|---|
| Face area vector `Sf` | Fan-triangulate the face and sum `0.5 * cross(a-reference, b-reference)` |
| Face area | `norm(Sf)` |
| Unit normal | `Sf / norm(Sf)` |
| Face centroid | Projected-area-weighted average of triangle centroids |
| Face covariance | Exact triangle second moments about the face centroid, combined using projected-area weights |
| Cell volume | Sum tetrahedral volumes `abs(dot(xf-xref, cross(a-xref, b-xref))) / 6` |
| Cell centroid | Volume-weighted average of tetrahedral centroids `(xref+xf+a+b)/4` |

Here `xref` is the cell's vertex-average reference, `xf` is the face reference used for the tetrahedral decomposition, and `a`, `b` are consecutive face vertices.

Area vectors point from owner to neighbour internally and out of the owner at boundaries. Symmetric face second moments are also stored in six-component form, with doubled mixed components.

## Geometry checks

Reject nonpositive cell volumes and degenerate face area vectors. Check each cell's closed surface and surface/volume identity:

```text
sum(Sf_outward) = 0
sum(outer(face_centroid-cell_centroid, Sf_outward)) = cell_volume * I
```

The tolerances account for floating-point precision and geometry size.

## Periodic faces

Match face centroids and vertices under the configured translation and check opposite area vectors. Only translational periodicity is supported. One representative of each pair contributes to cell sums; the partner face is retained in the face data.

## Pseudo-2D

Require coplanar x-y cell centres and front/back auxiliary surfaces for every cell. These caps are assigned symmetry rather than no-slip treatment. Cell volumes retain their extrusion depth.

The limiter geometry uses `limiter_volumes = (cell_volume/depth)**1.5`, corresponding to an in-plane length scale equal to the square root of cell area.

