# Phase 1 — Geometry front-end (delivered)

## What it does
`polymesher/geometry.py` provides a unified loader for **STL** and **STEP** that
returns a `Surface` object with everything the downstream hybrid pipeline needs.

```python
from polymesher import load_surface
s = load_surface("part.step", size=0.12)   # or "model.stl"
s.stats()                                   # validation dict
s.dual_polygon(v)                           # (K,3) median-dual ring of vertex v
s.write_surface_vtk("surf.vtk")
s.write_feature_vtk("feat.vtk")             # feature edges as lines
s.write_dual_vtk("dual.vtk")                # dual polygons
```

`Surface` fields: `V, F, fnormals, face_area, vnormals, edges, edge_faces, EM`
(edge midpoints), `TC` (triangle centroids), `rings` (per-vertex ordered
median-dual polygon as ids into EM/TC), `feature_edges`, `feature_verts`,
`is_watertight`, `enclosed_volume`.

## Key design choices realised here
- **Median (barycentric) dual** built per vertex from incident edge-midpoints
  and triangle-centroids, ordered by walking the oriented triangle fan. Adjacent
  vertices share EM/TC nodes ⇒ the dual polygons **tile the surface
  conformally**. These polygons are the future **wall faces**; Phase 2 extrudes
  them inward.
- **Feature edges**: exact from CAD for STEP (gmsh 1-D mesh elements on model
  curves); dihedral-angle detection for STL. Feature verts flagged for the
  normal-splitting Phase 2 will need at convex/concave edges.
- **Orientation normalised** to outward (global enclosed-volume sign flip), so
  the OpenFOAM writer at Phase 5 can assume one convention. (Reminder logged in
  the module: gmsh's own cell/vertex ordering is *not* used — we build our own
  polyhedra — and the gmsh→OpenFOAM ordering difference is handled at Phase 5.)
- STL vertices are **welded** (STL stores unshared per-triangle vertices) so the
  triangulation is a proper manifold with shared edges.

## Validation (both test geometries)
STEP box(2×1×1) with a cylindrical through-hole (r=0.25) and an STL unit sphere:

| check | STEP | STL sphere |
|---|---|---|
| watertight | ✅ | ✅ |
| enclosed volume vs analytic | 1.8086 vs 1.8037 | 4.143 vs 4.189 |
| feature edges | 177 (box edges + hole rims) | 0 (smooth) |
| rings closed / vertices | 1054 / 1054 | 509 / 509 |
| **median-dual partition exactness** (max \|sub-area − area/3\| in-plane) | **1.3e-17** | **1.1e-17** |

The dual construction is exact to machine precision. `p1_features.png` shows the
extracted CAD edges tracing the box + both hole rims; `p1_dual.png` shows the
dual polygons tiling the sphere (each = one wall face).

## Interface handed to Phase 2 (boundary-layer extrusion)
- `s.V, s.vnormals` — march points inward along smoothed normals.
- `s.rings` + `s.EM/s.TC` — per-vertex dual polygon to extrude as the prism cap.
- `s.feature_verts` — where a single averaged normal is insufficient (Phase 2
  will split normals / cap layers).
- shared EM/TC ids across rings — guarantee conformal prism side faces.

## Environment (reproducible)
Python pkgs: `numpy scipy gmsh tetgen meshio numba` (`--break-system-packages`).
System libs for gmsh import: `libglu1-mesa libxft2 libxcursor1 libxinerama1
libxrender1 libfontconfig1 libxfixes3`.
