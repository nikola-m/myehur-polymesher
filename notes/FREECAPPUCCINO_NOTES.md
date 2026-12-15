# freeCappuccino output (detour)

`polymesher/freeCappuccino.py :: write_freecappuccino(mesh, casedir, patch_types)`
writes a `PolyMesh` in freeCappuccino's native `polyMesh` format
(github.com/nikola-m/freeCappuccino-dev), verified against
`src/mesh/geometry.f90 :: read_mesh_native`.

```python
from polymesher import write_freecappuccino
write_freecappuccino(mesh, "myCase", patch_types={
    "wall": "wall", "xmin": "inlet", "xmax": "outlet",
    "ymin": "symmetry", "ymax": "symmetry", "zmin": "symmetry", "zmax": "symmetry"})
# -> myCase/polyMesh/{points,faces,owner,neighbour,boundary,size}
```

## Format (differences from the OpenFOAM writer)
- **No `FoamFile` header, no `count( … )` wrapper** — every file is bare records,
  one per line.
- **1-based indices** (Fortran): face vertex ids, `owner`, `neighbour`. The boundary `startFace` is 0-based (see below).
- `points`    — `x y z`                       (numNodes rows)
- `faces`     — `nNodes v1 v2 … vN`           (numFaces rows, ids 1-based)
- `owner`     — one index                     (numFaces rows)
- `neighbour` — one index                     (numInnerFaces rows)
- `boundary`  — a `#` comment header line, then one row per patch:
  `name  type  nFaces  startFace`  (startFace 0-based: `iface = startFace + i`, so numInnerFaces for the first patch). The reader
  (`read_mesh_native`) reads exactly these four tokens — note it *does* expect a
  **type** column (wall/inlet/outlet/symmetry/pressure/…), not just
  name/nFaces/startFace. Default mapping here: `wall→wall`, everything else
  →`pressure`; override per patch via `patch_types`.
- `size`      — five integers, one per line, in this order:
  `numNodes, numCells, numInnerFaces, numBoundaryFaces, numFaces`. The native
  reader takes all counts from this file (the data files carry no counts).

Face ordering (internal first, upper-triangular `owner<neighbour`, boundary
grouped by patch) is shared with the OpenFOAM writer via
`openfoam.order_mesh_faces`, so both exports are consistent.

## Face size (`nomax`) and `mesh_format = 'myehurMesh'`
Stock freeCappuccino declared `integer, parameter :: nomax = 6` — a compile-time cap of **6 nodes per face**.
Polyhedral dual faces routinely exceed this (up to **20-24 nodes**). freeCappuccino now finds `nomax` by scanning the
first integer of every line of `polyMesh/faces`, so no recompilation is needed, and `mesh_format = 'myehurMesh'` in
`input.nml` selects the face geometry used by myehur (triangles around the vertex-average point of each face) instead of
the fan from the first node, which gives negative volumes and wrong cell centres for the non-planar faces of thin
wall-layer cells. The writer still returns `max_face_nodes` / `nomax_ok` and warns when a face has more than 6 nodes
(relevant for older solvers, which need `nomax` raised in `src/mesh/geometry.f90`).
