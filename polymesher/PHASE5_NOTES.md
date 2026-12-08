# Phase 5 — Hybrid assembly + OpenFOAM output (delivered)

## What it does
Stitches the prism block and the polyhedral core into one watertight `PolyMesh`
and writes it as an OpenFOAM `constant/polyMesh`.

```python
from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, write_openfoam)
s     = load_surface("part.step")
block, cap, meta = build_layer_block(s, n_layers=10, ratio=1.25, grow="outward")
core  = build_core_tets(cap, bbox=([-1,-1,-1],[3,2,2]), core_size=0.35)
dual  = build_dual(core)
mesh  = assemble_hybrid(block, cap, core, dual)
write_openfoam(mesh, "myCase")          # -> myCase/constant/polyMesh/*
```

## The weld is exact
The prism cap face for wall-vertex v is the median-dual polygon of the swept cap
at v; its corners are the swept-edge midpoints `0.5*(Xv[a]+Xv[b])` and swept-tri
centroids `mean(Xv[tri])`.  The core's cap boundary for the same vertex is built
from the **identical** points.  So the two are the same polygon: we drop the
core's cap sub-quads, keep the single prism-cap polygon, and relabel it internal
with the prism cell as owner and the matching core cell (found by a KD-tree from
`cap['nodes']` to the tet nodes) as neighbour.  Shared interface points are bit-
identical, so a coordinate-keyed merge fuses the two meshes with **no
T-junctions** — one prism cap face ↔ one core cell.

Welded faces are re-oriented owner→neighbour from cell centroids; closure then
confirms the weld sign is right.

## OpenFOAM conventions (the gmsh→OpenFOAM ordering issue)
Because we build our own polyhedra and never emit gmsh volume cells, ordering is
imposed here in `write_openfoam`: internal faces are oriented owner→neighbour
with **owner < neighbour**, sorted in upper-triangular order (by owner then
neighbour); boundary faces follow, grouped contiguously by patch.  `wall` is
written as a `wall` patch, the box sides as `patch`.  All five files (points,
faces, owner, neighbour, boundary) are produced.

## The bug worth recording
The vertex-centroid hole marker put the tetgen hole in the wrong place for the
through-hole part — the centroid fell in the empty tunnel, so tetgen excluded the
box side and meshed only inside the cap (boundary came back all `cap`, no box).
Fix: `_solid_interior_point` nudges a wall vertex inward along `-normal`, which
lands in the solid for outer and hole walls alike, and is verified with an
inside-surface test.  (Single-body assumption; multi-body would need one marker
per body — noted for later.)

## Validation
| case | cells | faces | max closure | nonpos | patches |
|---|---|---|---|---|---|
| sphere ext | 7 888 | 41 809 | ~7e-17 | 0 | wall + 6 box sides |
| sphere int | 4 750 | — | 2.8e-17 | 0 | wall only |
| STEP part ext | 8 050 | ~40 k | 6.1e-17 | 0 | wall + 6 box sides |

- watertight (closure ≈ machine zero) and all-positive volumes in every case;
- the `cap` patch is fully consumed by the weld (0 remaining);
- OpenFOAM output parsed back: `len(owner)=nFaces`, `len(neighbour)=nInternal`,
  every internal face `owner<neighbour`, faces in upper-triangular order,
  boundary grouped by patch with correct `startFace`.

`p5_hybrid.png` shows the assembled mesh at z=0 with a weld zoom; the layers pass
into the polyhedra with no hanging nodes.  `hybrid_sphere.vtu` opens in ParaView.

## Interface handed to Phase 6 (orchestrator + docs)
- `assemble_hybrid` + `write_openfoam` are the end of the geometry→mesh path.
- Phase 6 wraps load → prisms → core → dual → assemble → write into a single
  `polymesher.generate(...)` entry point with a config (sizes, layers, bbox,
  patch names/types), console reporting, and the validation checks above run
  automatically as a built-in `checkMesh`-style report.
