# Phase 4 — Polyhedral dual + boundary clipping (delivered)

## What it does
`polymesher/dual.py :: build_dual(core)` turns the tetrahedral core into a
**polyhedral (median / barycentric) dual**: one polyhedral cell per Delaunay
vertex, one internal face per interior Delaunay edge, and a clipped boundary.

```python
from polymesher import build_core_tets, build_dual
core = build_core_tets(cap, bbox=(...), core_size=0.32)
dual = build_dual(core)          # a PolyMesh
dual.write_vtu("core_dual.vtu")
```

## Construction
Dual nodes are tet centroids `G[t]`, face centroids `C[f]`, and edge midpoints
`M[e]`.

- **Interior face** for edge (a,b): walk the ring of tets around the edge and
  emit the polygon `[C(f0), G(t0), C(f1), G(t1), …]`. Boundary edges (open fan)
  are closed through the edge midpoint `M(a,b)`.
- **Boundary face**: the exact median-dual sub-quads `[v, M(v,x), C(f), M(v,y)]`,
  one per boundary triangle per vertex, tagged with the face's patch
  (`cap`, `xmin`…`zmax`).

### Why it is watertight
A face's **vector area** `A = ½ ∮ r×dr` depends only on its boundary curve. The
merged interior rim polygon has the same boundary as the union of the exact
per-tet sub-faces it replaces, so it carries the identical vector area. Each
cell's face-area vectors therefore sum to exactly the same value as the exact
sub-cell partition — zero. Interior cells close to ~1e-16 with no special
handling; boundary cells use the exact sub-quads, so they close exactly too.

A strong global corollary: the dual tiles the *same* region as the tets, so
**Σ dual-cell volume = Σ tet volume** to machine precision.

## The bug worth recording
The first cut fanned the boundary faces into merged per-vertex rings via a
surface walk. It failed (≈800 open cells) because the boundary triangles pulled
from the tets are **not consistently oriented**, so the walk scrambled. Two
lessons landed: (1) orient boundary faces outward via their owning tet (done in
`core_tet._boundary_faces`), and (2) for the dual boundary, the exact sub-quads
are watertight *by construction* and need no walk — so that is what ships.
Interior/boundary closure was isolated by splitting the closure report per
vertex group, which pointed straight at the boundary.

## Validation
| case | cells | Σ dual vol | Σ tet vol | max closure | nonpos |
|---|---|---|---|---|---|
| sphere ext | 2 299 | 58.938493 | 58.938493 | 6.9e-17 | 0 |
| sphere int | 685 | 3.34248 | 3.34248 | 2.9e-17 | 0 |
| STEP part ext | 1 116 | 2.35077 | 2.35077 | 2.8e-17 | 0 |

`p4_dual_slice.png` (z=0) shows the blue prism shell meeting the green
polyhedral core; `dual_sphere.vtu` opens in ParaView (VTK_POLYHEDRON).

## Interface handed to Phase 5 (hybrid assembly)
- `dual` is a `PolyMesh` with patches `internal`, `cap`, and the box sides.
- The `cap` boundary is currently the exact sub-quads (3 per cap triangle per
  vertex). Each cap **vertex**'s sub-quads union to exactly that vertex's median-
  dual polygon — which is exactly the Phase-2 prism cap face. Phase 5 will
  **merge the cap sub-quads per vertex** into that single polygon and weld it to
  the matching prism cap, turning `cap` into internal faces and leaving the box
  sides as the outer patches. Because both sides are the same median-dual
  polygon, the weld is conformal (1 poly face ↔ 1 prism cap) with no T-junctions.
