# Phase 2 — Boundary-layer extrusion (delivered)

## What it does
`polymesher/prisms.py` grows body-fitted boundary layers by extruding the wall's
**median-dual polygonal surface** (from Phase 1) through a geometrically graded
stack of layers, producing conformal prismatic polyhedra.

```python
from polymesher import load_surface, build_layer_block
s = load_surface("model.stl")
block, cap, meta = build_layer_block(
        s, n_layers=14, ratio=1.25,
        total_thickness=None,     # auto (0.4 x median edge) unless given
        first_layer=None,         # or pin the first layer height directly
        grow="outward",           # external flow; "inward" for internal
        smooth_passes=5)
```

Returns a `PolyMesh` block, a watertight triangulated `cap` surface (the inner
boundary for the tet core), and a `meta` dict.

## Design
- The wall is the dual polygonal surface: nodes are edge-midpoints (EM) and
  triangle-centroids (TC); each wall polygon is one input vertex's dual cell.
- Each node gets an outward march normal (average of adjacent vertex normals),
  **Laplacian-smoothed** a few passes to reduce convergence in concavities.
- Cell `(v, l)` = vertex `v`, layer `l`. Faces: top/bottom **caps** (the dual
  polygon at levels `l`, `l+1`) and one **side hexagon per incident edge**
  (`TC(t1)-EM(e)-TC(t2)` swept across the layer). Because adjacent stacks share
  EM/TC nodes, side faces match exactly — **conformal, no hanging nodes**.
- `l=0` cap → `wall` patch; `l=N` cap → `cap` patch (interface to the core).
- Faces are oriented owner→neighbour at construction, so closure is exact.

## Robustness
Total thickness is auto-scaled down (0.6× steps) until every cell has positive
volume **and** the block is watertight (`max |Σ area| < 1e-9`). A folded front in
a tight concavity is caught by the negative-volume/closure test and backed off —
the block is always valid, growing thinner where geometry is tight.

## Grading
`d_i = h1 (r^i − 1)/(r − 1)`, with `h1` derived from the requested total
thickness (or pinned directly). Verified geometric to 1e-6; supports the 10–20
layers you need.

## Validation
| case | cells | closure | min vol | inverted | notes |
|---|---|---|---|---|---|
| sphere, outward, 12L | 6108 | 1.8e-17 | 1.3e-5 | 0 | scale 1.0 |
| sphere, **inward, T=0.9 (aggressive)** | 6108 | 1.3e-17 | 1.0e-4 | 0 | **guard backed off 1.0→0.6** |
| STEP part, outward, 10L | 10540 | 7.4e-18 | 5.3e-6 | 0 | scale 1.0 |

`p2_slice.png` (z=0 through the sphere block) shows the graded layers thin at the
wall and expanding outward, with conformal radial side faces. Cap surface for the
sphere: 3044 nodes / 6084 tris, **0 non-manifold edges** — watertight, ready for
tetgen.

## Interface handed to Phase 3 (tet core)
- `cap["nodes"], cap["tris"]` — watertight triangulated inner boundary; the tet
  core is generated between this cap and the domain box.
- `cap["grow"], cap["sign"]` — which side the fluid core is on.
- `block` (`PolyMesh`) with `wall` and `cap` patches — the `cap` faces become
  internal once stitched to the core at Phase 5 (one cap polygon per wall vertex,
  matching the core's boundary dual cell for the same vertex → conformal).
