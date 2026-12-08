# Phase 3 — Core tetrahedralisation (delivered)

## What it does
`polymesher/core_tet.py` fills the fluid core beyond the boundary-layer cap with
quality tetrahedra (tetgen), conforming exactly to the cap.

```python
from polymesher import build_layer_block, build_core_tets
block, cap, meta = build_layer_block(surface, grow="outward")
core = build_core_tets(cap, bbox=([-2,-2,-2],[2,2,2]),
                       region="external",     # inferred from cap if omitted
                       core_size=0.22,        # target interior edge length
                       minratio=1.3)
# core: nodes, tets, tet_volumes, boundary_faces, boundary_patch, patch_counts
```

- **external** (cap grown outward): PLC = domain box + cap, with a hole marker
  inside the cap; tetgen meshes the region between them.
- **internal** (cap grown inward): PLC = cap alone; tetgen meshes its interior.

Boundary triangular faces are classified into `cap` and the six box sides
(`xmin`…`zmax`) by geometry.

## The key decision: `-Y` + interior seeding
The core must stay **conformal to the cap** so Phase 5 can stitch prisms to
core. tetgen's `-Y` (nobisect) preserves the cap triangulation exactly — but it
also blocks tetgen's volume refinement (`-a`), which otherwise inserts Steiner
points *on the cap* (measured: 250–800 cap splits) and destroys conformity.

Resolution: keep `-Y`, and control interior resolution by **seeding fluid-side
interior points** at ~`core_size` spacing (inside/outside decided by a vectorised
ray-cast, points hugging the cap dropped to avoid slivers). tetgen connects the
seeds with no Steiner points on the boundary, so the cap survives intact.

## Validation
Sphere (external), sphere (internal), STEP part (external):

| case | core_size | tets | cap conformity | neg tets | volume error |
|---|---|---|---|---|---|
| sphere ext | none | 1 166 | 1014/1014 | 0 | 0 |
| sphere ext | 0.35 | 18 774 | 1014/1014 | 0 | 1.2e-16 |
| sphere ext | 0.20 | 72 435 | 1014/1014 | 0 | 0 |
| sphere int | 0.25 | 2 770 | 1014/1014 | 0 | — |
| STEP part ext | 0.25 | ~55 k | 2108/2108 | 0 | — |

- **cap conformity = 100%**: every cap triangle appears as a boundary `cap`
  face of the tet mesh (KD-tree matched), for all core sizes.
- **exact volumes**: Σ tet volume = box − cap-enclosed (external) or
  cap-enclosed (internal) to machine precision.
- **no inverted tets** (orientation normalised on output).

`p3_hybrid_slice.png` (z=0) shows the blue prism shell and the grey conformal tet
core filling the box.

## Interface handed to Phase 4 (polyhedral dual)
- `core["nodes"], core["tets"]` — the Delaunay tetrahedralisation to dualise.
- `core["boundary_faces"], core["boundary_patch"]` — which boundary faces are
  `cap` (→ become internal after stitching to prisms) vs box sides (→ outer
  patches). Phase 4 clips the boundary dual cells against these.
- Because the cap = swept primal triangulation and tetgen preserved it, the
  median dual of the core restricted to the cap reproduces the prism cap
  polygons one-for-one — the conformal hand-off Phase 5 relies on.
