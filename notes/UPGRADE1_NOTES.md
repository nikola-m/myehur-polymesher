# Upgrade Stage 1 — Prism-build acceleration (delivered)

The boundary-layer block build was the last pure-Python stage (~8 s). It now uses
the same accel pattern as the dual and assembly:

- **global array node indexing**: point index = `level * nNodes + node`, so the
  point array is just `X.reshape(-1, 3)` and inter-layer shared nodes fuse by
  construction — no per-point dict.
- **batched orientation**: all face area vectors are computed in one
  `batched_face_geometry` pass and flipped against per-face reference vectors,
  replacing the per-face Python area loop.

The construction is otherwise unchanged, so the block is bit-identical.

## Validation
| case | cells | closure | non-positive | cap non-manifold |
|---|---|---|---|---|
| sphere outward | 6 108 | 1.7e-17 | 0 | 0 |
| sphere inward | 6 108 | 1.7e-17 | 0 | 0 |
| STEP part outward | 10 152 | 1.1e-17 | 0 | 0 |

Prism stage in the full pipeline: **8.1 s → 1.3 s (~6×)**; the assembled hybrid is
unchanged (16 897 cells, watertight, same non-orthogonality 45.4° and
skewness 4.78 on the sphere case).

No API change.
