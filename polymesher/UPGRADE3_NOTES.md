# Upgrade Stage 3 — Circumcenter dual + optional smoothing (delivered)

`build_dual` and `generate` now take `dual_type="median"|"circumcenter"` and
`smooth_iters=N`.

## Design (why it stays safe)
The median-dual **topology is unchanged** — same faces, same boundary sub-quads —
so the cap median-dual, and therefore the prism weld, is untouched. Only interior
node *positions* move:

- `circumcenter`: interior tet nodes `G[t]` → tet circumcenters, interior face
  nodes `C[f]` → triangle circumcenters. **Boundary** face centroids and edge
  midpoints stay put, preserving conformity.
- Moving shared nodes preserves per-cell **closure exactly** (a cell's face-area
  vectors still sum over a closed surface); only *positivity* can break, so:
  1. a barycentric **in-simplex guard** reverts any circumcenter that falls
     outside its tet/triangle to the centroid;
  2. a **negative-cell sweep** then reverts the circumcenters of any tets/faces
     touching a non-positive cell, repeating until all volumes are positive.
- `smooth_iters`: damped Laplacian relaxation of **interior** nodes only
  (boundary frozen), each pass rejected if it introduces a non-positive cell or
  breaks closure.

## Measured quality (non-orthogonality, degrees)
| case | dual | nonorth max | nonorth mean | watertight | nonpos |
|---|---|---|---|---|---|
| sphere ext | median | 49.7 | 10.4 | yes | 0 |
| sphere ext | circumcenter (no smooth) | **174.6** | 8.9 | yes | 0 |
| sphere ext | circumcenter + smooth×10 | **46.0** | **8.3** | yes | 0 |
| STEP part | median | 55.2 | 18.1 | yes | 0 |
| STEP part | circumcenter + smooth×12 | 51.2 | 15.6 | yes | 0 |
| sphere int | circumcenter + smooth×10 | 40.6 | **4.1** | yes | 0 |

Total dual volume stays equal to the tet volume in every mode (boundary
unchanged), and all cases remain watertight (closure ~1e-16) with zero
non-positive cells.

## Guidance
**Raw circumcenter is not recommended on its own**: tetgen tets are frequently
not well-centred, so many circumcenters fall outside their tets (≈70% fall back
to centroid here) and the few remaining can produce faces with >90° non-
orthogonality (the 174.6° above). **Pair it with smoothing** — a handful of
passes removes those pathological faces and yields the best orthogonality (lower
max *and* mean than median). `smooth_iters` also modestly helps the median dual.
Skewness is dominated by boundary-adjacent faces (frozen for conformity) and is
addressed separately by CAD-surface snapping in Stage 4.

The console reports the dual type, the number of centroid fallbacks, and the
smoothing passes; `dual._dual_type` / `dual._circ_fallback` are also exposed.
