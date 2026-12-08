# Phase 7 — Acceleration (delivered, final phase)

## Approach
Correctness was locked in Phases 1–6, so acceleration is a drop-in swap: every
fast kernel returns exactly what the Python reference produced (verified below),
and the Python path stays as the oracle. `accel.py` holds the kernels; a
`backend` switch selects the implementation for the one geometric hot kernel.

## What was accelerated
- **Batched face geometry** (`accel.batched_face_geometry`): area vector +
  centroid for *all* faces in one vectorised pass, replacing the per-face Python
  loop used by every closure/volume/quality check. Wired into
  `PolyMesh.cell_volumes_and_closure` and `quality.check_mesh`.
- **Point welding** (`accel.weld_points`): coordinate dedup via rounding +
  `np.unique`, replacing the per-point dict in assembly.
- **Dual** (`build_dual`): global array node indexing (`[G|C|M|V]`) instead of a
  per-point dict, and a single batched face-orientation pass instead of a
  per-face area loop. The ring walk stays (it is the reference topology).
- **Assembly** (`assemble_hybrid`): one vectorised weld of all face vertices, and
  batched centroid/orientation.
- **check_mesh**: non-orthogonality and skewness computed vectorised over faces.
- **Inside-surface kernel** (`accel.inside_surface`, used for core seeding) in
  three interchangeable backends — `numpy` reference, **`numba`** jitted, and
  `gpu` (cupy) — selected by `backend=` on `generate` (`auto` picks numba).

## Measured speedups (identical output)
| kernel / stage | before | after | note |
|---|---|---|---|
| face geometry (15 k faces) | 5.08 s | 0.26 s | **19.7×**, Δ ≤ 1e-15 |
| inside-surface (30 k×1014) | 4.74 s (ref) | 0.31 s | **numba 15×**, exact match |
| dual (sphere, 55 k tets) | ~27 s | ~9 s | 3× |
| assembly (sphere) | ~37 s | ~2 s | ~15× |
| check_mesh | ~6 s | 0.18 s | ~30× |
| **full pipeline, sphere (16.9 k cells)** | **~180 s** | **~26 s** | **6.8×** |
| **full pipeline, STEP part (11.4 k cells)** | **~106 s** | **~21 s** | **5×** |

Every accelerated run reproduces the reference mesh exactly: watertight
(closure ~1e-16), zero non-positive cells, dual volume = tet volume to machine
precision, and identical non-orthogonality/skewness.

## Correctness cross-checks
- `batched_face_geometry` vs per-face reference: max |Δarea| 5.5e-17,
  |Δcentroid| 1.3e-15.
- `weld_points`: exact remap (`P[inv] == coords`).
- `inside_surface`: `numpy == numba == python-reference` bit-for-bit; `gpu` falls
  back to the reference here and matches.
- dual + assembly volumes unchanged; all test cases still watertight.

## GPU status (honest)
The GPU path (`cupy`, tiled point×triangle) is code-complete and selected by
`backend="gpu"`, with a transparent fallback to the reference when no CUDA
device is present. **This sandbox has no CUDA**, so the GPU path is exercised
only through its fallback; the numba path is the fast tested backend. The same
`xp()` module-swap pattern is where a warp/cupy surface-distance/snap kernel
would slot in.

## Still open (not blocking)
- **Prism block build** (~8 s) is now the largest single stage; it still uses the
  per-point/emit Python path and would benefit from the same array-indexing
  treatment — the next obvious accel target.
- Skewness improvement (circumcenter-dual option + Laplacian smoothing) and
  CAD-surface snapping remain quality roadmap items, independent of speed.

## Public API unchanged
`generate(..., backend="auto")` is the only new surface; all Phase-6 signatures
are intact, so existing scripts keep working and just run faster.
