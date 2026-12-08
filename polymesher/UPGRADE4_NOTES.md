# Upgrade Stage 4 — CAD-surface snapping (delivered)

`build_layer_block(..., snap=True)` / `generate(..., snap=True)` projects the wall
dual-polygon corners onto the true source surface, so the wall represents the
geometry faithfully instead of a shrunken facetisation.

## How it works (`snap.py`)
- The wall corners are edge midpoints and triangle centroids of the surface
  triangulation; on a curved surface they sit inside the true geometry (chord vs
  arc). `snap_surface` projects them back:
  - **STEP / CAD**: gmsh `getClosestPoint` over the model surfaces (nearest
    surface wins) — the true BRep projection.
  - **STL**: closest point on the triangle soup (the STL *is* the surface, so
    this is essentially a clamp/no-op — there is no smooth surface to recover).
- The displacement is **tapered linearly to zero by the cap**, so level 0 gets
  the full snap and the cap (level N) is untouched — the core interface and the
  prism weld are unaffected.
- Because the linear taper spreads the wall move over N layers, each layer only
  thins by `|disp|/N`; the per-node displacement is clamped to `0.9 · N ·
  first-layer-thickness` and a damping loop halves it if any cell still inverts.

## Validation (STEP sphere, r=1)
| | wall-enclosed volume | error | non-positive |
|---|---|---|---|
| no snap | 4.1223 | 1.59 % | 0 |
| **snap** | **4.1659** | **0.55 %** | 0 |

- wall fidelity error cut by ~65 %; max corner displacement 0.011, mean 0.0034
  (matching the chord sagitta ≈ h²/8R);
- watertight (closure ~1e-17), all-positive throughout;
- **non-orthogonality unchanged** by snapping (max 87.5° / mean 9.1 identical with
  and without — the 87.5° is a coarse-core face, not from snapping);
- near-wall **skewness rises modestly** (5.7 → 7.5) as the wall moves while inner
  layers move less — the fidelity/quality trade-off;
- composes with circumcenter+smoothing and multi-body; full `generate()` runs
  end-to-end watertight.

## Notes
- Snapping is **off by default** and most useful for STEP/CAD with curved faces
  (cylinders, spheres, fillets). For STL there is no smooth surface to snap to.
- A max-displacement clamp prevents a snap from crossing a thin section onto the
  wrong face or inverting the first layer.
- `meta["snap"]` reports `applied`, `max_disp`, `mean_disp`; the console prints
  the max displacement.
