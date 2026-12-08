# Phase 6 — Orchestrator + docs (delivered)

## What it does
Wraps the whole pipeline behind one call and adds an automatic checkMesh-style
report and user documentation.

- `orchestrator.py :: generate(geometry, **kwargs)` runs
  load → prisms → core → dual → assemble → quality → write, with staged console
  output and timings, auto domain box (`center ± domain_margin·half_extent`),
  region inferred from `grow`, and multi-format output.
- `Config` dataclass holds every knob (see README table); `generate` also accepts
  the same options as keyword overrides.
- `quality.py :: check_mesh(mesh)` / `format_report(rep)` compute counts,
  volumes, non-positive cells, max openness (watertightness), face
  non-orthogonality and skewness.
- `README.md` documents install, quickstart, pipeline, config, outputs, quality,
  validation, and limitations; `examples/quickstart.py` is a runnable end-to-end
  script.

## Example run (sphere, external)
```
[1/5] geometry: 509 verts, 1014 tris, watertight, 0 feature edges
[2/5] prisms: 12 layers, ratio 1.2, outward -> 6108 cells
[3/5] core: external, core_size=0.3 -> 55884 tets
[4/5] polyhedral dual -> 10789 cells
[5/5] assembled hybrid -> 16897 cells
  max openness 4.5e-17 [OK]  non-orthogonality max 45.4 deg  skewness max 4.8
  -> WATERTIGHT
  wrote OpenFOAM + freeCappuccino + VTU
```

## Observations that matter for Phase 7
- **Correctness is solid**: every generated mesh is watertight (~1e-16) with no
  non-positive cells across sphere (ext/int) and the through-hole part.
- **Skewness** can reach ~4–5 near box corners / the cap with the centroid dual.
  It doesn't affect watertightness but is worth improving; the roadmap item is a
  circumcenter-dual option plus a light Laplacian smoothing pass.
- **Performance** is the real target: the dual (~27 s) and assembly (~37 s) for
  ~17 k cells are pure-Python loops (ring walks, per-face point dedup,
  centroid accumulation). These are the exact kernels Phase 7 accelerates with
  numba (connectivity/among-tets walks) and an optional cupy/warp backend for the
  geometric kernels. Interfaces (`build_dual`, `assemble_hybrid`, `check_mesh`)
  stay unchanged; Phase 7 swaps in fast implementations behind them.

## Interface handed to Phase 7 (acceleration)
`generate` is the stable public API. Phase 7 will:
1. numba-jit the dual's edge-ring construction and the assembly point-merge;
2. vectorise `check_mesh` (non-orth/skew) over faces;
3. add an optional GPU backend for surface normals, wall distance, and seeding;
selected by a `backend=("python"|"numba"|"gpu")` switch, with the Python path
kept as the reference oracle for correctness tests.
