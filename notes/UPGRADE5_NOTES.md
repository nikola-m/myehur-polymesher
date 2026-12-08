# Upgrade Stage 5 — requirements.txt + test suite (delivered)

## requirements.txt
Pins the runtime deps (`numpy`, `scipy`, `gmsh`, `tetgen`, `meshio`, `numba`) plus
`pytest`, with the optional `cupy` GPU wheel noted as a comment.

```
pip install -r requirements.txt
pytest
```

## test/ suite (25 tests, ~16 s)
Coarse geometries (sphere STL/STEP, box-with-hole STEP, two-sphere STL) are built
once per session with gmsh (`conftest.py`), so the suite is fast. A `conftest`
path insertion lets the tests import `polymesher` from the repo root without
installation.

- **test_geometry** — STL/STEP loading, watertightness, CAD feature edges,
  connected components, and the exact median-dual partition of unity (the
  in-plane per-triangle 1/3 split; note `dual_area` is the non-planar polygon
  area and differs slightly on curved meshes — a subtlety the test documents).
- **test_mesh_stages** — prism block watertight/positive with a manifold cap;
  core 100 % cap conformity and exact fill volume; dual watertight with
  `Σvol_dual == Σvol_tet` for median, circumcenter, and circumcenter+smoothing;
  hybrid watertight with the cap welded away and one wall face per surface vertex.
- **test_output** — OpenFOAM ordering (owner < neighbour, upper-triangular,
  patch-grouped) and freeCappuccino native format (bare, 1-based, `size` file,
  `name type nFaces startFace` rows, `nomax` reporting).
- **test_features** — check_mesh metrics; multi-body (two spheres → 2 markers,
  watertight, wall = all verts); CAD snapping reduces wall-volume error;
  end-to-end `generate()` for external and internal flow, writing all formats.
- **test_accel** — `weld_points` exact remap; `batched_face_geometry` == per-face
  reference (≤1e-12); numba and gpu(→cpu-fallback) `inside_surface` == numpy
  reference bit-for-bit; vectorised closure equals the boundary divergence.

`pytest.ini` sets `testpaths=test` and silences the harmless meshio STL overflow
warning; the freeCappuccino `nomax` warning is intentionally left visible.

## Result
`25 passed in ~16 s`. Every core invariant of the pipeline — watertightness,
volume exactness, cap conformity, output-format conventions, and
accelerator/reference agreement — is now guarded by an automated test, including
the Stage 2-4 features (multi-body, circumcenter+smoothing, snapping).
