# polymesher test suite

```
pip install -r requirements.txt
pytest                      # from the repo root
```

Coarse geometries (sphere STL/STEP, box-with-hole STEP, two-sphere STL) are built
once per session with gmsh, so the whole suite runs in ~15-20 s.

Coverage:
- `test_geometry.py`  - STL/STEP loading, watertightness, CAD feature edges,
  connected components, exact median-dual partition of unity.
- `test_mesh_stages.py` - prism block watertight/positive + manifold cap; core
  100% cap conformity and exact volume; dual watertight and volume-equals-tet for
  median / circumcenter / circumcenter+smoothing; hybrid watertight, cap welded
  away, one wall face per surface vertex.
- `test_output.py`    - OpenFOAM ordering (owner<neighbour, upper-triangular,
  patch-grouped) and freeCappuccino native format (bare, 1-based, size file,
  boundary rows, nomax reporting).
- `test_features.py`  - check_mesh metrics; multi-body (two spheres); CAD snapping
  reduces wall-volume error; end-to-end generate() for external and internal flow.
- `test_openings.py`  - hollow solids / openings: bore detection, selectors, planar
  caps, wall-only prisms, flat un-inflated openings, patch area == opening area,
  tee with 3 openings, oblique openings, snap/circumcenter keep openings flat,
  thickness backoff, freeCappuccino patch types, CLI, closed flow unchanged.
- `test_accel.py`     - weld_points exact; batched face geometry == per-face
  reference; numba/gpu inside-surface == numpy reference; vectorised closure.
