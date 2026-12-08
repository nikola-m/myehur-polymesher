# Upgrade Stage 2 — Multi-body per run (delivered)

`generate` now handles input surfaces containing several disconnected closed
bodies (e.g. an array of objects in one STL/STEP).

## How it works
- **Connected components** (`geometry._connected_components`, union-find on
  edges) label each vertex with its body; `Surface.n_components` /
  `Surface.components` expose them.
- **Prisms** already sweep per vertex along per-vertex normals, and edges never
  cross components, so the boundary-layer block builds correctly for all bodies
  at once — no change needed there beyond the markers.
- **Hole markers**: `_solid_interior_points` returns **one interior point per
  body** (a wall vertex nudged inward along `-normal`, verified inside via parity
  ray-casting against the whole surface, which correctly means "inside any
  body"). `build_core_tets` calls tetgen `add_hole` once per body, so every solid
  is excluded and the fluid is the box minus all bodies.
- Dual and assembly are body-agnostic (they act on the tet mesh / cap), so they
  needed no change; the cap→core-cell KD-tree weld already spans all bodies.

`cap` now carries `interior_points` (list) and `n_bodies`; `interior_point` is
kept as `interior_points[0]` for backward compatibility.

## Validation (two unit spheres, r=0.6, in one box)
- surface: 466 verts, 924 tris, **2 bodies** detected;
- 2 interior hole points, one inside each sphere;
- hybrid: **watertight** (closure 9e-17), 0 non-positive cells;
- `wall` patch = 466 faces = every surface vertex of both bodies;
- total volume = box − both bodies (52.27 of a 54 box);
- single-body regression intact (STEP part still reports 1 component);
- full `generate()` path works with the auto domain box.

`s2_multibody.png` (z=0) shows both spheres wrapped in prism layers inside the
shared polyhedral core.

## Limitations
- Bodies must be separate closed shells in the triangulation (welded but not
  touching). Overlapping/nested bodies are out of scope.
- Console now prints the body count in the geometry stage.
