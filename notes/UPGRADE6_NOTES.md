# Upgrade 6 - hollow solids and openings for internal flows

## Problem
For internal flow every boundary face was a wall and was inflated, including
inlets/outlets, and a hollow solid (e.g. a pipe in STEP) could not be meshed
inside its bore.

## What was added
- `polymesher/openings.py` (new): free boundary loops, planar fit, planar cap
  triangulation (gmsh, exact boundary vertices), selectors (plane/normal/box/tags/
  near/callable/list), STL smooth patches, sky-visibility ray casting (numba) that
  classifies the bore faces of a hollow solid.
- `geometry.py`: `Surface` carries per-face regions (`wall`/`open`) and groups;
  open fans in the vertex rings; STEP reader keeps CAD tags; `load_step_domain`,
  `assign_openings`, `load_surface(hollow=, openings=, fluid_faces=, ...)`.
- `prisms.py`: prisms built on the wall-only submesh. Rim vertices are swept within
  the opening plane (direction u/|u|^2, min cos 0.3); stack ends form quad bands on
  the plane (patch = opening name); the rest of the opening is re-triangulated from
  the swept rim and joined to the cap, so the core mesh and the bands tile the
  opening exactly. Thickness backoff also checks swept-rim validity.
- `core_tet.py`/`assemble.py`: tetgen boundary faces mapped to patch names via the
  cap's `tri_patch`; assemble welds only wall vertices (`n_wall_verts`).
- `snap.py`: snapping restricted to wall CAD faces; rim displacement projected into
  the opening plane. Circumcenter dual + smoothing keep openings flat.
- `orchestrator.py`, `cli.py`, `freeCappuccino.py`, `quality.py`: Config options
  `hollow, openings, fluid_faces, cavity_threshold, opening_size`; CLI `--hollow`,
  `--opening NAME=SPEC`, `--fluid-faces`, `--opening-size`; patch-type defaults
  (inlet*/outlet*), per-patch area in the report.

Normal convention for selectors: outward normal of the **fluid** domain.

## Tests / validation
`test/test_openings.py` (20 tests; whole suite 50 passed). Checks: bore detected
(sky visibility 0.16 vs 1.0), watertight and positive cells, opening patch area ==
opening region area to 1e-9, openings exactly in their plane, walls inflated and
openings not, tee with 3 openings, oblique plane, snap + circumcenter, STL, backoff.
freeCappuccino smoke run (example 07): converged in 224 SIMPLE iterations, centreline
w 1.998 (2.0), dp/dz -1.591 (-1.600).

## Limitations
Planar openings only; openings separated by wall; no annular/coaxial hollow caps
(each free loop is its own disk); STEP only for hollow solids; rim cells have higher
skewness with the median dual (max ~3.4 in the example, 0.44 with circumcenter +
smoothing).
