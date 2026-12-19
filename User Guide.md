# polymesher — User Guide

A practical, example-driven guide to generating hybrid polyhedral CFD meshes with
polymesher. If you just want to see it run, jump to [Quick start](#quick-start);
if you want to understand and tune it, read on.

---

## Contents
1. [What polymesher does](#1-what-polymesher-does)
2. [Install](#2-install)
3. [Quick start](#3-quick-start)
4. [Core concepts](#4-core-concepts)
5. [Input geometry](#5-input-geometry)
6. [External vs internal flow](#6-external-vs-internal-flow) (6a: [openings / inlet-outlet](#6a-internal-flow-with-open-boundaries-inlet--outlet))
7. [Boundary layers](#7-boundary-layers)
8. [The far-field box (external)](#8-the-far-field-box-external)
9. [Core cell size](#9-core-cell-size)
10. [Dual type and smoothing](#10-dual-type-and-smoothing)
11. [CAD-surface snapping](#11-cad-surface-snapping)
12. [Multiple bodies](#12-multiple-bodies)
13. [Output formats and patches](#13-output-formats-and-patches)
14. [Reading the quality report](#14-reading-the-quality-report)
15. [Acceleration](#15-acceleration)
16. [Driving the pipeline stage by stage](#16-driving-the-pipeline-stage-by-stage)
17. [Recipes](#17-recipes)
18. [Troubleshooting](#18-troubleshooting)
19. [Full configuration reference](#19-full-configuration-reference)
20. [Limitations](#20-limitations)

---

## 1. What polymesher does

polymesher turns a **closed surface** (STL or STEP) into a **watertight hybrid
volume mesh**: a shell of graded **boundary-layer prisms** on the walls, and a
**median-dual polyhedral core** filling the rest of the domain, welded into one
conformal mesh and written for **OpenFOAM** or **freeCappuccino**. It is a
scriptable, dependency-light alternative to `snappyHexMesh` for both external and
internal flow.

Everything is validated numerically at every step: meshes are watertight to
~1e-16 with all-positive cell volumes, and the polyhedral core's total volume
equals the tetrahedral volume it was built from, to machine precision.

## 2. Install

```bash
pip install -r requirements.txt      # numpy scipy gmsh tetgen meshio numba pytest
```

No OpenFOAM installation is needed to *generate* a mesh. The optional GPU backend
needs a `cupy` wheel matching your CUDA. Run the test suite with `pytest`.

## 3. Quick start

```python
from polymesher import generate

mesh, report = generate(
    "part.step",
    n_layers=12, ratio=1.2, grow="outward",   # 12 graded layers, external flow
    core_size=0.3,                             # far-field cell size
    outdir="run1",
    formats=("openfoam", "vtu"),
)
print(report["watertight"], report["n_cells"], report["nonorth_max"])
```

`generate` runs the whole pipeline, prints a staged log and a checkMesh-style
report, and returns the `PolyMesh` plus a report dict. Every option below is a
keyword to `generate` (or a field of `Config`).

## 4. Core concepts

- **Boundary-layer prisms** resolve wall-normal gradients (10–20 graded layers) —
  what turbulence and wall-shear-stress modelling need.
- **Polyhedral core**: each interior cell has many neighbours, giving better
  gradient reconstruction than tetrahedra at far fewer cells than a hex split.
- **Conformal weld**: the prism caps and the core boundary are the *same*
  median-dual polygons, so one prism cap face meets exactly one core cell — no
  hanging nodes, no T-junctions.
- The pipeline is: `surface → prisms → tetrahedral core → polyhedral dual → weld
  → output`. You can call `generate` or drive the stages yourself (§16).

## 5. Input geometry

polymesher accepts a **watertight, outward-orientable** triangulated surface.

- **STL** (`load_stl` / `generate("part.stl")`): the triangulation *is* the
  geometry. Feature edges are found by dihedral angle. The STL is the surface, so
  CAD snapping (§11) has nothing smoother to snap to.
- **STEP** (`load_step` / `generate("part.step")`): gmsh reads the exact CAD via
  OpenCASCADE, meshes the faces, and extracts **exact CAD feature edges**. The
  BRep is available for snapping. Control faceting with `stl_size`:

```python
mesh, rep = generate("part.step", stl_size=0.12, ...)   # finer CAD faceting
```

Check a surface before meshing:

```python
from polymesher import load_surface
s = load_surface("part.step", size=0.12)
print(s.is_watertight, s.n_components, len(s.feature_edges))
```

If `is_watertight` is `False`, repair the surface first (e.g. in meshlab / gmsh);
polymesher needs a closed shell.

## 6. External vs internal flow

The single switch is `grow`:

- `grow="outward"` — **external flow**. Prisms grow *away* from the body into the
  fluid; the core fills a far-field box minus the body. Region is `external`.
- `grow="inward"` — **internal flow**. Prisms line the wall growing *inward*; the
  core fills the interior. No box; the only boundary patch is `wall`.

```python
generate("duct.step", grow="inward", core_size=0.2, ...)     # flow inside a duct
```

With a plain closed surface every boundary face is a `wall` and is inflated. For
ducts and pipes with inlets/outlets use **openings** (next section): opening
patches are not inflated, only the walls are.

## 6a. Internal flow with open boundaries (inlet / outlet)

Declare which parts of the boundary are *openings*. They become named patches that
get **no inflation layers**; the prisms line the walls only and the cell faces on
an opening lie exactly in the opening plane.

```python
generate("hollow_cylinder.step",
         hollow=True,                                    # STEP of a hollow solid: mesh the bore
         openings={"inlet":  {"normal": (0, 0, -1)},      # selector, see below
                   "outlet": {"normal": (0, 0,  1)}},
         grow="inward", n_layers=6, first_layer=0.02, ratio=1.2,
         core_size=0.14, formats=("freecappuccino",), outdir="case")
```

- **Hollow objects (STEP).** With `hollow=True` the solid's faces are classified by
  *sky visibility* (rays cast from the face centroids; faces that see the outside
  are exterior, faces of the bore do not). Only the bore faces are kept as the
  fluid boundary; the open ends are closed by flat planar caps, one per free
  boundary loop, which become the openings. Override with `fluid_faces=[CAD tags]`,
  and tune with `cavity_threshold` (default 0.5).
- **Closed fluid surfaces.** Without `hollow`, `openings=` selects groups of
  faces of the closed surface (CAD faces of a STEP, smooth patches of an STL) and
  names them as openings. STL input needs the closed fluid surface; hollow solids
  need STEP.
- **Selectors** (all use the **outward normal of the fluid domain**):
  `{"plane": (point, normal)}`, `{"normal": (nx, ny, nz)}`,
  `{"box": (xmin, ymin, zmin, xmax, ymax, zmax)}`, `{"tags": [..]}`,
  `{"near": (x, y, z)}`, a callable `f(centroid, normal) -> bool`, or a list of
  selectors (OR). Faces left unclaimed by `openings` and not selected stay walls;
  free loops of a hollow solid not claimed are named `opening1, opening2, ...`.
- CLI: `polymesher duct.step --hollow --opening inlet=normal:0,0,-1 --opening outlet=normal:0,0,1 --grow inward`.
- Patch types for freeCappuccino: `wall`→wall, `inlet*`→inlet, `outlet*`→outlet,
  anything else→pressure (override with `patch_types`).
- Openings need `grow="inward"` (set automatically when openings are present).
  `opening_size` sets the triangle size on the opening faces (default `core_size`).
- Example: `examples/07_hollow_cylinder/` (meshes a hollow cylinder, runs
  freeCappuccino and compares with Hagen-Poiseuille).

## 7. Boundary layers

| option | meaning |
|---|---|
| `n_layers` | number of prism layers (typical 10–20) |
| `ratio` | geometric growth ratio between consecutive layers (e.g. 1.2) |
| `total_thickness` | total stack thickness (give this **or** `first_layer`) |
| `first_layer` | first-cell height (for y+ control) |
| `smooth_passes` | vertex-normal smoothing passes (default 5) |

Give **either** `total_thickness` **or** `first_layer`; the other is derived from
`ratio` and `n_layers`. If you give neither, a default proportional to the local
edge length is used.

```python
# target a first-cell height for a y+ requirement
generate("wing.step", n_layers=20, ratio=1.15, first_layer=2e-4, grow="outward", ...)
```

polymesher automatically **backs off** the layer thickness (scales it down) in
tight concavities until every prism cell is positive-volume and the block is
watertight; the applied scale is reported in `meta["thickness_scale"]`.

## 8. The far-field box (external)

For external flow you either give an explicit box or let it be sized
automatically:

```python
# automatic: box = center +/- domain_margin * body_half_extent
generate("car.stl", grow="outward", domain_margin=6.0, core_size=0.5, ...)

# explicit box
generate("car.stl", grow="outward",
         bbox=([-10, -5, 0], [30, 5, 8]), core_size=0.5, ...)
```

`box_size` controls the triangle size on the box faces (defaults to `core_size`).
The six box sides become patches `xmin, xmax, ymin, ymax, zmin, zmax`.

## 9. Core cell size

`core_size` sets the interior polyhedral cell size. Internally the core is
tetrahedralised with the cap preserved exactly (tetgen `-Y`) and the interior
resolution is set by **seeding points** at `core_size` spacing (tetgen's own
volume refinement would split the cap and break conformity).

```python
generate("part.step", core_size=0.15, ...)   # finer core -> more cells
```

`minratio` (default 1.3) is tetgen's radius-edge quality bound; lower is
higher-quality but more tets.

## 10. Dual type and smoothing

```python
generate("sphere.step",
         dual_type="circumcenter",   # "median" (default) or "circumcenter"
         smooth_iters=10, ...)       # Laplacian passes on interior dual nodes
```

- **`median`** (default): robust; interior dual vertices are tet centroids. Always
  all-positive.
- **`circumcenter`**: moves interior dual vertices to circumcenters for better
  face-edge orthogonality, with automatic per-cell fallback to the centroid where
  a circumcenter would fall outside its tet or invert a cell. **Boundary faces are
  untouched**, so the prism weld stays exact.
- **`smooth_iters`**: damped Laplacian relaxation of interior dual nodes (boundary
  frozen), each pass rejected if it would create a bad cell.

**Guidance.** tetgen tets are often not well-centred, so raw `circumcenter` can
leave a few very high non-orthogonality faces. **Pair `circumcenter` with a few
`smooth_iters`** — that removes the outliers and gives the best orthogonality
(lower max *and* mean than median). Typical: `dual_type="circumcenter",
smooth_iters=8–12`.

| config | non-orth max | mean |
|---|---|---|
| median | 49.7 | 10.4 |
| circumcenter (no smooth) | 174.6 | 8.9 |
| circumcenter + smooth×10 | **46.0** | **8.3** |

## 11. CAD-surface snapping

On a curved CAD surface the wall dual-polygon corners sit slightly *inside* the
true geometry (chord vs arc). `snap=True` projects them back onto the surface:

```python
generate("fillet.step", snap=True, ...)        # STEP -> project onto the BRep
```

- **STEP**: projects onto the exact CAD via gmsh — cuts wall-representation error
  (e.g. a sphere's wall-enclosed-volume error dropped from 1.59% to 0.55%).
- **STL**: projects onto the triangulation, which is essentially a no-op (there is
  no smooth surface to recover).

The displacement tapers to zero by the cap (core interface untouched) and is
clamped so the first layer cannot invert. Snapping is **off by default** and
slightly raises near-wall skewness in exchange for fidelity. `meta["snap"]`
reports the applied displacements.

## 12. Multiple bodies

Several disconnected closed bodies in one surface are handled automatically —
polymesher finds the connected components and places one hole marker per body:

```python
s = load_surface("array_of_parts.stl")
print(s.n_components)                 # e.g. 5
generate("array_of_parts.stl", grow="outward", core_size=0.4, ...)
```

Bodies must be **separate closed shells** (welded but not touching); overlapping
or nested bodies are out of scope.

## 13. Output formats and patches

```python
generate("part.step",
         formats=("openfoam", "freecappuccino", "vtu"),
         patch_types={"xmin": "inlet", "xmax": "outlet",
                      "ymin": "symmetry", "ymax": "symmetry",
                      "zmin": "symmetry", "zmax": "symmetry",
                      "wall": "wall"},
         outdir="case", ...)
```

- **`openfoam`** → `case/constant/polyMesh/{points,faces,owner,neighbour,boundary}`,
  with internal faces first (upper-triangular, `owner<neighbour`) and boundary
  faces grouped by patch.
- **`freecappuccino`** → `case/polyMesh/{points,faces,owner,neighbour,boundary,size}`,
  bare and 1-based.
- **`vtu`** → `case/hybrid.vtu` (VTK_POLYHEDRON) for ParaView.

`patch_types` maps patch names to solver BC types (`wall`, `patch`, `inlet`,
`outlet`, `symmetry`, …). Unlisted patches default to `wall` for `wall` and
`patch`/`pressure` otherwise.

**Retagging patches by location** (e.g. inlet/outlet caps of an internal duct):

```python
areas, fcs = mesh.face_geometry()
patch = list(mesh.patch)
for i, p in enumerate(patch):
    if p == "wall" and fcs[i][2] < 1e-3:        # faces near the z=0 cap plane
        patch[i] = "inlet"
mesh.patch = patch
```

See `examples/05_artery_bifurcation.py` for a full inlet/outlet tagging helper.

## 14. Reading the quality report

`generate` prints (and `check_mesh(mesh)` returns) a checkMesh-style summary:

- **max openness** — watertightness; ~1e-16 means every cell is closed.
- **non-positive cells** — must be 0.
- **non-orthogonality** (deg) — angle between the face normal and the
  owner→neighbour line; lower is better (see §10 to reduce it).
- **skewness** — face-centre offset from that line; boundary-dominated.
- counts, volumes, and per-patch face counts.

```python
from polymesher import check_mesh
rep = check_mesh(mesh)
assert rep["watertight"] and rep["n_nonpositive"] == 0
```

## 15. Acceleration

The dual, assembly, and all quality/closure checks are vectorised. The
core-seeding inside-surface test has three interchangeable backends:

```python
generate("part.step", backend="auto", ...)     # auto -> numba if available
# backend in {"auto", "numpy", "numba", "gpu"}; "numpy" is the reference oracle
```

`numba` is the fast CPU path; `gpu` uses cupy when a CUDA device is present and
falls back to the reference otherwise. All backends return identical results.

## 16. Driving the pipeline stage by stage

For full control (or research), call the stages directly:

```python
from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, write_openfoam, check_mesh)

s = load_surface("part.step", size=0.12)

block, cap, meta = build_layer_block(
    s, n_layers=12, ratio=1.2, grow="outward", snap=True)

core = build_core_tets(
    cap, bbox=([-1, -1, -1], [3, 2, 2]), region="external",
    core_size=0.3, box_size=0.35)

dual = build_dual(core, dual_type="circumcenter", smooth_iters=10)

mesh = assemble_hybrid(block, cap, core, dual)
print(check_mesh(mesh)["watertight"])
write_openfoam(mesh, "case")
```

Each stage returns plain data you can inspect: `block` is a `PolyMesh`; `cap`
holds the swept cap surface and per-body hole markers; `core` holds the tets and
classified boundary faces; `dual` is the polyhedral `PolyMesh`. Any `PolyMesh`
has `.points`, `.faces`, `.owner`, `.neighbour`, `.patch`, `.face_geometry()`,
`.cell_volumes_and_closure()`, and `.write_vtu()`.

## 17. Recipes

**External aerodynamics (STL body):**
```python
generate("body.stl", grow="outward", n_layers=20, ratio=1.15, first_layer=5e-4,
         domain_margin=8.0, core_size=0.5,
         formats=("openfoam",),
         patch_types={"xmin":"inlet","xmax":"outlet","ymin":"symmetry",
                      "ymax":"symmetry","zmin":"wall","zmax":"symmetry","wall":"wall"})
```

**Internal duct / pipe (STEP):**
```python
generate("duct.step", grow="inward", n_layers=12, ratio=1.2, core_size=0.15,
         dual_type="circumcenter", smooth_iters=10, snap=True,
         formats=("openfoam",))
```

**Hemodynamics bifurcation:** see `examples/05_artery_bifurcation.py` — builds a
Y-junction from CAD primitives, meshes it internally, and tags inlet/outlet caps.

**Multiple parts:**
```python
generate("tube_bundle.stl", grow="outward", core_size=0.4, domain_margin=4.0)
```

## 18. Troubleshooting

- **"cap surface is not strictly inside the box"** — enlarge `bbox` /
  `domain_margin`; the far-field box must contain the body plus its prism shell.
- **Non-watertight input** — `load_surface(...).is_watertight` is `False`; repair
  the surface (close holes, remove non-manifold edges) before meshing.
- **Non-positive cells after circumcenter** — add/raise `smooth_iters`, or use
  `dual_type="median"`; the fallback already reverts bad circumcenters.
- **High max non-orthogonality** — use `dual_type="circumcenter"` with
  `smooth_iters` (§10); a few coarse-core faces near box corners can also be
  reduced with a smaller `box_size`.
- **freeCappuccino won't read the mesh** — raise `nomax` to the reported
  `max_face_nodes` in `src/mesh/geometry.f90` and recompile (§13).
- **Prisms collapsed in a tight concavity** — expected auto-backoff; reduce
  `total_thickness`/`n_layers` if `meta["thickness_scale"]` is very small.
- **Through-hole part meshed the wrong region** — handled automatically by the
  robust per-body solid-interior hole markers; ensure the surface is a single
  closed shell per body.

## 19. Full configuration reference

`generate(geometry, **kwargs)` / `Config` fields:

| option | default | meaning |
|---|---|---|
| `stl_size` | auto | CAD faceting size (STEP) / weld tol (STL) |
| `n_layers` | 10 | boundary-layer cell count |
| `ratio` | 1.2 | geometric grading ratio |
| `total_thickness` / `first_layer` | auto | BL stack size (give one) |
| `grow` | `"outward"` | `outward`=external, `inward`=internal |
| `smooth_passes` | 5 | vertex-normal smoothing passes |
| `hollow` | `False` | STEP of a hollow solid: mesh the bore, free loops → openings |
| `openings` | `None` | `{name: selector}`; named opening patches, not inflated (`"auto"` with `hollow`) |
| `fluid_faces` | auto | explicit CAD face tags of the fluid boundary (hollow) |
| `cavity_threshold` | 0.5 | sky-visibility threshold for bore detection |
| `opening_size` | `core_size` | triangle size on opening faces |
| `snap` | `False` | project wall corners onto the true CAD/STL surface |
| `bbox` | auto | explicit far-field box (external) |
| `domain_margin` | 4.0 | auto-box size multiplier |
| `core_size` | tetgen default | far-field cell size |
| `box_size` | = `core_size` | box-face triangle size |
| `minratio` | 1.3 | tetgen radius-edge quality |
| `dual_type` | `"median"` | `median` or `circumcenter` |
| `smooth_iters` | 0 | Laplacian passes on interior dual nodes |
| `backend` | `"auto"` | inside-surface kernel: auto/numpy/numba/gpu |
| `formats` | `("openfoam",)` | `openfoam`, `freecappuccino`, `vtu` |
| `patch_types` | `{}` | per-patch BC type mapping |
| `outdir` | `"polymesher_case"` | output directory |

## 20. Limitations

- One surface per run; bodies must be separate closed shells (no overlapping /
  nested bodies).
- Openings (inlet/outlet without inflation) are supported for **planar** openings
  only; two openings must be separated by wall (adjacent differently-named openings
  and a rim vertex shared by two openings raise `NotImplementedError`). Automatic
  capping treats each free loop as its own disk, so annular/coaxial hollow caps are
  not supported. Hollow solids need STEP (STL needs the closed fluid surface).
- Cells on the rim of an opening (where the prism stack meets the opening plane)
  have higher skewness than the closed-wall case; use `dual_type="circumcenter"`
  with `smooth_iters` (the example gets max skewness ~0.44).
- Without `openings`, boundary layers are applied to the **whole** surface
  (every boundary face is a wall).
- Skewness near boundaries/box corners can be moderate; circumcenter+smoothing
  helps interior orthogonality but boundary faces are fixed for conformity.
- The GPU backend is code-complete but validated only via its CPU fallback here.

---

For per-stage design notes and the development history see `polymesher/PHASE*_NOTES.md`
and `polymesher/UPGRADE*_NOTES.md`; for a shorter overview see `README.md`.
