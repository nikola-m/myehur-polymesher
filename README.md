# Myehur - polymesher

![myehur-logo](myehur-logo.png)

Myehur is a hybrid **polyhedral** mesh generator for CFD — a lightweight, scriptable
mesh generator for external and internal flow. It wraps a CAD/STL
surface in graded **boundary-layer prisms** and fills the rest of the domain with
a **median-dual polyhedral** core, welds them into one watertight mesh, and writes
it for **OpenFOAM** or **freeCappuccino**.


```python
from polymesher import generate

mesh, report = generate(
    "part.step",
    n_layers=12, ratio=1.2, grow="outward",   # 20 graded BL cells, external flow
    core_size=0.3,                             # far-field cell size
    outdir="run1",
    formats=("openfoam", "freecappuccino"),
    patch_types={"xmin": "inlet", "xmax": "outlet",
                 "ymin": "symmetry", "ymax": "symmetry",
                 "zmin": "symmetry", "zmax": "symmetry", "wall": "wall"},
)
```

## Why hybrid polyhedral
- **Prisms** in the boundary layer resolve wall-normal gradients with high aspect
  ratio, exactly what turbulence models need (10–20 layers, geometric grading).
- **Polyhedra** in the bulk have many neighbours per cell → better gradient
  reconstruction and less mesh-orientation dependence than tets, at far fewer
  cells than an equivalent hex-split.
- The two are **conformal by construction** (one prism cap face ↔ one core cell),
  so there are no hanging nodes or T-junctions at the interface.

## Install
Dependencies (CPython 3.12): `numpy`, `scipy`, `gmsh`, `tetgen`, `meshio`,
`numba`. Install everything (plus `pytest`) with:
```
pip install -r requirements.txt
```
`gmsh` reads STEP (exact CAD, exact feature edges) and STL; `tetgen`
tetrahedralises the core; `meshio` writes VTU. No OpenFOAM install is required to
generate a mesh. The optional GPU backend needs a `cupy` wheel matching your CUDA.

Usage after install:
```
pip install -e .

# either command works
polymesher part.step --n-layers 12 --ratio 1.2 --core-size 0.3 -o run1
myehur part.stl --grow inward --formats openfoam freecappuccino vtu
```
This gives two convenient names (`polymesher` and `myehur`) that both call the same CLI.

## Tests
```
pytest            # 50 tests, ~30 s, from the repo root
```
See `test/README.md`. The suite covers watertightness and volume-exactness of
every stage, cap conformity, OpenFOAM/freeCappuccino format conventions,
multi-body, circumcenter+smoothing, snapping, and accelerator-vs-reference
agreement.

To troubleshoot you maybe need first to install and check gmsh runtime libraries:
```
apt-get install -y libglu1-mesa libgl1 libxrender1 libxcursor1 libxft2 libxinerama1 libfontconfig1 2>&1 | tail -2; cd .../myehur-polymesher && python3 -c "import gmsh; gmsh.initialize(); print('gmsh ok'); gmsh.finalize()" 2>&1 | tail -3
```

Then run myehur-polymesher tests:
```
cd ../myehur-polymesher && (python3 -m pytest -x -q)
```

## Pipeline
```mermaid
flowchart LR
    A["Load Surface"] --> B["Boundary-Layer Prisms"]
    B --> C["Tetrahedral Core"]
    C --> D["Polyhedral Dual"]
    D --> E["Weld into Hybrid PolyMesh"]
    E --> F["Quality Report"]
    F --> G["Write"]
```
1. **Geometry** (`geometry.py`): watertight surface, outward-oriented, with
   area-weighted vertex normals, per-vertex median-dual polygons, and feature
   edges (exact from STEP, dihedral-angle from STL).
2. **Prisms** (`prisms.py`): sweep the primal vertices along smoothed normals
   through a geometrically graded stack; each level is the median dual of the
   swept triangulation, so the outer **cap** is a clean polygonal surface. The
   thickness auto-backs-off in tight concavities to keep every cell positive.
3. **Core** (`core_tet.py`): tetrahedralise between the cap and a domain box
   (external) or inside the cap (internal). `-Y` preserves the cap exactly;
   interior resolution comes from **seeded points** (tetgen's `-a` would split the
   cap). A robust solid-interior hole marker handles parts with through-holes.
4. **Dual** (`dual.py`): the median/barycentric dual — one polyhedral cell per
   tet vertex, one face per interior edge. Watertight by a vector-area argument
   (a merged face has the same boundary curve, hence the same area vector, as the
   exact sub-faces it replaces).
5. **Assemble** (`assemble.py`): weld the prism caps to the matching core cells
   (their polygons share bit-identical corners) and merge points. `openfoam.py` /
   `freeCappuccino.py` impose the output face ordering.

The design decision threaded through all of it: **everything is the median dual
of the same swept triangulation**, so the prism caps and the core boundary are
literally the same polygons and the weld is exact.

## Configuration (`Config` / `generate(**kwargs)`)
| option | default | meaning |
|---|---|---|
| `n_layers` | 10 | boundary-layer cell count |
| `ratio` | 1.2 | geometric grading ratio |
| `total_thickness` / `first_layer` | auto | BL stack size (give one) |
| `grow` | `"outward"` | `outward`=external flow, `inward`=internal |
| `snap` | `False` | project wall corners onto the true CAD/STL surface |
| `bbox` | auto | domain box; auto = `center ± domain_margin·half_extent` |
| `domain_margin` | 4.0 | auto-box size multiplier |
| `core_size` | tetgen default | far-field cell size (seeded) |
| `box_size` | = core_size | box-face triangle size |
| `minratio` | 1.3 | tetgen radius-edge quality |
| `dual_type` | `"median"` | `median` or `circumcenter` (pair circumcenter with smoothing) |
| `smooth_iters` | 0 | damped Laplacian passes on interior dual nodes |
| `formats` | `("openfoam",)` | any of `openfoam`, `freecappuccino`, `vtu` |
| `patch_types` | `{}` | per-patch BC type for the writers |

## Outputs
- **OpenFOAM**: `outdir/constant/polyMesh/{points,faces,owner,neighbour,boundary}`
  — internal faces first in upper-triangular `owner<neighbour` order, boundary
  grouped by patch.
- **freeCappuccino**: `outdir/polyMesh/{points,faces,owner,neighbour,boundary,size}`
  — bare, 1-based, `boundary` rows `name type nFaces startFace`. See `FREECAPPUCCINO_NOTES.md`.
- **VTU**: `outdir/hybrid.vtu` (VTK_POLYHEDRON) for ParaView.

## Quality report
`check_mesh(mesh)` (run automatically by `generate`) reports cell/face/patch
counts, min/max/total volume, non-positive-cell count, **max openness**
(watertightness, ~1e-16 here), **non-orthogonality** (deg), and **skewness** —
the standard checkMesh metrics.

## Validation
Every stage is checked numerically: prism blocks and the dual are watertight to
~1e-16 with all-positive volumes; the dual's total volume equals the tet volume
to machine precision (both tile the same domain); cap conformity is 100%; the
assembled mesh's volume is self-consistent with its boundary; the OpenFOAM output
re-parses with the correct ordering conventions.

## Performance
The dual, assembly, and all quality/closure checks are vectorised, and the
core-seeding inside-surface test has `numpy` / **`numba`** / `gpu` backends
(`generate(..., backend="auto")` picks numba when available). Typical end-to-end
speedups over the reference Python are **5–7×** (e.g. a 16.9 k-cell sphere in
~26 s, an 11.4 k-cell through-hole part in ~21 s), with bit-identical meshes. The
GPU (cupy) path is code-complete with a CPU fallback but untested here (no CUDA).
See `PHASE7_NOTES.md`.

## Known limitations / roadmap
- **Skewness** near boundaries and box corners can be moderate (centroid dual);
  `dual_type="circumcenter"` with `smooth_iters` improves interior
  non-orthogonality (pair them — see `UPGRADE3_NOTES.md`).
- **Surface faceting**: `snap=True` projects wall corners onto the true CAD/STL
  surface (`UPGRADE4_NOTES.md`); most effective for STEP with curved faces.
- **Internal flow with inlets/outlets** (`hollow=True`, `openings=...`): opening
  patches stay flat and un-inflated, only walls get prisms (`UPGRADE6_NOTES.md`,
  `examples/07_hollow_cylinder/`).
- **Multi-body** is supported (one hole marker per connected body); bodies must
  be separate closed shells (not overlapping/nested).
- Prism, dual, assembly, and quality checks are all vectorised/accelerated.

## Module map
`geometry.py` · `mesh.py` (PolyMesh container + VTU) · `prisms.py` ·
`core_tet.py` · `dual.py` · `assemble.py` · `openfoam.py` · `freeCappuccino.py` ·
`quality.py` · `orchestrator.py`. Per-phase notes: `PHASE1..5_NOTES.md`.
