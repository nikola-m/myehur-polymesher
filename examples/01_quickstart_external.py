"""
01 - Quick start: external flow around a sphere
===============================================
The simplest use of polymesher: hand `generate` a closed surface and get a
watertight hybrid mesh (boundary-layer prisms + polyhedral core) plus an
automatic checkMesh-style report.
"""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # make `import polymesher` work
DATA = HERE / "data"
OUT = HERE / "_output"

from polymesher import generate

mesh, report = generate(
    str(DATA / "sphere.stl"),
    n_layers=12, ratio=1.2,          # 12 geometrically graded boundary layers
    grow="outward",                  # external flow: prisms grow away from the body
    domain_margin=3.0,               # far-field box = center +/- 3 * body half-extent
    core_size=0.3,                   # far-field polyhedral cell size
    outdir=str(OUT / "external_sphere"),
    formats=("openfoam", "vtu"),
    patch_types={"xmin": "inlet", "xmax": "outlet",
                 "ymin": "symmetry", "ymax": "symmetry",
                 "zmin": "symmetry", "zmax": "symmetry", "wall": "wall"},
)

print(f"\nwatertight={report['watertight']}  cells={report['n_cells']}  "
      f"max non-orthogonality={report['nonorth_max']:.1f} deg")
print(f"OpenFOAM case written to {OUT / 'external_sphere' / 'constant' / 'polyMesh'}")
