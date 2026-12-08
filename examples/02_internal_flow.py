"""
02 - Internal flow
==================
For internal flow the fluid fills the *inside* of a closed surface.  Set
`grow="inward"` so the boundary layers line the wall growing inward and the
polyhedral core fills the interior.  No domain box is needed - the geometry is
the domain - so the only boundary patch is the wall.
"""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "_output"

from polymesher import generate

mesh, report = generate(
    str(DATA / "sphere.stl"),
    n_layers=10, ratio=1.25,
    grow="inward",                   # internal flow
    core_size=0.25,
    outdir=str(OUT / "internal_sphere"),
    formats=("vtu",),
)

print(f"\nwatertight={report['watertight']}  cells={report['n_cells']}")
print(f"patches: {report['patch_counts']}    # internal flow -> wall only")
