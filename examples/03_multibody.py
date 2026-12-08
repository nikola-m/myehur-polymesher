"""
03 - Multiple bodies in one run
===============================
polymesher detects disconnected closed bodies (union-find on the surface) and
places one solid-interior hole marker per body, so several objects can be meshed
in a single external-flow run.  Here: two spheres of different position in one
box.  The geometry is built with gmsh if it is not already in data/.
"""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "_output"


def make_two_spheres(path, size=0.16):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addSphere(-1.2, 0, 0, 0.6)
    gmsh.model.occ.addSphere(1.2, 0, 0, 0.6)
    gmsh.model.occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(path))
    gmsh.finalize()


from polymesher import load_surface, generate

two = DATA / "two_spheres.stl"
if not two.exists():
    make_two_spheres(two)

print("bodies detected:", load_surface(str(two)).n_components)

mesh, report = generate(
    str(two),
    n_layers=8, ratio=1.3, grow="outward",
    domain_margin=2.5, core_size=0.35,
    outdir=str(OUT / "two_spheres"),
    formats=("vtu",),
)
print(f"watertight={report['watertight']}  cells={report['n_cells']}  "
      f"wall faces={report['patch_counts']['wall']} (both bodies)")
