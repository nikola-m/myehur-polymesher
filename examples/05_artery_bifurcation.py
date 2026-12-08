"""
05 - Artery bifurcation (hemodynamics)
======================================
A simplified bifurcating artery for internal (blood-flow) meshing.  The lumen is
built from CAD primitives - a parent cylinder plus two daughter cylinders of
*unequal* diameter fused at the end, with a small sphere smoothing the crotch -
exactly the kind of Y-junction used in hemodynamics CFD.

The vessel is meshed as *internal* flow (`grow="inward"`): boundary layers line
the wall and the polyhedral core fills the lumen.  The three flat cap disks (one
inlet, two outlets) are then retagged from `wall` to `inlet` / `outlet1` /
`outlet2` by their location and orientation, giving a ready-to-run OpenFOAM case.

Note: with the current pipeline the caps carry boundary layers like the rest of
the wall; for production hemodynamics you would typically suppress layers on the
inlet/outlet.  This example focuses on geometry + internal meshing + patching.
"""
import sys
import pathlib
import math
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "_output"

# ----------------------------- geometry ---------------------------------- #
R0, L0 = 0.5, 2.5        # parent radius / length
R1, L1 = 0.36, 2.2       # daughter 1 (larger)
R2, L2 = 0.28, 2.2       # daughter 2 (smaller)
A1, A2 = math.radians(32), math.radians(-42)     # branch angles

CAPS = [   # (name, center, outward axis, radius)  used to retag inlet/outlets
    ("inlet",   np.array([0.0, 0.0, 0.0]),               np.array([0, 0, -1.0]), R0),
    ("outlet1", np.array([math.sin(A1) * L1, 0, L0 + math.cos(A1) * L1]),
                np.array([math.sin(A1), 0, math.cos(A1)]), R1),
    ("outlet2", np.array([math.sin(A2) * L2, 0, L0 + math.cos(A2) * L2]),
                np.array([math.sin(A2), 0, math.cos(A2)]), R2),
]


def make_artery(path, size=0.09):
    import gmsh
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    parent = occ.addCylinder(0, 0, 0, 0, 0, L0, R0)
    d1 = occ.addCylinder(0, 0, L0, math.sin(A1) * L1, 0, math.cos(A1) * L1, R1)
    d2 = occ.addCylinder(0, 0, L0, math.sin(A2) * L2, 0, math.cos(A2) * L2, R2)
    junction = occ.addSphere(0, 0, L0, R0 * 0.9)
    occ.fuse([(3, parent)], [(3, d1), (3, d2), (3, junction)])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 14)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(path))
    gmsh.finalize()


def tag_caps(mesh, caps, plane_tol=0.06, normal_tol=0.7):
    """Retag wall faces lying on the flat cap disks to inlet/outlet patches."""
    areas, fcs = mesh.face_geometry()
    patch = list(mesh.patch)
    counts = {}
    for i, p in enumerate(patch):
        if p != "wall":
            continue
        c = fcs[i]
        n = areas[i] / (np.linalg.norm(areas[i]) + 1e-30)
        for name, ctr, axis, rad in caps:
            axis = axis / np.linalg.norm(axis)
            along = np.dot(c - ctr, axis)
            lateral = np.linalg.norm((c - ctr) - along * axis)
            if abs(along) < plane_tol and lateral < rad * 1.35 and abs(n @ axis) > normal_tol:
                patch[i] = name
                counts[name] = counts.get(name, 0) + 1
                break
    mesh.patch = patch
    return counts


# ------------------------------ build ------------------------------------ #
from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, check_mesh, write_openfoam,
                        format_report)

step = DATA / "artery_bifurcation.step"
if not step.exists():
    make_artery(step)

s = load_surface(str(step), size=0.09)
print(f"artery: {len(s.V)} verts, {len(s.F)} tris, watertight={s.is_watertight}, "
      f"{len(s.feature_edges)} CAD feature edges")

block, cap, meta = build_layer_block(s, n_layers=6, ratio=1.3, grow="inward")
core = build_core_tets(cap, region="internal", core_size=0.18)
dual = build_dual(core, dual_type="circumcenter", smooth_iters=8)
mesh = assemble_hybrid(block, cap, core, dual)

counts = tag_caps(mesh, CAPS)
print("tagged caps:", counts)

print(format_report(check_mesh(mesh)))

write_openfoam(mesh, str(OUT / "artery"),
               patch_types={"inlet": "patch", "outlet1": "patch",
                            "outlet2": "patch", "wall": "wall"})
print(f"\nOpenFOAM case: {OUT / 'artery' / 'constant' / 'polyMesh'}")
