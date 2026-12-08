"""
06 - Output formats
===================
The same hybrid mesh can be written for OpenFOAM, for freeCappuccino, and as a
VTU for ParaView.  This script writes all three and prints the freeCappuccino
`nomax` note (polyhedral faces routinely exceed its default 6-node face cap, so
you must raise `nomax` and recompile - the writer tells you the value needed).
"""
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "_output"

from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, write_openfoam,
                        write_freecappuccino)

s = load_surface(str(DATA / "sphere.stl"))
block, cap, meta = build_layer_block(s, n_layers=8, ratio=1.3, grow="outward")
core = build_core_tets(cap, bbox=([-2, -2, -2], [2, 2, 2]),
                       region="external", core_size=0.4, box_size=0.45)
dual = build_dual(core)
mesh = assemble_hybrid(block, cap, core, dual)

box_patches = {"xmin": "inlet", "xmax": "outlet", "ymin": "symmetry",
               "ymax": "symmetry", "zmin": "symmetry", "zmax": "symmetry",
               "wall": "wall"}

of = write_openfoam(mesh, str(OUT / "formats_openfoam"), patch_types=box_patches)
fc = write_freecappuccino(mesh, str(OUT / "formats_freecappuccino"),
                          patch_types=box_patches)
mesh.write_vtu(str(OUT / "formats_hybrid.vtu"))

print(f"OpenFOAM : {of['n_faces']} faces, {of['n_internal']} internal")
print(f"freeCappuccino: {fc['n_faces']} faces, max face nodes = {fc['max_face_nodes']}")
if not fc["nomax_ok"]:
    print(f"  -> set nomax >= {fc['max_face_nodes']} in freeCappuccino "
          f"src/mesh/geometry.f90 and recompile")
print(f"VTU: {OUT / 'formats_hybrid.vtu'}")
