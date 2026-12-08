"""
openfoam.py  (Phase 5)
======================
Write a `PolyMesh` as an OpenFOAM `constant/polyMesh` (points, faces, owner,
neighbour, boundary).

We build our own polyhedra, so this is where we impose OpenFOAM's ordering
conventions (this is the gmsh->OpenFOAM ordering issue flagged earlier - handled
by construction, since we never emit gmsh cells and normalise orientation here):

  * every internal face is oriented owner -> neighbour with owner < neighbour;
  * internal faces come first, in "upper-triangular" order (sorted by owner then
    neighbour);
  * boundary faces follow, grouped contiguously by patch.
"""

from __future__ import annotations
import os
import numpy as np

_HEADER = ("/*--------------------------------*- C++ -*----------------------------------*\\\n"
           "| polymesher hybrid mesh                                                       |\n"
           "\\*---------------------------------------------------------------------------*/\n")


def _foamfile(class_, obj):
    return (_HEADER +
            "FoamFile\n{\n    version     2.0;\n    format      ascii;\n"
            f"    class       {class_};\n    location    \"constant/polyMesh\";\n"
            f"    object      {obj};\n" + "}\n")


def _patch_type(name):
    if name == "wall":
        return "wall"
    return "patch"


def order_mesh_faces(mesh):
    """Impose OpenFOAM/freeCappuccino face ordering.

    Returns owner/neighbour arrays and a face-index order such that internal
    faces come first (oriented owner<neighbour, upper-triangular) followed by
    boundary faces grouped by patch.  Shared by both output writers so the
    conventions live in one place.
    """
    owner = np.asarray(mesh.owner).copy()
    neigh = np.asarray(mesh.neighbour).copy()
    faces = [list(f) for f in mesh.faces]

    internal = np.where(neigh >= 0)[0]
    boundary = np.where(neigh < 0)[0]

    for fi in internal:
        if owner[fi] > neigh[fi]:
            owner[fi], neigh[fi] = neigh[fi], owner[fi]
            faces[fi] = faces[fi][::-1]

    internal = sorted(internal, key=lambda fi: (owner[fi], neigh[fi]))

    patches = {}
    for fi in boundary:
        patches.setdefault(mesh.patch[fi], []).append(fi)

    order = list(internal)
    patch_ranges = []
    start = len(internal)
    for name in sorted(patches):
        fis = patches[name]
        patch_ranges.append((name, len(fis), start))
        order.extend(fis)
        start += len(fis)

    return dict(order=np.asarray(order, dtype=np.int64), owner=owner,
                neigh=neigh, faces=faces, n_internal=len(internal),
                patch_ranges=patch_ranges)


def write_openfoam(mesh, casedir, patch_types=None):
    pm = os.path.join(casedir, "constant", "polyMesh")
    os.makedirs(pm, exist_ok=True)
    patch_types = patch_types or {}

    od = order_mesh_faces(mesh)
    order = od["order"]; owner = od["owner"]; neigh = od["neigh"]
    faces = od["faces"]; n_internal = od["n_internal"]
    patch_ranges = od["patch_ranges"]

    pts = np.asarray(mesh.points)
    with open(os.path.join(pm, "points"), "w") as f:
        f.write(_foamfile("vectorField", "points"))
        f.write(f"{len(pts)}\n(\n")
        f.write("\n".join(f"({p[0]:.10g} {p[1]:.10g} {p[2]:.10g})" for p in pts))
        f.write("\n)\n")

    with open(os.path.join(pm, "faces"), "w") as f:
        f.write(_foamfile("faceList", "faces"))
        f.write(f"{len(order)}\n(\n")
        f.write("\n".join(f"{len(faces[fi])}(" + " ".join(map(str, faces[fi])) + ")"
                          for fi in order))
        f.write("\n)\n")

    with open(os.path.join(pm, "owner"), "w") as f:
        f.write(_foamfile("labelList", "owner"))
        f.write(f"{len(order)}\n(\n")
        f.write("\n".join(str(int(owner[fi])) for fi in order))
        f.write("\n)\n")

    with open(os.path.join(pm, "neighbour"), "w") as f:
        f.write(_foamfile("labelList", "neighbour"))
        f.write(f"{n_internal}\n(\n")
        f.write("\n".join(str(int(neigh[fi])) for fi in order[:n_internal]))
        f.write("\n)\n")

    with open(os.path.join(pm, "boundary"), "w") as f:
        f.write(_foamfile("polyBoundaryMesh", "boundary"))
        f.write(f"{len(patch_ranges)}\n(\n")
        for name, nfaces, sface in patch_ranges:
            typ = patch_types.get(name, _patch_type(name))
            f.write(f"    {name}\n    {{\n        type            {typ};\n"
                    f"        nFaces          {nfaces};\n"
                    f"        startFace       {sface};\n    }}\n")
        f.write(")\n")

    return dict(casedir=casedir, n_faces=len(order), n_internal=n_internal,
                patches=[(n, c) for n, c, _ in patch_ranges])
