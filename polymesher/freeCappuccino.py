"""
freeCappuccino.py  (Phase 5 detour)
===================================
Write a `PolyMesh` in freeCappuccino's native `polyMesh` format
(github.com/nikola-m/freeCappuccino-dev).

The layout is close to OpenFOAM but adapted for the Fortran reader
(`src/mesh/geometry.f90 :: read_mesh_native`):

  * no OpenFOAM `FoamFile` header and no `count( ... )` wrappers - every file is
    bare records, one per line;
  * all indices are 1-based (Fortran): face vertex ids, owner, neighbour, and
    the boundary `startFace`;
  * `points`    : `x y z`                         (numNodes lines)
    `faces`     : `nNodes v1 v2 … vN`             (numFaces lines, ids 1-based)
    `owner`     : `owner`                         (numFaces lines)
    `neighbour` : `neighbour`                     (numInnerFaces lines)
    `boundary`  : a `#` header line, then one row per patch:
                  `name  type  nFaces  startFace`  (startFace 1-based)
    `size`      : numNodes / numCells / numInnerFaces / numBoundaryFaces /
                  numFaces  (one integer per line)

Important: freeCappuccino's reader has `integer, parameter :: nomax = 6`, i.e. a
compile-time cap of 6 nodes per face.  Polyhedral dual faces frequently have more
than that, so this writer reports the maximum face size and warns when it exceeds
6 - to load such a mesh you must raise `nomax` in `src/mesh/geometry.f90` (and the
matching spot in the OpenFOAM reader) and recompile.
"""

from __future__ import annotations
import os
import warnings
import numpy as np
from .openfoam import order_mesh_faces


def _patch_type(name):
    return "wall" if name == "wall" else "pressure"


def write_freecappuccino(mesh, casedir, patch_types=None):
    pm = os.path.join(casedir, "polyMesh")
    os.makedirs(pm, exist_ok=True)
    patch_types = patch_types or {}

    od = order_mesh_faces(mesh)
    order = od["order"]; owner = od["owner"]; neigh = od["neigh"]
    faces = od["faces"]; n_internal = od["n_internal"]
    patch_ranges = od["patch_ranges"]

    pts = np.asarray(mesh.points)
    n_nodes = len(pts)
    n_faces = len(order)
    n_bnd = n_faces - n_internal
    n_cells = int(mesh.n_cells)
    max_face = max(len(faces[fi]) for fi in order)

    with open(os.path.join(pm, "points"), "w") as f:
        f.write("\n".join(f"{p[0]:.10g} {p[1]:.10g} {p[2]:.10g}" for p in pts))
        f.write("\n")

    with open(os.path.join(pm, "faces"), "w") as f:
        f.write("\n".join(
            f"{len(faces[fi])} " + " ".join(str(v + 1) for v in faces[fi])
            for fi in order))
        f.write("\n")

    with open(os.path.join(pm, "owner"), "w") as f:
        f.write("\n".join(str(int(owner[fi]) + 1) for fi in order))
        f.write("\n")

    with open(os.path.join(pm, "neighbour"), "w") as f:
        f.write("\n".join(str(int(neigh[fi]) + 1) for fi in order[:n_internal]))
        f.write("\n")

    with open(os.path.join(pm, "boundary"), "w") as f:
        f.write("# name type nFaces startFace\n")
        for name, nfaces, sface in patch_ranges:
            typ = patch_types.get(name, _patch_type(name))
            f.write(f"{name} {typ} {nfaces} {sface + 1}\n")   # startFace 1-based

    with open(os.path.join(pm, "size"), "w") as f:
        f.write(f"{n_nodes}\n{n_cells}\n{n_internal}\n{n_bnd}\n{n_faces}\n")

    if max_face > 6:
        warnings.warn(
            f"freeCappuccino nomax=6 but this mesh has faces with up to "
            f"{max_face} nodes; raise `nomax` in src/mesh/geometry.f90 and "
            f"recompile, or the reader will overflow.")

    return dict(casedir=casedir, n_faces=n_faces, n_internal=n_internal,
                n_boundary=n_bnd, max_face_nodes=max_face,
                nomax_ok=(max_face <= 6),
                patches=[(n, c) for n, c, _ in patch_ranges])
