"""
freeCappuccino.py  (Phase 5 detour)
===================================
Write a `PolyMesh` in freeCappuccino's native `polyMesh` format
(github.com/nikola-m/freeCappuccino-dev).

The layout is close to OpenFOAM but adapted for the Fortran reader
(`src/mesh/geometry.f90 :: read_mesh_native`):

  * no OpenFOAM `FoamFile` header and no `count( ... )` wrappers - every file is
    bare records, one per line;
  * all indices are 1-based (Fortran): face vertex ids, owner, neighbour;
    the boundary `startFace` (0-based, see below);
  * `points`    : `x y z`                         (numNodes lines)
    `faces`     : `nNodes v1 v2 … vN`             (numFaces lines, ids 1-based)
    `owner`     : `owner`                         (numFaces lines)
    `neighbour` : `neighbour`                     (numInnerFaces lines)
    `boundary`  : a `#` header line, then one row per patch:
                  `name  type  nFaces  startFace`  (startFace 0-based: number of the face before the first one of the patch,
                  i.e. numInnerFaces for the first patch; the reader does iface = startFace + i, i = 1..nFaces)
    `size`      : numNodes / numCells / numInnerFaces / numBoundaryFaces /
                  numFaces  (one integer per line)

Face size: stock freeCappuccino had a compile-time `nomax = 6` (nodes per face).  Since the commit "Mesh:
mesh_format='myehurMesh', nomax found from the faces file" the reader finds nomax by scanning the first integer of
every line of `faces`, so polyhedral faces with up to ~24 nodes need no recompilation.  With an older solver the
writer warns when a face has more nodes than 6 (raise `nomax` in src/mesh/geometry.f90 and recompile).

Use `mesh_format = 'myehurMesh'` in the solver's input.nml for meshes written here.

Geometry of the solver: with mesh_format = 'nativeMesh' freeCappuccino computes the face area vector, centroid, cell
volume and centre by fanning every face from its FIRST node (src/mesh/geometry.f90, triangle by triangle).  For a planar
face the choice of the first node does not matter, for the non-planar faces of a polyhedral mesh it does, and for the
thin cells of a wall layer (thickness much smaller than the sagitta of the wall-surface polygons) an arbitrary choice
gives negative cell volumes and wrong cell centres.  With mesh_format = 'myehurMesh' the solver fans around the
vertex-average point of the face, exactly the geometry of myehur, and the order of the nodes does not matter.

For 'nativeMesh' (and older solvers) the writer rotates the node list of every face (the winding is kept) so that the
fan from the first node best reproduces the vertex-average triangulation (`best_fan_start`).  This is a mitigation, not
a cure: on a 6:1 spheroid with y+ = 1 it took the number of negative-volume cells from 297 to 0 at 55k cells, but
coarser-level meshes (130k cells) still had one negative cell and first-node-fan volume errors of 1% (median) to 100%
(worst cell).  Use 'myehurMesh'.

Splitting the big faces into several was tried and rejected: sub-faces of a wall face have centroids and normals that
do not describe the cell, wall distances become wrong by 10-100 first-cell heights.
"""

from __future__ import annotations
import os
import warnings
import numpy as np
from .openfoam import order_mesh_faces


def _patch_type(name):
    return "wall" if name == "wall" else "pressure"


# --------------------------------------------------------------------------- #
#  ParaView templates for the VTK writer of freeCappuccino (src/io/writefiles.f90)
# --------------------------------------------------------------------------- #
VTK_POLYHEDRON = 42


def _w_ints(f, vals, per_line=12):
    """ASCII integers, `per_line` per line (the freeCappuccino writer reads template lines of < 200 characters)."""
    for i in range(0, len(vals), per_line):
        f.write("          " + " ".join(map(str, vals[i:i + per_line])) + "\n")


def _w_points(f, pts):
    f.write('        <DataArray type="Float64" Name="Points" NumberOfComponents="3" format="ascii">\n')
    f.write("\n".join(f"          {p[0]:.12g} {p[1]:.12g} {p[2]:.12g}" for p in pts))
    f.write("\n        </DataArray>\n")


def write_vtk_templates(casedir, pts, faces, owner, neigh, n_internal, patch_ranges, n_cells=None):
    """Write <casedir>/vtk/mesh/mesh_0_0.vtu (VTK_POLYHEDRON cells) and mesh_<ib>_0.vtp (one per boundary patch).

    The solver copies the first 4 lines of the .vtu / 6 lines of the .vtp, inserts the field arrays, and copies the
    rest, so the layout is the one of examples/coupledPU/vtkmesh.py of freeCappuccino (hexahedra) with polyhedral
    cells.  `faces`, `owner`, `neigh` are 0-based and in the written order (pieces of split faces included).
    """
    out = os.path.join(casedir, "vtk", "mesh")
    os.makedirs(out, exist_ok=True)
    pts = np.asarray(pts)
    if n_cells is None:
        n_cells = max(max(owner), max(neigh) if len(neigh) else 0) + 1
    cf = [[] for _ in range(n_cells)]
    for i, fc in enumerate(faces):
        cf[owner[i]].append(fc)                   # outward from the owner
        if i < n_internal:
            cf[neigh[i]].append(fc[::-1])         # reversed for the neighbour: outward again
    with open(os.path.join(out, "mesh_0_0.vtu"), "w") as f:
        f.write('<VTKFile type="UnstructuredGrid" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n')
        f.write('  <UnstructuredGrid>\n')
        f.write(f'    <Piece NumberOfPoints="{len(pts)}" NumberOfCells="{n_cells}">\n')
        f.write('      <PointData>\n      </PointData>\n      <CellData>\n      </CellData>\n')
        f.write('      <Points>\n')
        _w_points(f, pts)
        f.write('      </Points>\n      <Cells>\n')
        f.write('        <DataArray type="Int64" IdType="1" Name="connectivity" format="ascii">\n')
        offs, off = [], 0
        for fl in cf:
            nodes = sorted({v for fc in fl for v in fc})
            _w_ints(f, nodes)
            off += len(nodes); offs.append(off)
        f.write('        </DataArray>\n        <DataArray type="Int64" IdType="1" Name="offsets" format="ascii">\n')
        _w_ints(f, offs)
        f.write('        </DataArray>\n        <DataArray type="UInt8" Name="types" format="ascii">\n')
        _w_ints(f, [VTK_POLYHEDRON] * n_cells, 20)
        f.write('        </DataArray>\n')
        f.write('        <DataArray type="Int64" IdType="1" Name="faces" format="ascii">\n')
        foffs, off = [], 0
        for fl in cf:
            rec = [len(fl)]
            for fc in fl:
                rec.append(len(fc)); rec.extend(fc)
            _w_ints(f, rec)
            off += len(rec); foffs.append(off)
        f.write('        </DataArray>\n        <DataArray type="Int64" IdType="1" Name="faceoffsets" format="ascii">\n')
        _w_ints(f, foffs)
        f.write('        </DataArray>\n      </Cells>\n    </Piece>\n  </UnstructuredGrid>\n</VTKFile>\n')

    empty = ('      <%s>\n'
             '        <DataArray type="Int64" IdType="1" Name="connectivity" format="ascii">\n        </DataArray>\n'
             '        <DataArray type="Int64" IdType="1" Name="offsets" format="ascii">\n        </DataArray>\n'
             '      </%s>\n')
    for ib, (name, nf, sf) in enumerate(patch_ranges, 1):
        rf = faces[sf:sf + nf]
        used = sorted({v for fc in rf for v in fc})
        loc = {v: i for i, v in enumerate(used)}
        with open(os.path.join(out, f"mesh_{ib}_0.vtp"), "w") as f:
            f.write('<VTKFile type="PolyData" version="1.0" byte_order="LittleEndian" header_type="UInt64">\n')
            f.write('  <PolyData>\n')
            f.write(f'    <Piece NumberOfPoints="{len(used)}" NumberOfVerts="0" NumberOfLines="0" NumberOfStrips="0" '
                    f'NumberOfPolys="{len(rf)}">\n')
            f.write('      <PointData>\n      </PointData>\n      <CellData>\n')
            f.write('      </CellData>\n      <Points>\n')
            _w_points(f, pts[used])
            f.write('      </Points>\n')
            for tag in ("Verts", "Lines", "Strips"):
                f.write(empty % (tag, tag))
            f.write('      <Polys>\n        <DataArray type="Int64" IdType="1" Name="connectivity" format="ascii">\n')
            for fc in rf:
                _w_ints(f, [loc[v] for v in fc])
            f.write('        </DataArray>\n        <DataArray type="Int64" IdType="1" Name="offsets" format="ascii">\n')
            offs, off = [], 0
            for fc in rf:
                off += len(fc); offs.append(off)
            _w_ints(f, offs)
            f.write('        </DataArray>\n      </Polys>\n    </Piece>\n  </PolyData>\n</VTKFile>\n')


def best_fan_start(pts, faces):
    """For every face the rotation of its node list for which the fan from the first node has the face centroid
    closest to the one of the vertex-average fan (the myehur geometry).  Returns (rotation per face, remaining centroid
    deviation per face)."""
    start = np.zeros(len(faces), dtype=np.int64)
    dev_out = np.zeros(len(faces))
    by_n = {}
    for k, f in enumerate(faces):
        if len(f) > 3:
            by_n.setdefault(len(f), []).append(k)
    for n, ids in by_n.items():
        ids = np.asarray(ids)
        V = pts[np.array([faces[k] for k in ids])]                       # (F, n, 3)
        c = V.mean(axis=1, keepdims=True)
        tn = 0.5 * np.cross(V - c, np.roll(V, -1, axis=1) - c)
        ta = np.linalg.norm(tn, axis=2)
        Cavg = (((V + np.roll(V, -1, axis=1) + c) / 3.0) * ta[..., None]).sum(1) / np.maximum(ta.sum(1), 1e-300)[:, None]
        best = np.full(len(ids), np.inf)
        bs = np.zeros(len(ids), dtype=np.int64)
        for r in range(n):
            R = np.roll(V, -r, axis=1)
            a0, b0, c0 = R[:, :1, :], R[:, 1:n - 1, :], R[:, 2:n, :]
            tn = 0.5 * np.cross(b0 - a0, c0 - a0)
            ta = np.linalg.norm(tn, axis=2)
            C = (((a0 + b0 + c0) / 3.0) * ta[..., None]).sum(1) / np.maximum(ta.sum(1), 1e-300)[:, None]
            dev = np.linalg.norm(C - Cavg, axis=1)
            m = dev < best
            best[m] = dev[m]; bs[m] = r
        start[ids] = bs
        dev_out[ids] = best
    return start, dev_out


def write_freecappuccino(mesh, casedir, patch_types=None, vtk_templates=False):
    """Write `mesh` in freeCappuccino native format (see the module docstring for the conventions).

    Every face is rotated to the first node that makes the solver's first-node fan best reproduce myehur's geometry.
    vtk_templates: also write vtk/mesh/mesh_0_0.vtu and mesh_<ib>_0.vtp, needed by the VTK output of the solver.
    """
    pm = os.path.join(casedir, "polyMesh")
    os.makedirs(pm, exist_ok=True)
    patch_types = patch_types or {}

    od = order_mesh_faces(mesh)
    order = od["order"]; owner = od["owner"]; neigh = od["neigh"]
    faces = od["faces"]; n_internal = od["n_internal"]
    patch_ranges = od["patch_ranges"]

    pts = np.asarray(mesh.points)
    start, _ = best_fan_start(pts, [faces[fi] for fi in order])
    rot = {}
    for pos, fi in enumerate(order):
        r = int(start[pos])
        if r:
            f = faces[fi]
            rot[fi] = f[r:] + f[:r]
    for fi, f in rot.items():
        faces[fi] = f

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
            f.write(f"{name} {typ} {nfaces} {sface}\n")   # startFace 0-based (reader: iface = startFace + i)

    with open(os.path.join(pm, "size"), "w") as f:
        f.write(f"{n_nodes}\n{n_cells}\n{n_internal}\n{n_bnd}\n{n_faces}\n")

    if vtk_templates:
        write_vtk_templates(casedir, pts, [faces[fi] for fi in order], [int(owner[fi]) for fi in order],
                            [int(neigh[fi]) for fi in order[:n_internal]], n_internal, patch_ranges, n_cells=n_cells)

    if max_face > 6:
        warnings.warn(
            f"This mesh has faces with up to {max_face} nodes: use a freeCappuccino with mesh_format = 'myehurMesh'.")

    return dict(casedir=casedir, n_faces=n_faces, n_internal=n_internal,
                n_boundary=n_bnd, max_face_nodes=max_face,
                nomax_ok=(max_face <= 6),
                patches=[(n, c) for n, c, _ in patch_ranges])
