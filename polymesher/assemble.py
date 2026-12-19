"""
assemble.py  (Phase 5)
======================
Stitch the boundary-layer prism block and the polyhedral core into a single
watertight `PolyMesh`, welding the cap interface.

The weld is exact.  The prism cap face for wall-vertex v is the median-dual
polygon of the swept cap at v, whose corners are the swept-edge midpoints
0.5*(Xv[a]+Xv[b]) and swept-triangle centroids mean(Xv[tri]).  The core's cap
boundary for the same vertex is built from the identical points (M(v,x)=same
midpoint, C(f)=same centroid).  So the prism cap polygon and the core cap cell's
cap-side boundary are the *same polygon*: we drop the core's cap sub-quads, keep
the single prism-cap polygon, and re-label it internal with the prism cell as
owner and the matching core cell as neighbour.

Shared interface points (cap edge midpoints and triangle centroids) are bit-
identical in the two sub-meshes, so a coordinate-keyed point merge fuses them and
no T-junctions appear.  The result is validated by closure and by
volume = prism volume + core volume.
"""

from __future__ import annotations
import numpy as np
from scipy.spatial import cKDTree
from .mesh import PolyMesh
from .accel import weld_points


def assemble_hybrid(block, cap, core, dual, verbose=False):
    nP = block.n_cells
    ncap = cap.get("n_wall_verts", len(cap["nodes"]))   # vertices that carry prism stacks
    N = nP // ncap                                   # layers per wall vertex
    cap2core = cKDTree(core["nodes"]).query(cap["nodes"][:ncap])[1]   # cap vert -> core cell

    Bp = np.asarray(block.points)
    Cp = np.asarray(dual.points)

    # gather faces (skipping the cap on both sides; prism cap becomes the weld)
    face_coords = []          # list of (k,3) vertex-coordinate blocks
    face_sizes = []
    owners = []; neighs = []; patches = []

    def push(vcoords, o, n, p):
        face_coords.append(vcoords); face_sizes.append(len(vcoords))
        owners.append(o); neighs.append(n); patches.append(p)

    weld_pending = []                                 # (slot, prism_owner, core_cell)
    for fi, verts in enumerate(block.faces):
        pat = block.patch[fi]
        coords = Bp[verts]
        if pat == "cap":
            v = int(block.owner[fi]) // N
            weld_pending.append(len(owners))
            push(coords, int(block.owner[fi]), nP + int(cap2core[v]), "internal")
        else:
            push(coords, int(block.owner[fi]), int(block.neighbour[fi]), pat)

    for fi, verts in enumerate(dual.faces):
        pat = dual.patch[fi]
        if pat == "cap":
            continue
        o = nP + int(dual.owner[fi])
        n = int(dual.neighbour[fi]); n = -1 if n < 0 else nP + n
        push(Cp[verts], o, n, pat)

    # single vectorised weld of every face vertex
    allcoords = np.concatenate(face_coords, axis=0)
    tol = 1e-9 * (allcoords.max(0) - allcoords.min(0)).max()
    pts, inv = weld_points(allcoords, tol)

    M = PolyMesh()
    M.new_cells(nP + dual.n_cells)
    M.points = pts
    offs = np.empty(len(face_sizes) + 1, dtype=np.int64)
    offs[0] = 0; np.cumsum(np.asarray(face_sizes), out=offs[1:])
    M.faces = [list(inv[offs[i]:offs[i + 1]]) for i in range(len(face_sizes))]
    M.owner = np.asarray(owners, dtype=np.int64)
    M.neighbour = np.asarray(neighs, dtype=np.int64)
    M.patch = patches

    # orient welded faces owner->neighbour using cell centroids
    from .quality import cell_centroids
    cc = cell_centroids(M)
    areas, _ = M.face_geometry()
    for fi in weld_pending:
        o, n = M.owner[fi], M.neighbour[fi]
        if np.dot(areas[fi], cc[n] - cc[o]) < 0:
            M.faces[fi] = M.faces[fi][::-1]

    if verbose:
        st = M.stats()
        print("assembled:", {k: st[k] for k in
              ("n_points", "n_cells", "n_faces", "n_internal", "n_nonpositive",
               "max_closure")})
    return M
