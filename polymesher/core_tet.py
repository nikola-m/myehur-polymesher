"""
core_tet.py  (Phase 3)
======================
Tetrahedralise the fluid core that lies beyond the boundary-layer cap.

  external flow  (cap grown outward): the core is the region between the cap
                 (inner hole boundary) and the domain box (outer boundary).
                 PLC = box facets + cap facets, with a hole marker inside the cap.

  internal flow  (cap grown inward):  the core is simply the region enclosed by
                 the cap.  PLC = cap facets only.

We run tetgen with `nobisect` (-Y) so the cap triangulation is preserved exactly
(no Steiner points inserted on it).  That keeps the core's boundary vertices
equal to the cap vertices, which is what makes the Phase-5 hand-off conformal:
the median dual of the tet core, restricted to the cap, reproduces the prism
cap polygons one-for-one.

Returns node coordinates, tetrahedra, and a classification of the boundary
triangular faces into 'cap' and the six box sides.
"""

from __future__ import annotations
import numpy as np
import tetgen


def _box_surface(bmin, bmax, size):
    """Grid-triangulated box surface (outward), with shared edge points welded."""
    bmin = np.asarray(bmin, float); bmax = np.asarray(bmax, float)
    pts = {}

    def pid(p):
        key = tuple(np.round(p / (1e-9 + 1e-6 * (bmax - bmin).max())).astype(np.int64))
        i = pts.get(key)
        if i is None:
            i = len(pts); pts[key] = i; coords.append(p)
        return i

    coords = []
    tris = []
    for axis in range(3):
        u, w = [a for a in range(3) if a != axis]
        nu = max(2, int(np.ceil((bmax[u] - bmin[u]) / size)) + 1)
        nw = max(2, int(np.ceil((bmax[w] - bmin[w]) / size)) + 1)
        us = np.linspace(bmin[u], bmax[u], nu)
        ws = np.linspace(bmin[w], bmax[w], nw)
        for side, val in ((0, bmin[axis]), (1, bmax[axis])):
            grid = np.zeros((nu, nw), dtype=np.int64)
            for iu in range(nu):
                for iw in range(nw):
                    p = np.zeros(3); p[axis] = val; p[u] = us[iu]; p[w] = ws[iw]
                    grid[iu, iw] = pid(p)
            # outward orientation: +axis on max side, -axis on min side
            for iu in range(nu - 1):
                for iw in range(nw - 1):
                    a, b = grid[iu, iw], grid[iu + 1, iw]
                    c, d = grid[iu + 1, iw + 1], grid[iu, iw + 1]
                    quad = [a, b, c, d]
                    # normal of (a,b,c) should point along outward axis
                    P = np.array([coords[a], coords[b], coords[c]])
                    n = np.cross(P[1] - P[0], P[2] - P[0])
                    outward = 1.0 if side == 1 else -1.0
                    if n[axis] * outward < 0:
                        quad = quad[::-1]
                    tris.append([quad[0], quad[1], quad[2]])
                    tris.append([quad[0], quad[2], quad[3]])
    return np.array(coords, dtype=np.float64), np.array(tris, dtype=np.int64)


def _box_plc(bmin, bmax):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    P = np.array([[x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
                  [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
                 dtype=np.float64)
    quads = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    tris = []
    for a, b, c, d in quads:
        tris.append([a, b, c]); tris.append([a, c, d])
    return P, np.array(tris, dtype=np.int64)


def _points_inside_surface(pts, V, T):
    """Vectorised +x ray-cast parity test: which pts are inside surface (V,T)."""
    tri = V[T]
    v0 = tri[:, 0]; e1 = tri[:, 1] - v0; e2 = tri[:, 2] - v0
    d = np.array([1.0, 0.0, 0.0])
    pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14
    inv = np.zeros_like(det); inv[ok] = 1.0 / det[ok]
    inside = np.zeros(len(pts), dtype=bool)
    for i, p in enumerate(pts):
        tvec = p - v0
        u = np.einsum("ij,ij->i", tvec, pv) * inv
        qv = np.cross(tvec, e1)
        vv = (qv @ d) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 1e-9)
        inside[i] = (np.count_nonzero(hit) % 2) == 1
    return inside


def _grid_seeds(cap, bmin, bmax, region, spacing, backend="numpy"):
    """Fluid-side interior seed points spaced ~`spacing`, clear of the cap."""
    from scipy.spatial import cKDTree
    from .accel import inside_surface
    axes = [np.arange(lo + 0.5 * spacing, hi, spacing)
            for lo, hi in zip(bmin, bmax)]
    G = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    if len(G) == 0:
        return G
    inside = inside_surface(G, cap["nodes"], cap["tris"], backend=backend)
    keep = inside if region == "internal" else ~inside
    G = G[keep]
    kd = cKDTree(cap["nodes"])
    dd, _ = kd.query(G)
    return G[dd > 0.6 * spacing]


def _tet_volumes(V, T):
    a, b, c, d = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]], V[T[:, 3]]
    return np.einsum("ij,ij->i", b - a, np.cross(c - a, d - a)) / 6.0


def _boundary_faces(V, T):
    """Boundary triangular faces (belong to one tet), oriented outward."""
    from collections import defaultdict
    owner = {}
    for ti, tet in enumerate(T):
        vs = [int(x) for x in tet]
        for (i, j, k), o in [((0, 1, 2), 3), ((0, 1, 3), 2),
                             ((0, 2, 3), 1), ((1, 2, 3), 0)]:
            key = tuple(sorted((vs[i], vs[j], vs[k])))
            if key in owner:
                owner[key] = None
            else:
                owner[key] = (vs[i], vs[j], vs[k], vs[o])
    out = []
    for key, val in owner.items():
        if val is None:
            continue
        a, b, c, opp = val
        n = np.cross(V[b] - V[a], V[c] - V[a])
        if np.dot(n, V[a] - V[opp]) < 0:   # make normal point away from the tet
            a, c = c, a
        out.append((a, b, c))
    return np.array(out, dtype=np.int64)


def build_core_tets(cap, bbox=None, region=None, minratio=1.3,
                    core_size=None, box_size=None, mindihedral=10.0,
                    backend="auto", verbose=False):
    """Tetrahedralise the fluid core.

    `core_size` (optional): target interior edge length.  Because tetgen's
    volume refinement (-a) would split the cap under -Y, interior resolution is
    instead controlled by seeding fluid-side interior points at ~core_size
    spacing; -Y then preserves the cap exactly (no Steiner points on it).
    """
    region = region or ("external" if cap["grow"] == "outward" else "internal")
    capV = np.asarray(cap["nodes"], dtype=np.float64)
    capT = np.asarray(cap["tris"], dtype=np.int64)
    bmin = bmax = None

    if region == "external":
        if bbox is None:
            raise ValueError("external core needs a bounding box")
        bmin = np.asarray(bbox[0], float); bmax = np.asarray(bbox[1], float)
        if (capV.min(0) < bmin).any() or (capV.max(0) > bmax).any():
            raise ValueError("cap surface is not strictly inside the box")
        bsize = box_size or core_size or 0.25 * (bmax - bmin).max()
        boxP, boxT = _box_surface(bmin, bmax, bsize)
        P = np.vstack([boxP, capV])
        Tsurf = np.vstack([boxT, capT + len(boxP)])
    else:
        bmin, bmax = capV.min(0), capV.max(0)
        boxP = np.empty((0, 3)); P = capV.copy(); Tsurf = capT.copy()

    if core_size is not None:
        seeds = _grid_seeds(cap, bmin, bmax, region, core_size, backend=backend)
        if len(seeds):
            P = np.vstack([P, seeds])

    tg = tetgen.TetGen(P, Tsurf)
    if region == "external":
        for hp in cap.get("interior_points", [cap["interior_point"]]):
            tg.add_hole(list(hp))
    tg.tetrahedralize(plc=True, nobisect=True, quality=True,
                      minratio=minratio, mindihedral=mindihedral,
                      verbose=int(verbose))
    V = np.asarray(tg.node, dtype=np.float64)
    T = np.asarray(tg.elem, dtype=np.int64)

    # flip any inverted tets so all volumes are positive (orientation bookkeeping)
    vol = _tet_volumes(V, T)
    flip = vol < 0
    if flip.any():
        T[flip] = T[flip][:, [0, 1, 3, 2]]
        vol = np.abs(vol)

    # classify boundary faces
    bf = _boundary_faces(V, T)
    Pb = V[bf]
    tol = 1e-6 * (V.max(0) - V.min(0)).max()
    patch = np.array(["cap"] * len(bf), dtype=object)
    if region == "external":
        for name, axis, val in [("xmin", 0, bmin[0]), ("xmax", 0, bmax[0]),
                                ("ymin", 1, bmin[1]), ("ymax", 1, bmax[1]),
                                ("zmin", 2, bmin[2]), ("zmax", 2, bmax[2])]:
            on = np.all(np.abs(Pb[:, :, axis] - val) < tol, axis=1)
            patch[on] = name

    from collections import Counter
    result = dict(nodes=V, tets=T, tet_volumes=vol,
                  boundary_faces=bf, boundary_patch=patch,
                  region=region,
                  patch_counts=dict(Counter(patch.tolist())),
                  n_negative_tets=int((_tet_volumes(V, T) <= 0).sum()))
    return result


def write_tets_vtu(res, path):
    import meshio
    meshio.Mesh(res["nodes"], [("tetra", res["tets"])]).write(path)
    return path
