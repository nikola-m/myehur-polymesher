"""
dual.py  (Phase 4)
==================
Build the polyhedral (median / barycentric) dual of the tetrahedral core.

Every Delaunay vertex becomes one polyhedral cell; every interior Delaunay edge
becomes one internal face; the domain boundary is tiled by the boundary
vertices' dual polygons.

Dual nodes:
    G[t]  tetrahedron centroids
    C[f]  triangular-face centroids
    M[e]  edge midpoints           (used only to close boundary rings)

Interior face for edge (a,b): walk the ring of tets around the edge and emit the
polygon   [C(f0), G(t0), C(f1), G(t1), ...]   (face-centroid / tet-centroid
alternating).  This is the median-dual interface between cells a and b.

Why this is watertight even though that polygon is not the exact (cone-shaped)
sub-cell interface: a face's *vector area* A = 1/2 * closed-loop(r x dr) depends
only on its boundary curve.  The merged rim polygon has the same boundary as the
union of the per-tet sub-faces, hence the same vector area - so the per-cell sum
of face-area vectors (the closure) is identical to the exact partition's, i.e.
exactly zero.  (Cell volumes differ negligibly from the exact median-dual and
remain those of a valid polyhedron.)

Boundary:
    * cap vertices  -> one merged median-dual ring polygon per vertex (patch
      'cap').  Built exactly like the Phase-2 prism caps, so the two match 1:1.
    * box vertices  -> the exact per-(triangle,vertex) quads (patch = box side),
      which cleanly handle box edges/corners without special-casing.

The dual tiles the same region as the tets, so the total dual volume equals the
total tet volume - a strong global check, on top of per-cell closure.
"""

from __future__ import annotations
import numpy as np
from collections import defaultdict
from .mesh import PolyMesh

_TET_FACES = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
_TET_EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def _build_maps(V, T):
    tet_faces = []
    face_tets = defaultdict(list)
    for ti, tet in enumerate(T):
        fs = [tuple(sorted((int(tet[i]), int(tet[j]), int(tet[k]))))
              for (i, j, k) in _TET_FACES]
        tet_faces.append(fs)
        for f in fs:
            face_tets[f].append(ti)
    edges = set()
    for tet in T:
        for i, j in _TET_EDGES:
            a, b = int(tet[i]), int(tet[j])
            edges.add((a, b) if a < b else (b, a))
    G = V[T].mean(axis=1)
    return tet_faces, face_tets, edges, G


def _ring_around_edge(e, faces_of_edge, face_tets, tet_faces):
    """Ordered [('C',f),('G',t),...] around edge e; plus closed flag."""
    faces = list(faces_of_edge)
    bnd = [f for f in faces if len(face_tets[f]) == 1]
    interior = (len(bnd) == 0)
    start_f = faces[0] if interior else bnd[0]
    f = start_f
    cur = face_tets[f][0]
    ring = [("C", f)]
    seen = set()
    eset = set(e)
    while True:
        ring.append(("G", cur))
        seen.add(cur)
        two = [ff for ff in tet_faces[cur] if eset <= set(ff)]
        nf = two[0] if two[1] == f else two[1]
        nxt = [tt for tt in face_tets[nf] if tt != cur]
        if not nxt:                      # hit the other boundary face
            ring.append(("C", nf))
            return ring, False
        if interior and nf == start_f:   # closed the loop
            return ring, True
        ring.append(("C", nf))
        f = nf; cur = nxt[0]


def _tet_circumcenters(V, T):
    p0 = V[T[:, 0]]; a1 = V[T[:, 1]] - p0; a2 = V[T[:, 2]] - p0; a3 = V[T[:, 3]] - p0
    M = np.stack([a1, a2, a3], axis=1)                       # rows a1,a2,a3
    b = 0.5 * np.stack([(a1 * a1).sum(1), (a2 * a2).sum(1), (a3 * a3).sum(1)], axis=1)
    try:
        x = np.linalg.solve(M, b[..., None])[..., 0]
    except np.linalg.LinAlgError:
        x = np.array([np.linalg.lstsq(M[i], b[i], rcond=None)[0] for i in range(len(T))])
    return p0 + x


def _tet_bary_ok(V, T, cc, tol=0.0):
    """True where cc lies inside its tet (all barycentric coords in [-tol,1+tol])."""
    p0 = V[T[:, 0]]
    Mc = np.stack([V[T[:, 1]] - p0, V[T[:, 2]] - p0, V[T[:, 3]] - p0], axis=2)  # cols
    rhs = (cc - p0)[..., None]
    lam = np.linalg.solve(Mc, rhs)[..., 0]
    l0 = 1.0 - lam.sum(1)
    allc = np.concatenate([lam, l0[:, None]], axis=1)
    return (allc >= -tol).all(1) & (allc <= 1 + tol).all(1)


def _tri_circumcenters(P):
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    ab = b - a; ac = c - a
    n = np.cross(ab, ac)
    n2 = (n * n).sum(1)
    n2 = np.where(n2 < 1e-30, 1.0, n2)
    num = np.cross((ab * ab).sum(1)[:, None] * ac - (ac * ac).sum(1)[:, None] * ab, n)
    return a + num / (2.0 * n2[:, None])


def _tri_bary_ok(P, cc, tol=0.0):
    a, b, c = P[:, 0], P[:, 1], P[:, 2]
    v0 = b - a; v1 = c - a; v2 = cc - a
    d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
    d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-30, 1.0, den)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    u = 1.0 - v - w
    return (u >= -tol) & (v >= -tol) & (w >= -tol) & (u <= 1 + tol) & (v <= 1 + tol) & (w <= 1 + tol)


def build_dual(core, dual_type="median", smooth_iters=0, verbose=False):
    V = np.asarray(core["nodes"], dtype=np.float64)
    T = np.asarray(core["tets"], dtype=np.int64)
    bnd_faces = core["boundary_faces"]
    bnd_patch = np.asarray(core["boundary_patch"], dtype=object)

    tet_faces, face_tets, edges, G = _build_maps(V, T)
    edge_faces = defaultdict(set)
    for f in face_tets:
        a, b, c = f
        for e in ((a, b), (a, c), (b, c)):
            edge_faces[(e[0], e[1]) if e[0] < e[1] else (e[1], e[0])].add(f)

    # ---- global node indices: [ G | C | M | V ] (no per-point dict) -------- #
    face_list = list(face_tets.keys())
    cidx = {f: i for i, f in enumerate(face_list)}
    edge_list = list(edge_faces.keys())
    midx = {e: i for i, e in enumerate(edge_list)}
    nT, nF, nE, nV = len(T), len(face_list), len(edge_list), len(V)
    oC, oM, oV = nT, nT + nF, nT + nF + nE

    G_cen = G
    C_cen = np.array([V[list(f)].mean(0) for f in face_list]) if nF else np.zeros((0, 3))
    M_cen = np.array([0.5 * (V[a] + V[b]) for (a, b) in edge_list]) if nE else np.zeros((0, 3))

    # positions depend on dual_type; boundary face-centroids stay centroids so the
    # cap median-dual (and the prism weld) is untouched.
    face_is_bnd = np.array([len(face_tets[f]) == 1 for f in face_list])
    Gc, Cc = G_cen.copy(), C_cen.copy()
    n_fallback = 0
    if dual_type == "circumcenter":
        ccG = _tet_circumcenters(V, T)
        okG = _tet_bary_ok(V, T, ccG)
        Gc = np.where(okG[:, None], ccG, G_cen)
        Pface = np.array([V[list(f)] for f in face_list]) if nF else np.zeros((0, 3, 3))
        if nF:
            ccC = _tri_circumcenters(Pface)
            okC = _tri_bary_ok(Pface, ccC) & ~face_is_bnd
            Cc = np.where(okC[:, None], ccC, C_cen)
        n_fallback = int((~okG).sum())
    elif dual_type != "median":
        raise ValueError("dual_type must be 'median' or 'circumcenter'")

    def assemble_points(Gp, Cp):
        return np.vstack([Gp, Cp, M_cen, V])

    points = assemble_points(Gc, Cc)

    faces = []; owners = []; neighs = []; patches = []; refs = []

    def gidx(kind, i):
        if kind == "G":
            return i
        if kind == "C":
            return oC + cidx[i]
        if kind == "M":
            return oM + midx[i]
        return oV + i               # V

    # ---- interior faces: one per edge ------------------------------------- #
    for (a, b) in edges:
        ring, closed = _ring_around_edge((a, b), edge_faces[(a, b)],
                                         face_tets, tet_faces)
        ids = [gidx(k, i) for k, i in ring]
        if not closed:
            ids.append(oM + midx[(a, b)])
        faces.append(ids); owners.append(a); neighs.append(b)
        patches.append("internal"); refs.append(V[b] - V[a])

    # ---- boundary faces: exact sub-quads [v, M_vx, C_f, M_vy] -------------- #
    for f, p in zip(bnd_faces, bnd_patch):
        a, b, c = int(f[0]), int(f[1]), int(f[2])
        fkey = (min(a, b, c), a + b + c - min(a, b, c) - max(a, b, c), max(a, b, c))
        nrm = np.cross(V[b] - V[a], V[c] - V[a])
        for v, x, y in ((a, b, c), (b, c, a), (c, a, b)):
            ex = (v, x) if v < x else (x, v)
            ey = (v, y) if v < y else (y, v)
            faces.append([oV + v, oM + midx[ex], oC + cidx[fkey], oM + midx[ey]])
            owners.append(v); neighs.append(-1); patches.append(p); refs.append(nrm)

    # ---- orientation as a function of current node positions -------------- #
    from .accel import batched_face_geometry
    refs = np.asarray(refs)
    faces0 = [list(f) for f in faces]        # canonical (unflipped) topology

    def oriented(pts):
        ar, _ = batched_face_geometry(pts, faces0)
        fl = np.einsum("ij,ij->i", ar, refs) < 0
        return [faces0[i][::-1] if fl[i] else list(faces0[i])
                for i in range(len(faces0))], ar

    m = PolyMesh()
    m.new_cells(nV)
    m.owner = np.asarray(owners, dtype=np.int64)
    m.neighbour = np.asarray(neighs, dtype=np.int64)
    m.patch = patches

    def set_positions(pts):
        m.points = pts
        m.faces, _ = oriented(pts)

    set_positions(points)

    # ---- circumcenter: revert nodes touching any non-positive cell -------- #
    if dual_type == "circumcenter":
        negset = set()
        for _ in range(4):
            vol, _ = m.cell_volumes_and_closure()
            neg = np.where(vol <= 0)[0]
            if len(neg) == 0:
                break
            negset = set(int(x) for x in neg)
            tet_hit = np.array([any(int(x) in negset for x in tet) for tet in T])
            Gc[tet_hit] = G_cen[tet_hit]
            for fk, i in cidx.items():
                if not face_is_bnd[i] and (fk[0] in negset or fk[1] in negset or fk[2] in negset):
                    Cc[i] = C_cen[i]
            points = assemble_points(Gc, Cc)
            set_positions(points)

    # ---- optional Laplacian smoothing of interior nodes ------------------- #
    if smooth_iters > 0:
        pairs = []
        for f in faces0:
            for i in range(len(f)):
                pairs.append((f[i], f[(i + 1) % len(f)]))
        pairs = np.asarray(pairs, dtype=np.int64)
        free = np.zeros(len(points), dtype=bool)
        free[:nT] = True                                  # G nodes
        free[oC + np.where(~face_is_bnd)[0]] = True       # interior C nodes

        def neigh_mean(P):
            S = np.zeros_like(P); cnt = np.zeros(len(P))
            np.add.at(S, pairs[:, 0], P[pairs[:, 1]]); np.add.at(cnt, pairs[:, 0], 1.0)
            np.add.at(S, pairs[:, 1], P[pairs[:, 0]]); np.add.at(cnt, pairs[:, 1], 1.0)
            cnt[cnt == 0] = 1.0
            return S / cnt[:, None]

        w = 0.3
        for _ in range(smooth_iters):
            nm = neigh_mean(points)
            trial = points.copy()
            trial[free] = (1 - w) * points[free] + w * nm[free]
            m.points = trial; m.faces, _ = oriented(trial)
            vol, clo = m.cell_volumes_and_closure()
            if (vol > 0).all() and np.abs(clo).max() < 1e-9:
                points = trial
            else:
                set_positions(points)
                break
        set_positions(points)

    if verbose:
        st = m.stats()
        print(f"dual({dual_type}): cells={st['n_cells']} closure={st['max_closure']:.1e} "
              f"nonpos={st['n_nonpositive']} circ_fallback={n_fallback}")
    m._dual_type = dual_type
    m._circ_fallback = n_fallback
    return m
