"""
prisms.py  (Phase 2, refined at Phase 3)
========================================
Grow body-fitted boundary layers by extruding the wall through a geometrically
graded stack of layers, producing conformal prismatic polyhedra.

Node scheme (refined so the cap matches the tet-core dual at Phase 5):
  * the primal vertices are swept along smoothed vertex normals to every level:
        Xv[l, v] = V[v] + sign * off[l] * n_v
  * the dual nodes at each level are derived from the swept vertices:
        EM(l, e) = midpoint of the swept endpoints of edge e
        TC(l, t) = centroid of the swept vertices of triangle t
    so the dual polygonal surface at level l is exactly the median dual of the
    swept triangulation at that level.

Consequence: the wall (level 0) is the median dual of the input surface, and the
cap (level N) is the median dual of the swept primal triangulation whose
vertices/faces we also hand to the tet core.  The core's own median-dual
boundary is therefore identical to the prism caps - conformal by construction.

Faces are oriented owner->neighbour at construction; the block is watertight and
every cell has positive volume (thickness auto-backed-off in tight concavities).
"""

from __future__ import annotations
import numpy as np
from .mesh import PolyMesh


def _grading_offsets(n_layers, ratio, total_thickness=None, first_layer=None):
    if first_layer is None and total_thickness is None:
        raise ValueError("give total_thickness or first_layer")
    if ratio == 1.0:
        if first_layer is None:
            first_layer = total_thickness / n_layers
        off = np.array([first_layer * i for i in range(n_layers + 1)])
    else:
        if first_layer is None:
            first_layer = total_thickness * (ratio - 1.0) / (ratio ** n_layers - 1.0)
        off = np.array([first_layer * (ratio ** i - 1.0) / (ratio - 1.0)
                        for i in range(n_layers + 1)])
    return off


def _inside_surface(p, V, F):
    tri = V[F]; v0 = tri[:, 0]; e1 = tri[:, 1] - v0; e2 = tri[:, 2] - v0
    d = np.array([1.0, 0.0, 0.0]); pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14; inv = np.zeros_like(det); inv[ok] = 1.0 / det[ok]
    tvec = p - v0
    u = np.einsum("ij,ij->i", tvec, pv) * inv
    qv = np.cross(tvec, e1); vv = (qv @ d) * inv
    t = np.einsum("ij,ij->i", e2, qv) * inv
    hit = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 1e-9)
    return (np.count_nonzero(hit) % 2) == 1


def _solid_interior_points(s):
    """One point strictly inside each body (robust per-component hole markers).

    A wall vertex nudged inward along -normal lands in the solid for outer and
    hole walls alike; parity ray-casting against the whole surface identifies
    'inside any body'.  Returns one point per connected component."""
    diag = float(np.linalg.norm(s.V.max(0) - s.V.min(0)))
    delta = 1e-3 * diag
    comp = s.components
    pts = []
    for c in range(s.n_components):
        vids = np.where(comp == c)[0]
        found = None
        for i in vids[:: max(1, len(vids) // 200)]:
            p = s.V[i] - delta * s.vnormals[i]
            if _inside_surface(p, s.V, s.F):
                found = p; break
        pts.append(found if found is not None else s.V[vids].mean(0))
    return pts


def _smoothed_vertex_normals(s, passes):
    vn = s.vnormals.copy()
    adj = [[] for _ in range(len(s.V))]
    for a, b in s.edges:
        adj[a].append(b); adj[b].append(a)
    for _ in range(passes):
        new = vn.copy()
        for i, nb in enumerate(adj):
            if nb:
                new[i] = vn[i] + vn[nb].sum(axis=0)
        ln = np.linalg.norm(new, axis=1); ln[ln == 0] = 1.0
        vn = new / ln[:, None]
    return vn


def _ring_nodes(s, v, nE):
    ring, _ = s.rings[v]
    return [(nE + idx if kind == "T" else idx) for kind, idx in ring]


def _levels_positions(s, off, sign, vn, nE):
    N = len(off) - 1
    Xv = s.V[None] + sign * off[:, None, None] * vn[None]
    a, b = s.edges[:, 0], s.edges[:, 1]
    nNodes = nE + len(s.F)
    X = np.empty((N + 1, nNodes, 3))
    X[:, :nE] = 0.5 * (Xv[:, a] + Xv[:, b])
    X[:, nE:] = Xv[:, s.F].mean(axis=2)
    return X, Xv


def _build(s, off, sign, vn, nE):
    N = len(off) - 1
    X, Xv = _levels_positions(s, off, sign, vn, nE)     # X: (N+1, nNodes, 3)
    nNodes = X.shape[1]
    points = X.reshape(-1, 3)

    def pid(l, node):
        return l * nNodes + node

    def cid(v, l):
        return v * N + l

    ring_cache = {v: _ring_nodes(s, v, nE) for v in range(len(s.V))
                  if s.rings[v] is not None and s.rings[v][1]}

    Ccen = np.zeros((len(s.V) * N, 3))
    for v, ring in ring_cache.items():
        rn = np.array(ring)
        for l in range(N):
            Ccen[cid(v, l)] = 0.5 * (X[l, rn].mean(0) + X[l + 1, rn].mean(0))

    faces = []; owners = []; neighs = []; patches = []; refs = []

    def push(ids, o, n, p, ref):
        faces.append(ids); owners.append(o); neighs.append(n)
        patches.append(p); refs.append(ref)

    # top/bottom dual-polygon faces, per vertex per level
    for v, ring in ring_cache.items():
        cen = X[:, ring].mean(axis=1)                   # (N+1,3) ring centroids
        for l in range(N + 1):
            ids = [pid(l, rn) for rn in ring]
            if l == 0:
                o = cid(v, 0); push(ids, o, -1, "wall", cen[0] - Ccen[o])
            elif l == N:
                o = cid(v, N - 1); push(ids, o, -1, "cap", cen[N] - Ccen[o])
            else:
                o, ne = cid(v, l - 1), cid(v, l)
                push(ids, o, ne, "internal", Ccen[ne] - Ccen[o])

    # side faces, per edge per level
    for e, (a, b) in enumerate(s.edges):
        efaces = s.edge_faces[e]
        if a > b:
            a, b = b, a
        if len(efaces) == 2:
            t1, t2 = efaces
            for l in range(N):
                ids = [pid(l, nE + t1), pid(l, e), pid(l, nE + t2),
                       pid(l + 1, nE + t2), pid(l + 1, e), pid(l + 1, nE + t1)]
                o, ne = cid(a, l), cid(b, l)
                push(ids, o, ne, "internal", Ccen[ne] - Ccen[o])
        else:
            t1 = efaces[0]
            for l in range(N):
                ids = [pid(l, nE + t1), pid(l, e), pid(l + 1, e), pid(l + 1, nE + t1)]
                o = cid(a, l)
                push(ids, o, -1, "side", points[ids].mean(0) - Ccen[o])

    # batched orientation owner->neighbour / outward
    from .accel import batched_face_geometry
    areas, _ = batched_face_geometry(points, faces)
    refs = np.asarray(refs)
    flip = np.einsum("ij,ij->i", areas, refs) < 0
    for fi in np.where(flip)[0]:
        faces[fi] = faces[fi][::-1]

    m = PolyMesh()
    m.new_cells(len(s.V) * N)
    m.points = points
    m.faces = faces
    m.owner = np.asarray(owners, dtype=np.int64)
    m.neighbour = np.asarray(neighs, dtype=np.int64)
    m.patch = patches
    return m, Xv


def build_layer_block(surface, n_layers=12, ratio=1.2, total_thickness=None,
                      first_layer=None, grow="outward", smooth_passes=5,
                      max_backoff=8, snap=False, verbose=False):
    """Return (mesh, cap, meta) for the boundary-layer block.

    snap: if True, project the wall dual-polygon corners onto the true source
    surface (CAD for STEP, triangulation for STL). The displacement tapers
    linearly to zero by the cap, so the core interface is untouched, and is
    clamped to the first-layer thickness so the near-wall cells cannot invert.
    """
    s = surface
    if total_thickness is None and first_layer is None:
        Lmed = float(np.median(np.linalg.norm(
            s.V[s.edges[:, 0]] - s.V[s.edges[:, 1]], axis=1)))
        total_thickness = 0.4 * Lmed
    sign = +1.0 if grow == "outward" else -1.0
    nE = len(s.edges)
    vn = _smoothed_vertex_normals(s, smooth_passes)

    off_full = _grading_offsets(n_layers, ratio, total_thickness, first_layer)
    scale = 1.0
    for attempt in range(max_backoff):
        off = off_full * scale
        m, Xv = _build(s, off, sign, vn, nE)
        vol, closure = m.cell_volumes_and_closure()
        ok = bool((vol > 0).all() and np.abs(closure).max() < 1e-9)
        if verbose:
            print(f"  attempt {attempt}: scale={scale:.3f} "
                  f"min_vol={vol.min():.2e} closure={np.abs(closure).max():.1e} ok={ok}")
        if ok:
            break
        scale *= 0.6

    snap_meta = dict(applied=False)
    if snap:
        snap_meta = _apply_snap(s, m, n_layers)
        vol, closure = m.cell_volumes_and_closure()

    meta = dict(n_layers=n_layers, ratio=ratio, grow=grow,
                total_thickness=float(off[-1]), first_layer=float(off[1]),
                thickness_scale=scale, min_volume=float(vol.min()),
                max_closure=float(np.abs(closure).max()), snap=snap_meta)

    ipts = _solid_interior_points(s)
    cap = dict(nodes=Xv[-1].copy(), tris=s.F.copy(),
               interior_points=ipts, interior_point=ipts[0],
               n_bodies=s.n_components, grow=grow, sign=sign)
    return m, cap, meta


def _apply_snap(s, m, n_layers):
    """Snap wall dual corners onto the surface, tapered to zero at the cap."""
    from .snap import snap_surface
    N = n_layers
    nNodes = m.points.shape[0] // (N + 1)
    X = m.points.reshape(N + 1, nNodes, 3)
    layer1 = np.linalg.norm(X[1] - X[0], axis=1)
    # linear taper spreads the wall move over N layers, so each layer only
    # shrinks by |disp|/N; the safe bound is ~N * first-layer thickness.
    max_disp = 0.9 * N * np.maximum(layer1, 1e-12)
    snapped = snap_surface(s, X[0].copy(), max_disp)
    disp = snapped - X[0]
    taper = 1.0 - np.arange(N + 1) / N                       # 1 at wall, 0 at cap
    for _ in range(5):
        Xn = X + taper[:, None, None] * disp[None, :, :]
        m.points = Xn.reshape(-1, 3)
        vol, _ = m.cell_volumes_and_closure()
        if (vol > 0).all():
            break
        disp *= 0.5                                          # damp if a cell inverted
    return dict(applied=True,
                max_disp=float(np.linalg.norm(disp, axis=1).max()),
                mean_disp=float(np.linalg.norm(disp, axis=1).mean()))
