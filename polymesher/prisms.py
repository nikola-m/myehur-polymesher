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

Internal flow with openings (Upgrade 6)
---------------------------------------
If the surface carries 'open' regions (inlets / outlets, see geometry.assign_openings)
the prisms are built on the WALL triangles only:

  * the wall is an open surface whose boundary loops are the rims of the openings; the
    median-dual polygon of a rim vertex is [v] + its open ring, so every rim vertex gets
    a prism stack that is cut by the opening plane;
  * the rim vertices are swept inside the opening plane (sweep direction = wall normal
    projected on the plane, scaled so that the thickness normal to the wall is kept), so
    the layers end flat on the opening and nothing grows out of the opening itself;
  * the stack ends on the opening plane form a band of quads (patch = opening name);
    the rest of the opening is re-triangulated from the swept rim (planar, exact rim
    vertices) and becomes part of the cap given to the tetrahedral core.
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
    """Node ids (edge midpoints 0..nE-1, triangle centroids nE.., vertices nE+nT..) of the
    median-dual polygon of vertex v.  Open fans (boundary vertices of an open surface) are
    closed through the vertex itself."""
    ring, closed = s.rings[v]
    nodes = [(nE + idx if kind == "T" else idx) for kind, idx in ring]
    if not closed:
        nodes = [nE + len(s.F) + v] + nodes
    return nodes


def _levels_positions(s, off, sign, vn, nE):
    N = len(off) - 1
    Xv = s.V[None] + sign * off[:, None, None] * vn[None]
    a, b = s.edges[:, 0], s.edges[:, 1]
    nNodes = nE + len(s.F) + len(s.V)
    X = np.empty((N + 1, nNodes, 3))
    X[:, :nE] = 0.5 * (Xv[:, a] + Xv[:, b])
    X[:, nE:nE + len(s.F)] = Xv[:, s.F].mean(axis=2)
    X[:, nE + len(s.F):] = Xv
    return X, Xv


def _build(s, off, sign, vn, nE, junction=None):
    """Prism block over the vertices of `s`.  `junction[e]` = patch name of the boundary edges
    (edges of one triangle only) of an open surface: the ends of the stacks on the openings."""
    N = len(off) - 1
    X, Xv = _levels_positions(s, off, sign, vn, nE)     # X: (N+1, nNodes, 3)
    nNodes = X.shape[1]
    nT = len(s.F)
    points = X.reshape(-1, 3)

    def pid(l, node):
        return l * nNodes + node

    def cid(v, l):
        return v * N + l

    ring_cache = {v: _ring_nodes(s, v, nE) for v in range(len(s.V))
                  if s.rings[v] is not None and (s.rings[v][1] or junction is not None)}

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
            if junction is None:
                raise ValueError("open surface needs the junction patch names")
            t1 = efaces[0]
            for l in range(N):
                # interface between the stacks of a and b (the half of the dual line next to the triangle)
                ids = [pid(l, nE + t1), pid(l, e), pid(l + 1, e), pid(l + 1, nE + t1)]
                o, ne = cid(a, l), cid(b, l)
                push(ids, o, ne, "internal", Ccen[ne] - Ccen[o])
                # the rest of the dual line lies on the opening plane: boundary faces of both stacks
                for v in (a, b):
                    ids = [pid(l, nE + nT + v), pid(l, e), pid(l + 1, e), pid(l + 1, nE + nT + v)]
                    c = cid(v, l)
                    push(ids, c, -1, junction[e], points[ids].mean(0) - Ccen[c])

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


# --------------------------------------------------------------------------- #
#  internal flow with openings: wall-only prisms
# --------------------------------------------------------------------------- #
def _wall_submesh(s):
    """The wall triangles of `s` as an open Surface `ws` (vertices renumbered).

    Returns (ws, old_of_new, new_of_old, junction_vertex_region) where the last maps the new
    index of every rim vertex to the index of the opening region it touches."""
    from .geometry import Surface
    wm = s.wall_mask
    Fw = s.F[wm]
    used = np.unique(Fw)
    new_of_old = -np.ones(len(s.V), dtype=np.int64)
    new_of_old[used] = np.arange(len(used))
    ws = Surface(s.V[used], new_of_old[Fw], source=s.source, orient=False)
    ws.source_path = getattr(s, "source_path", "")
    tags = set(int(g) for g in s.group[wm] if g > 0)
    ws.snap_tags = tags if tags else None
    if ws.nonmanifold_verts:
        raise NotImplementedError(
            f"{len(ws.nonmanifold_verts)} wall vertices touch the wall in more than one fan "
            "(a wall that is pinched between two openings); give the openings more wall in between")
    vreg = {}
    for t in np.where(~wm)[0]:
        for v in s.F[t]:
            nv = new_of_old[v]
            if nv >= 0:
                vreg.setdefault(int(nv), set()).add(int(s.tri_region[t]))
    return ws, used, new_of_old, vreg


def _junction_setup(s, ws, new_of_old, vreg):
    """Rim bookkeeping for the open wall `ws`.

    Returns dict(vertex_plane = {ws vertex: (point, normal)},  edge_patch = {ws edge: opening name},
    loops = {region: [ws vertex loops]})."""
    from .openings import free_boundary_loops
    rim = [v for v in range(len(ws.V)) if ws.rings[v] is not None and not ws.rings[v][1]]
    vertex_plane = {}
    for v in rim:
        regs = vreg.get(v, set())
        if len(regs) != 1:
            raise NotImplementedError(
                f"wall vertex {v} touches {len(regs)} openings (a rim vertex shared by two openings "
                "or not bordering any opening); every rim vertex must border exactly one opening")
        r = s.regions[next(iter(regs))]
        vertex_plane[v] = (r["plane_point"], r["plane_normal"])
    edge_patch = {}
    for e, (a, b) in enumerate(ws.edges):
        if len(ws.edge_faces[e]) == 1:
            if a not in vertex_plane or b not in vertex_plane:
                raise ValueError("wall boundary edge is not on an opening: the fluid surface is not closed")
            ra = s.regions[next(iter(vreg[int(a)]))]; rb = s.regions[next(iter(vreg[int(b)]))]
            if ra["name"] != rb["name"]:
                raise NotImplementedError("a wall edge between two different openings")
            edge_patch[e] = ra["name"]
    loops = {}
    for ri in s.open_regions:
        Fo = s.F[s.tri_region == ri]
        loops[ri] = [new_of_old[L] for L in free_boundary_loops(Fo)]
        for L in loops[ri]:
            if (L < 0).any():
                raise ValueError(f"opening '{s.regions[ri]['name']}' touches the wall nowhere along part of its rim")
    return dict(vertex_plane=vertex_plane, edge_patch=edge_patch, loops=loops, rim=rim)


def _constrain_to_planes(vn, vertex_plane, min_cos=0.3):
    """Sweep directions of the rim vertices projected on their opening plane and rescaled so that the
    component along the wall normal stays 1 (layer thickness measured normal to the wall)."""
    vn = vn.copy()
    for v, (p, n) in vertex_plane.items():
        u = vn[v] - (vn[v] @ n) * n
        uu = float(u @ u)
        vn[v] = u / max(uu, min_cos * min_cos)
    return vn


def _plane_basis(n):
    h = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, h); u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def _openings_valid(s, junc, Xtop, area0, min_ratio=0.05):
    """The swept rims must still bound a proper planar region: positive area about the opening normal,
    not collapsed, not self-intersecting."""
    from .openings import polygon_is_simple, polygon_area_about
    for ri, loops in junc["loops"].items():
        n = s.regions[ri]["plane_normal"]
        u, w = _plane_basis(n)
        tot = 0.0
        for L in loops:
            P = Xtop[L]
            tot += polygon_area_about(P, n)
            if not polygon_is_simple(np.stack([P @ u, P @ w], axis=1)):
                return False
        if tot < min_ratio * area0[ri]:
            return False
    return True


def _triangulate_openings(s, ws, junc, Xtop, opening_size):
    """New planar triangulations of the open regions from the swept rims.

    Returns (extra_nodes, extra_tris, tri_patch): the nodes are appended after the len(ws.V) swept wall
    vertices; the triangles index the combined node list."""
    from .openings import triangulate_planar_region, polygon_area_about
    nW = len(ws.V)
    nodes = []; tris = []; names = []
    n_extra = 0
    for ri, loops in junc["loops"].items():
        reg = s.regions[ri]
        n = reg["plane_normal"]
        areas = [polygon_area_about(Xtop[L], n) for L in loops]
        order = np.argsort(areas)[::-1]                   # outer loop = largest positive area
        loops = [loops[i] for i in order]
        el = np.concatenate([np.linalg.norm(Xtop[np.roll(L, -1)] - Xtop[L], axis=1) for L in loops])
        h = opening_size or float(el.mean())
        pts, tr = triangulate_planar_region([Xtop[L] for L in loops], n, size_max=h)
        ids = np.concatenate([np.concatenate(loops), nW + n_extra + np.arange(len(pts) - sum(len(L) for L in loops))])
        nodes.append(pts[sum(len(L) for L in loops):])
        tris.append(ids[tr])
        names += [reg["name"]] * len(tr)
        n_extra += len(pts) - sum(len(L) for L in loops)
    nodes = np.vstack(nodes) if nodes else np.zeros((0, 3))
    tris = np.vstack(tris) if tris else np.zeros((0, 3), dtype=np.int64)
    return nodes, tris, names


def build_layer_block(surface, n_layers=12, ratio=1.2, total_thickness=None,
                      first_layer=None, grow="outward", smooth_passes=5,
                      max_backoff=8, snap=False, verbose=False, opening_size=None):
    """Return (mesh, cap, meta) for the boundary-layer block.

    snap: if True, project the wall dual-polygon corners onto the true source
    surface (CAD for STEP, triangulation for STL). The displacement tapers
    linearly to zero by the cap, so the core interface is untouched, and is
    clamped to the first-layer thickness so the near-wall cells cannot invert.

    If `surface` has open regions (inlets / outlets) only its wall triangles are inflated, the
    layers end flat on the openings (internal flow only, grow='inward').  `opening_size` is the
    target edge length of the new triangulation of the opening interior (default: the mean edge
    length of the swept rim).
    """
    s = surface
    opened = getattr(s, "has_openings", False)
    if opened and grow != "inward":
        raise ValueError("openings (inlets / outlets) are an internal-flow feature: use grow='inward'")
    if opened:
        ws, old_of_new, new_of_old, vreg = _wall_submesh(s)
        junc = _junction_setup(s, ws, new_of_old, vreg)
        sw = ws
    else:
        ws = junc = None
        sw = s
    if total_thickness is None and first_layer is None:
        Lmed = float(np.median(np.linalg.norm(
            sw.V[sw.edges[:, 0]] - sw.V[sw.edges[:, 1]], axis=1)))
        total_thickness = 0.4 * Lmed
    sign = +1.0 if grow == "outward" else -1.0
    nE = len(sw.edges)
    vn = _smoothed_vertex_normals(sw, smooth_passes)
    if opened:
        vn = _constrain_to_planes(vn, junc["vertex_plane"])
        area0 = {ri: s.regions[ri]["area"] for ri in junc["loops"]}

    off_full = _grading_offsets(n_layers, ratio, total_thickness, first_layer)
    scale = 1.0
    for attempt in range(max_backoff):
        off = off_full * scale
        m, Xv = _build(sw, off, sign, vn, nE, junction=None if not opened else
                       {e: nm for e, nm in junc["edge_patch"].items()})
        vol, closure = m.cell_volumes_and_closure()
        ok = bool((vol > 0).all() and np.abs(closure).max() < 1e-9)
        if ok and opened:
            ok = _openings_valid(s, junc, Xv[-1], area0)
        if verbose:
            print(f"  attempt {attempt}: scale={scale:.3f} "
                  f"min_vol={vol.min():.2e} closure={np.abs(closure).max():.1e} ok={ok}")
        if ok:
            break
        scale *= 0.6

    snap_meta = dict(applied=False)
    if snap:
        plane_n = None
        if opened:
            nT = len(sw.F)
            nNodes = nE + nT + len(sw.V)
            plane_n = np.zeros((nNodes, 3))
            for v, (pp, nn) in junc["vertex_plane"].items():
                plane_n[nE + nT + v] = nn
            for e, (a, b) in enumerate(sw.edges):
                if e in junc["edge_patch"]:
                    plane_n[e] = junc["vertex_plane"][int(a)][1]
        snap_meta = _apply_snap(sw, m, n_layers, plane_n=plane_n)
        vol, closure = m.cell_volumes_and_closure()

    meta = dict(n_layers=n_layers, ratio=ratio, grow=grow,
                total_thickness=float(off[-1]), first_layer=float(off[1]),
                thickness_scale=scale, min_volume=float(vol.min()),
                max_closure=float(np.abs(closure).max()), snap=snap_meta, valid=bool(ok))

    if opened:
        Xtop = Xv[-1].copy()
        nodes_x, tris_x, names_x = _triangulate_openings(s, ws, junc, Xtop, opening_size)
        cap_nodes = np.vstack([Xtop, nodes_x])
        cap_tris = np.vstack([ws.F, tris_x])
        tri_patch = np.array(["cap"] * len(ws.F) + names_x, dtype=object)
        meta["openings"] = {s.regions[ri]["name"] + f"#{ri}": dict(
            rim_vertices=int(sum(len(L) for L in loops)), area=float(s.regions[ri]["area"]))
            for ri, loops in junc["loops"].items()}
        cap = dict(nodes=cap_nodes, tris=cap_tris, tri_patch=tri_patch,
                   interior_points=[], interior_point=None,
                   n_bodies=1, grow=grow, sign=sign,
                   n_layers=n_layers, n_wall_verts=len(ws.V))
        return m, cap, meta

    ipts = _solid_interior_points(s) if grow == "outward" else []
    cap = dict(nodes=Xv[-1].copy(), tris=s.F.copy(),
               interior_points=ipts, interior_point=ipts[0] if ipts else None,
               n_bodies=s.n_components, grow=grow, sign=sign,
               n_layers=n_layers, n_wall_verts=len(s.V))
    return m, cap, meta


def _apply_snap(s, m, n_layers, plane_n=None):
    """Snap wall dual corners onto the surface, tapered to zero at the cap.

    plane_n (nNodes, 3): for the nodes that must stay in an opening plane (rim nodes) the unit normal of
    that plane (zero rows for free nodes); the displacement of those nodes loses its normal component."""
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
    if plane_n is not None:
        disp -= np.einsum("ij,ij->i", disp, plane_n)[:, None] * plane_n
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
