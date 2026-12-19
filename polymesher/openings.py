"""
openings.py  (Upgrade 6)
========================
Hollow bodies, flat openings (inlets / outlets) and the helpers that the
surface loaders and the boundary-layer builder need for internal flows.

Vocabulary
----------
group     a patch of the input surface that is treated as a unit: one CAD face
          of a STEP file, or one smooth patch (region growing on the dihedral
          angle) of an STL.
region    a labelled part of the *final* closed fluid-domain surface, either a
          'wall' (gets boundary-layer prisms) or an 'open' region (inlet /
          outlet: flat, never inflated).
opening   a region of kind 'open'.

Convention for normals in this module and in every user-facing selector:
the normal of a group is the OUTWARD normal of the FLUID domain (pointing out
of the flow domain through the opening).  An inlet of a pipe along +z that
starts at z = 0 has outward normal (0, 0, -1).

What is here
------------
  orient_consistently      make the triangle winding of a surface consistent
  free_boundary_loops      ordered loops of the free (open) edges of a triangle set
  fit_plane                least-squares plane of a point cloud
  triangulate_planar_region   exact-boundary 2D triangulation of a planar region (gmsh)
  group_info               centre / normal / area / planarity of every group
  make_selector            selector specification -> predicate on group info
  classify_cavity_faces    which faces of a hollow SOLID wet the fluid (sky visibility)
  smooth_patches           region growing on the dihedral angle (STL groups)
"""

from __future__ import annotations
import numpy as np
from collections import defaultdict

from .accel import njit


# --------------------------------------------------------------------------- #
#  small topology helpers
# --------------------------------------------------------------------------- #
def orient_consistently(F):
    """Flip triangles so that every manifold edge is traversed in opposite
    directions by its two triangles (BFS over edge adjacency, per component).

    Returns (F_new, n_flipped, ok).  ok is False if the surface is not
    orientable or has a non-manifold edge that prevented a consistent result.
    The global sense (inward/outward) of each component is arbitrary: the
    caller fixes it (signed volume)."""
    F = np.asarray(F, dtype=np.int64).copy()
    nF = len(F)
    edge_tris = defaultdict(list)
    for t in range(nF):
        a, b, c = F[t]
        for u, v in ((a, b), (b, c), (c, a)):
            edge_tris[(min(u, v), max(u, v))].append(t)
    seen = np.zeros(nF, dtype=bool)
    flipped = 0
    ok = True
    for seed in range(nF):
        if seen[seed]:
            continue
        seen[seed] = True
        stack = [seed]
        while stack:
            t = stack.pop()
            a, b, c = F[t]
            for u, v in ((a, b), (b, c), (c, a)):
                nb = edge_tris[(min(u, v), max(u, v))]
                if len(nb) != 2:
                    if len(nb) > 2:
                        ok = False
                    continue
                o = nb[0] if nb[1] == t else nb[1]
                # t traverses u->v; a consistent neighbour traverses v->u
                oa, ob, oc = F[o]
                forward = any((p, q) == (u, v) for p, q in ((oa, ob), (ob, oc), (oc, oa)))
                if seen[o]:
                    if forward:
                        ok = False
                    continue
                if forward:
                    F[o] = F[o][::-1]
                    flipped += 1
                seen[o] = True
                stack.append(o)
    return F, flipped, ok


def free_boundary_loops(F):
    """Ordered vertex loops of the free edges of the triangle set F.

    A free edge is a directed edge (a, b) of some triangle whose reverse (b, a)
    is not in the set.  Following the triangle winding, the region lies on the
    LEFT of every returned directed edge, so the loops of a CCW-viewed-from-
    outside disk run counter-clockwise (outer loop) and holes run clockwise.
    Raises ValueError for pinched boundaries (a vertex with two outgoing free
    edges)."""
    F = np.asarray(F, dtype=np.int64)
    directed = set()
    for a, b, c in F:
        directed.add((int(a), int(b))); directed.add((int(b), int(c))); directed.add((int(c), int(a)))
    nxt = {}
    for (a, b) in directed:
        if (b, a) not in directed:
            if a in nxt:
                raise ValueError(f"pinched free boundary at vertex {a}")
            nxt[a] = b
    loops = []
    visited = set()
    for s in list(nxt):
        if s in visited:
            continue
        loop = [s]; visited.add(s)
        cur = nxt[s]
        while cur != s:
            if cur in visited or cur not in nxt:
                raise ValueError("free boundary is not a set of closed loops")
            loop.append(cur); visited.add(cur)
            cur = nxt[cur]
        loops.append(np.asarray(loop, dtype=np.int64))
    return loops


def fit_plane(P):
    """(centroid, unit normal, max |distance| of the points to the plane)."""
    P = np.asarray(P, dtype=np.float64)
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return c, n / np.linalg.norm(n), float(np.abs((P - c) @ n).max())


def newell_normal(P):
    """Area vector (Newell) of the closed polygon P (k,3): CCW about the returned vector."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.roll(P, -1, axis=0)
    return 0.5 * np.cross(P, Q).sum(axis=0)


def polygon_area_about(P, n):
    """Signed area of the closed polygon P about the unit direction n (positive if CCW seen from +n)."""
    return float(newell_normal(P) @ n)


def polygon_is_simple(P2):
    """True if the closed 2D polygon P2 (k,2) has no self intersection (brute force, vectorised)."""
    P2 = np.asarray(P2, dtype=np.float64)
    k = len(P2)
    if k < 4:
        return True
    A = P2; B = np.roll(P2, -1, axis=0)

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (r[..., 0] - p[..., 0])

    scale = max(np.ptp(P2[:, 0]), np.ptp(P2[:, 1]), 1e-300)
    eps = 1e-12 * scale * scale
    idx = np.arange(k)
    chunk = max(1, int(4_000_000 // max(k, 1)))
    for s in range(0, k, chunk):
        i = idx[s:s + chunk]
        a = A[i][:, None, :]; b = B[i][:, None, :]
        c = A[None, :, :]; d = B[None, :, :]
        o1 = orient(a, b, c); o2 = orient(a, b, d); o3 = orient(c, d, a); o4 = orient(c, d, b)
        cross = (o1 * o2 < -eps) & (o3 * o4 < -eps)
        # segments sharing a vertex are neighbours: ignore them
        jj = idx[None, :]
        adj = (jj == i[:, None]) | (jj == (i[:, None] + 1) % k) | (jj == (i[:, None] - 1) % k)
        cross &= ~adj
        if cross.any():
            return False
    return True


# --------------------------------------------------------------------------- #
#  planar re-triangulation with exactly prescribed boundary vertices
# --------------------------------------------------------------------------- #
def triangulate_planar_region(loops, n_out, size_max=None):
    """Triangulate the planar region bounded by `loops` (list of (k,3) arrays).

    The first loop is the outer boundary (any orientation), the others are
    holes.  The boundary vertices are kept EXACTLY (no vertex is added on the
    boundary); interior vertices are added by gmsh with a size that follows the
    boundary edge lengths and grows towards `size_max`.

    Returns (points, tris): `points` = all loop vertices (in loop order) followed
    by the new interior vertices; `tris` index into `points` and are wound so
    that their normals point along `n_out`."""
    import gmsh
    loops = [np.asarray(L, dtype=np.float64) for L in loops]
    n_out = np.asarray(n_out, dtype=np.float64); n_out = n_out / np.linalg.norm(n_out)
    nl = [len(L) for L in loops]
    offs = np.concatenate([[0], np.cumsum(nl)])
    allp = np.vstack(loops)
    if size_max is None:
        el = np.concatenate([np.linalg.norm(np.roll(L, -1, 0) - L, axis=1) for L in loops])
        size_max = float(el.max())
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("planar")
        geo = gmsh.model.geo
        ptags = []
        for L in loops:
            e_prev = np.linalg.norm(L - np.roll(L, 1, 0), axis=1)
            e_next = np.linalg.norm(np.roll(L, -1, 0) - L, axis=1)
            lc = 0.5 * (e_prev + e_next)
            ptags.append([geo.addPoint(float(p[0]), float(p[1]), float(p[2]), float(h))
                          for p, h in zip(L, lc)])
        curve_tags = []
        loop_tags = []
        for pt in ptags:
            ct = [geo.addLine(pt[i], pt[(i + 1) % len(pt)]) for i in range(len(pt))]
            curve_tags.extend(ct)
            loop_tags.append(geo.addCurveLoop(ct))
        surf = geo.addPlaneSurface(loop_tags)
        geo.synchronize()
        for c in curve_tags:
            gmsh.model.mesh.setTransfiniteCurve(c, 2)
        gmsh.option.setNumber("Mesh.MeshSizeMax", float(size_max))
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 1)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.model.mesh.generate(2)

        node_of_point = {}
        for li, pt in enumerate(ptags):
            for k, t in enumerate(pt):
                nt, _, _ = gmsh.model.mesh.getNodes(0, t)
                node_of_point[int(nt[0])] = offs[li] + k
        itag, icoord, _ = gmsh.model.mesh.getNodes(2, surf, includeBoundary=False)
        interior = np.asarray(icoord, dtype=np.float64).reshape(-1, 3)
        index = dict(node_of_point)
        for j, t in enumerate(itag):
            index[int(t)] = len(allp) + j
        _, _, en = gmsh.model.mesh.getElements(2, surf)
        tris = np.array([[index[int(x)] for x in row] for row in np.asarray(en[0]).reshape(-1, 3)],
                        dtype=np.int64)
    finally:
        gmsh.finalize()
    pts = np.vstack([allp, interior])
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    flip = np.einsum("ij,j->i", np.cross(b - a, c - a), n_out) < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    return pts, tris


# --------------------------------------------------------------------------- #
#  groups: information and selectors
# --------------------------------------------------------------------------- #
def group_info(V, F, group, extra=None):
    """Dict group id -> info (tag, centre, normal, area, planar, max_dev, diameter).

    centre = area-weighted centroid, normal = unit area-weighted mean normal
    (outward of the fluid domain if F is oriented that way), planar = True if
    the group is flat (all vertices within 1e-4 of its diameter from a plane and
    all triangle normals within 5 degrees of the mean)."""
    V = np.asarray(V); F = np.asarray(F); group = np.asarray(group)
    tri = V[F]
    n2 = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = 0.5 * np.linalg.norm(n2, axis=1)
    cen = tri.mean(axis=1)
    out = {}
    for g in np.unique(group):
        m = group == g
        a = area[m]
        A = float(a.sum())
        nv = n2[m].sum(axis=0)
        nn = np.linalg.norm(nv)
        nrm = nv / nn if nn > 0 else np.zeros(3)
        c = (cen[m] * a[:, None]).sum(axis=0) / max(A, 1e-300)
        pts = V[np.unique(F[m])]
        diam = float(np.linalg.norm(pts.max(0) - pts.min(0)))
        un = n2[m] / np.maximum(2.0 * a, 1e-300)[:, None]
        spread = float(np.degrees(np.arccos(np.clip(un @ nrm, -1.0, 1.0))).max()) if nn > 0 else 180.0
        _, pn, dev = fit_plane(pts) if len(pts) >= 3 else (c, nrm, 0.0)
        planar = bool(dev <= 1e-4 * max(diam, 1e-300) and spread < 5.0)
        info = dict(tag=int(g), center=c, normal=nrm, area=A, planar=planar,
                    max_dev=dev, diameter=diam, n_tris=int(m.sum()))
        if extra and int(g) in extra:
            info.update(extra[int(g)])
        out[int(g)] = info
    return out


def make_selector(spec, diag=1.0):
    """Turn a selector specification into a predicate `f(info) -> bool`.

    spec may be
      callable                                  used as is
      {"plane": (point, normal[, tol])}         planar group lying on that plane, outward normal within 10 degrees
      {"normal": n}                             planar group whose outward normal is within 10 degrees of n
      {"box": (lo, hi)}                         group whose centre is inside the box
      {"tags": [i, ...]}                        CAD face tags (STEP) / patch ids (STL)
      {"near": (point, radius)}                 group whose centre is within `radius` of point
    Several keys in one dict are combined with AND.  A list of specs is an OR."""
    if callable(spec):
        return spec
    if isinstance(spec, (list, tuple)) and spec and all(isinstance(s, (dict,)) or callable(s) for s in spec):
        subs = [make_selector(s, diag) for s in spec]
        return lambda info: any(f(info) for f in subs)
    if not isinstance(spec, dict):
        raise TypeError(f"cannot interpret opening selector {spec!r}")
    tests = []
    for key, val in spec.items():
        if key == "plane":
            p = np.asarray(val[0], float); n = np.asarray(val[1], float); n = n / np.linalg.norm(n)
            tol = float(val[2]) if len(val) > 2 else 1e-3 * diag
            tests.append(lambda i, p=p, n=n, tol=tol: i["planar"] and float(i["normal"] @ n) > np.cos(np.radians(10.0))
                         and abs(float((i["center"] - p) @ n)) <= tol)
        elif key == "normal":
            n = np.asarray(val, float); n = n / np.linalg.norm(n)
            tests.append(lambda i, n=n: i["planar"] and float(i["normal"] @ n) > np.cos(np.radians(10.0)))
        elif key == "box":
            lo = np.asarray(val[0], float); hi = np.asarray(val[1], float)
            tests.append(lambda i, lo=lo, hi=hi: bool(np.all(i["center"] >= lo) and np.all(i["center"] <= hi)))
        elif key == "tags":
            tags = set(int(t) for t in val)
            tests.append(lambda i, tags=tags: i["tag"] in tags)
        elif key == "near":
            p = np.asarray(val[0], float); r = float(val[1])
            tests.append(lambda i, p=p, r=r: float(np.linalg.norm(i["center"] - p)) <= r)
        else:
            raise ValueError(f"unknown selector key {key!r}")
    return lambda info: all(t(info) for t in tests)


# --------------------------------------------------------------------------- #
#  smooth patches of an STL (groups without CAD)
# --------------------------------------------------------------------------- #
def smooth_patches(surface, angle_deg=40.0):
    """Group id per triangle: connected sets of triangles whose neighbouring
    normals differ by less than angle_deg (region growing)."""
    F = surface.F; fn = surface.fnormals
    thr = np.cos(np.radians(angle_deg))
    nF = len(F)
    nbr = [[] for _ in range(nF)]
    for faces in surface.edge_faces:
        if len(faces) == 2:
            a, b = faces
            if float(fn[a] @ fn[b]) >= thr:
                nbr[a].append(b); nbr[b].append(a)
    gid = -np.ones(nF, dtype=np.int64)
    g = 0
    for s in range(nF):
        if gid[s] >= 0:
            continue
        gid[s] = g; stack = [s]
        while stack:
            t = stack.pop()
            for u in nbr[t]:
                if gid[u] < 0:
                    gid[u] = g; stack.append(u)
        g += 1
    return gid


# --------------------------------------------------------------------------- #
#  hollow solids: which faces wet the fluid?  (sky visibility by ray casting)
# --------------------------------------------------------------------------- #
@njit(cache=True)
def _rays_escape(orig, dirs, v0, e1, e2, tmin):
    """For ray i: True if it hits no triangle at distance > tmin."""
    n = orig.shape[0]
    nt = v0.shape[0]
    out = np.ones(n, dtype=np.bool_)
    for i in range(n):
        ox, oy, oz = orig[i, 0], orig[i, 1], orig[i, 2]
        dx, dy, dz = dirs[i, 0], dirs[i, 1], dirs[i, 2]
        for t in range(nt):
            e2x, e2y, e2z = e2[t, 0], e2[t, 1], e2[t, 2]
            px = dy * e2z - dz * e2y
            py = dz * e2x - dx * e2z
            pz = dx * e2y - dy * e2x
            e1x, e1y, e1z = e1[t, 0], e1[t, 1], e1[t, 2]
            det = e1x * px + e1y * py + e1z * pz
            if abs(det) < 1e-300:
                continue
            inv = 1.0 / det
            tx = ox - v0[t, 0]; ty = oy - v0[t, 1]; tz = oz - v0[t, 2]
            u = (tx * px + ty * py + tz * pz) * inv
            if u < 0.0 or u > 1.0:
                continue
            qx = ty * e1z - tz * e1y
            qy = tz * e1x - tx * e1z
            qz = tx * e1y - ty * e1x
            w = (dx * qx + dy * qy + dz * qz) * inv
            if w < 0.0 or u + w > 1.0:
                continue
            tt = (e2x * qx + e2y * qy + e2z * qz) * inv
            if tt > tmin:
                out[i] = False
                break
    return out


def _hemisphere_dirs(n_dirs):
    """Cosine-weighted, stratified directions about +z (equal weights)."""
    k = np.arange(n_dirs) + 0.5
    r = np.sqrt(k / n_dirs)
    phi = k * np.pi * (3.0 - np.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(1.0 - r * r)], axis=1)


def sky_visibility(V, F, group, n_dirs=48, n_samples=8):
    """Fraction of cosine-weighted rays leaving each group along its outward normal
    (the winding of F) that escape the surface: ~1 for exposed faces, small for a
    bore that is open only at its ends.  Returns {group id: fraction}."""
    V = np.asarray(V, dtype=np.float64); F = np.asarray(F, dtype=np.int64)
    tri = V[F]
    v0 = np.ascontiguousarray(tri[:, 0]); e1 = np.ascontiguousarray(tri[:, 1] - tri[:, 0])
    e2 = np.ascontiguousarray(tri[:, 2] - tri[:, 0])
    n2 = np.cross(e1, e2)
    nn = np.linalg.norm(n2, axis=1)
    un = n2 / np.maximum(nn, 1e-300)[:, None]
    cen = tri.mean(axis=1)
    diag = float(np.linalg.norm(V.max(0) - V.min(0)))
    loc = _hemisphere_dirs(n_dirs)
    res = {}
    for g in np.unique(group):
        ids = np.where(group == g)[0]
        pick = ids[np.linspace(0, len(ids) - 1, min(n_samples, len(ids))).astype(int)]
        orig = []; dirs = []
        for t in pick:
            n = un[t]
            h = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
            u = np.cross(n, h); u /= np.linalg.norm(u)
            w = np.cross(n, u)
            d = loc[:, 0:1] * u + loc[:, 1:2] * w + loc[:, 2:3] * n
            orig.append(np.repeat((cen[t] + 1e-7 * diag * n)[None], n_dirs, axis=0))
            dirs.append(d)
        orig = np.ascontiguousarray(np.vstack(orig)); dirs = np.ascontiguousarray(np.vstack(dirs))
        esc = _rays_escape(orig, dirs, v0, e1, e2, 1e-9 * diag)
        res[int(g)] = float(esc.mean())
    return res


def classify_cavity_faces(V, F, group, threshold=0.5, n_dirs=48, n_samples=8):
    """Groups of a hollow solid that wet the fluid: the ones that are mostly shut
    in (sky visibility < threshold).  F must be wound outward from the SOLID.
    Returns (fluid group ids, {group id: sky fraction})."""
    sky = sky_visibility(V, F, group, n_dirs=n_dirs, n_samples=n_samples)
    return sorted(g for g, s in sky.items() if s < threshold), sky
