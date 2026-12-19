"""
snap.py  (Stage 4)
==================
Project points onto the true source surface.

The wall dual-polygon corners are edge midpoints and triangle centroids of the
surface triangulation, which for a *curved* CAD surface sit slightly inside the
true geometry (chord vs arc).  Snapping pulls them back onto the surface so the
wall represents the geometry faithfully instead of a shrunken facetisation.

- **STEP / CAD**: project onto the BRep with gmsh's `getClosestPoint` over the
  model surfaces (nearest surface wins).
- **STL**: the triangulation *is* the surface, so we project onto the closest
  triangle; for a discrete STL this mostly returns the point unchanged (there is
  no smooth surface to recover), and the call is a safe no-op-ish clamp.

Each projection is clamped to a per-point maximum displacement so a snap can
never cross a thin section onto the wrong face or invert the first prism layer;
the caller tapers the displacement to zero by the cap so the core interface is
untouched.
"""

from __future__ import annotations
import numpy as np


def _clamp(points, targets, max_disp):
    d = targets - points
    dn = np.linalg.norm(d, axis=1)
    scale = np.ones(len(points))
    big = dn > max_disp
    scale[big] = max_disp[big] / np.maximum(dn[big], 1e-30)
    return points + d * scale[:, None]


def snap_cad(points, step_path, max_disp, tags=None):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("snap")
        gmsh.model.occ.importShapes(step_path)
        gmsh.model.occ.synchronize()
        surfs = gmsh.model.getEntities(2)
        if tags is not None:                       # only the CAD faces that are walls of the fluid domain
            surfs = [(d, t) for d, t in surfs if int(t) in tags]
        targets = points.copy()
        for i, p in enumerate(points):
            best_d = np.inf; best = None
            pl = [float(p[0]), float(p[1]), float(p[2])]
            for dim, tag in surfs:
                try:
                    cp, _ = gmsh.model.getClosestPoint(dim, tag, pl)
                except Exception:
                    continue
                cp = np.asarray(cp, dtype=np.float64)
                d = np.linalg.norm(cp - p)
                if d < best_d:
                    best_d = d; best = cp
            if best is not None:
                targets[i] = best
    finally:
        gmsh.finalize()
    return _clamp(points, targets, max_disp)


def snap_stl(points, V, F, max_disp):
    """Closest point on the triangle soup (vectorised per triangle, tiled)."""
    from scipy.spatial import cKDTree
    tri = V[F]
    tc = tri.mean(axis=1)
    kd = cKDTree(tc)
    k = min(8, len(F))
    _, cand = kd.query(points, k=k)
    cand = np.atleast_2d(cand)
    targets = points.copy()
    for i, p in enumerate(points):
        best_d = np.inf; best = p
        for t in cand[i]:
            cp = _closest_on_triangle(p, tri[t])
            d = np.linalg.norm(cp - p)
            if d < best_d:
                best_d = d; best = cp
        targets[i] = best
    return _clamp(points, targets, max_disp)


def _closest_on_triangle(p, tri):
    a, b, c = tri
    ab = b - a; ac = c - a; ap = p - a
    d1 = ab @ ap; d2 = ac @ ap
    if d1 <= 0 and d2 <= 0:
        return a
    bp = p - b
    d3 = ab @ bp; d4 = ac @ bp
    if d3 >= 0 and d4 <= d3:
        return b
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        return a + (d1 / (d1 - d3)) * ab
    cp = p - c
    d5 = ab @ cp; d6 = ac @ cp
    if d6 >= 0 and d5 <= d6:
        return c
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        return a + (d2 / (d2 - d6)) * ac
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        return b + ((d4 - d3) / ((d4 - d3) + (d5 - d6))) * (c - b)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom; w = vc * denom
    return a + ab * v + ac * w


def snap_surface(surface, points, max_disp):
    """Dispatch on the surface source (STEP -> CAD, STL -> triangulation)."""
    src = getattr(surface, "source_path", "") or ""
    if src.lower().endswith((".step", ".stp")):
        return snap_cad(points, src, max_disp, tags=getattr(surface, "snap_tags", None))
    return snap_stl(points, surface.V, surface.F, max_disp)
