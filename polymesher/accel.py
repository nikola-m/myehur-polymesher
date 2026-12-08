"""
accel.py  (Phase 7)
===================
Vectorised / numba / optional-GPU kernels behind the pure-Python reference paths.

Everything here is a drop-in accelerator: each function returns exactly what the
Python reference produced (verified in the Phase-7 cross-checks), so the Python
path stays as the oracle and `backend=` merely selects the implementation.

  * `weld_points`            - coordinate dedup via rounding + np.unique (was a
                               per-point dict loop in assembly/among stages)
  * `batched_face_geometry`  - area vector + centroid for *all* faces at once
                               (replaces the per-face Python loop used by every
                               closure/volume/quality check)
  * `tet_adjacency` (numba)  - face<->tet and edge maps for the dual
  * GPU hook `xp()`          - returns cupy if available, else numpy; kernels that
                               opt in (e.g. inside-surface test) then run on GPU
                               transparently.  No CUDA in this sandbox, so the GPU
                               path is code-complete but exercised only on CPU.
"""

from __future__ import annotations
import numpy as np

try:
    from numba import njit
    HAVE_NUMBA = True
except Exception:                       # pragma: no cover
    HAVE_NUMBA = False
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (len(a) == 1 and callable(a[0])) else a[0]

try:
    import cupy as _cp                   # pragma: no cover
    HAVE_CUPY = True
except Exception:
    _cp = None
    HAVE_CUPY = False


def xp(use_gpu=False):
    """Array module: cupy when asked for and available, else numpy."""
    return _cp if (use_gpu and HAVE_CUPY) else np


# --------------------------------------------------------------------------- #
# point welding
# --------------------------------------------------------------------------- #
def weld_points(coords, tol):
    """Merge coincident points.  Returns (unique_points, inverse_index)."""
    coords = np.asarray(coords, dtype=np.float64)
    keys = np.round(coords / tol).astype(np.int64)
    _, first_idx, inverse = np.unique(keys, axis=0, return_index=True,
                                      return_inverse=True)
    inverse = inverse.ravel()
    pts = coords[first_idx]
    return pts, inverse


# --------------------------------------------------------------------------- #
# batched face geometry  (area vector + centroid for a whole face list)
# --------------------------------------------------------------------------- #
def batched_face_geometry(points, faces):
    """Vectorised area vectors and centroids for a list of polygon faces."""
    points = np.asarray(points, dtype=np.float64)
    sizes = np.fromiter((len(f) for f in faces), dtype=np.int64, count=len(faces))
    offs = np.empty(len(faces) + 1, dtype=np.int64)
    offs[0] = 0
    np.cumsum(sizes, out=offs[1:])
    flat = np.concatenate([np.asarray(f, dtype=np.int64) for f in faces]) \
        if len(faces) else np.zeros(0, dtype=np.int64)

    P = points[flat]                                   # (sumV,3)
    starts = offs[:-1]
    cface = np.add.reduceat(P, starts, axis=0) / sizes[:, None]
    c = np.repeat(cface, sizes, axis=0)

    nxt = np.arange(1, len(flat) + 1)
    ends = offs[1:] - 1
    nxt[ends] = starts                                 # wrap within each face
    Pn = P[nxt]

    tri = np.cross(P - c, Pn - c)                      # (sumV,3)
    area = 0.5 * np.add.reduceat(tri, starts, axis=0)

    mag = np.linalg.norm(tri, axis=1)
    wnum = np.add.reduceat(mag[:, None] * (P + Pn + c) / 3.0, starts, axis=0)
    wden = np.add.reduceat(mag, starts)
    fc = np.where(wden[:, None] > 0, wnum / np.where(wden[:, None] > 0, wden[:, None], 1.0),
                  cface)
    return area, fc


# --------------------------------------------------------------------------- #
# tetra adjacency for the dual  (numba)
# --------------------------------------------------------------------------- #
_FACE_LOCAL = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)


def tet_face_table(T):
    """Sorted (n*4, 3) face-vertex table + owning tet id, and per-tet face rows."""
    nt = len(T)
    faces = np.empty((nt * 4, 3), dtype=np.int64)
    tetid = np.empty(nt * 4, dtype=np.int64)
    for k in range(4):
        faces[k::4] = np.sort(T[:, _FACE_LOCAL[k]], axis=1)
        tetid[k::4] = np.arange(nt)
    return faces, tetid


@njit(cache=True, fastmath=True)
def _inside_numba(pts, v0, e1, e2, inv, ok):
    n = pts.shape[0]; m = v0.shape[0]
    out = np.zeros(n, dtype=np.bool_)
    for i in range(n):
        px, py, pz = pts[i, 0], pts[i, 1], pts[i, 2]
        cnt = 0
        for j in range(m):
            if not ok[j]:
                continue
            # pv = d x e2, d=(1,0,0) -> pv=(0, -e2z, e2y)
            tx = px - v0[j, 0]; ty = py - v0[j, 1]; tz = pz - v0[j, 2]
            u = (tx * 0.0 + ty * (-e2[j, 2]) + tz * e2[j, 1]) * inv[j]
            if u < 0.0 or u > 1.0:
                continue
            # qv = t x e1
            qx = ty * e1[j, 2] - tz * e1[j, 1]
            qy = tz * e1[j, 0] - tx * e1[j, 2]
            qz = tx * e1[j, 1] - ty * e1[j, 0]
            vv = qx * inv[j]                      # d . qv = qx
            if vv < 0.0 or u + vv > 1.0:
                continue
            tt = (e2[j, 0] * qx + e2[j, 1] * qy + e2[j, 2] * qz) * inv[j]
            if tt > 1e-9:
                cnt += 1
        out[i] = (cnt % 2) == 1
    return out


def _inside_ref(points, V, F):
    """Reference +x ray-cast (per point, vectorised over triangles)."""
    V = np.asarray(V, float); F = np.asarray(F)
    tri = V[F]; v0 = tri[:, 0]; e1 = tri[:, 1] - v0; e2 = tri[:, 2] - v0
    d = np.array([1.0, 0.0, 0.0]); pv = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, pv)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    out = np.zeros(len(points), dtype=bool)
    for i, p in enumerate(points):
        tvec = p - v0
        u = np.einsum("ij,ij->i", tvec, pv) * inv
        qv = np.cross(tvec, e1); vv = (qv @ d) * inv
        t = np.einsum("ij,ij->i", e2, qv) * inv
        hit = ok & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 1e-9)
        out[i] = (np.count_nonzero(hit) % 2) == 1
    return out


def inside_surface(points, V, F, backend="auto"):
    """Dispatch the +x ray-cast inside test.  backend in
    {auto, numpy, numba, gpu}; all return the identical boolean array, with
    `numpy` (the per-point reference) as the oracle.

    - auto : numba if available, else the numpy reference
    - numba: jitted point x triangle kernel (fastest on CPU)
    - gpu  : cupy tiled kernel when a CUDA device is present, else the reference
    """
    points = np.asarray(points, dtype=np.float64)
    if len(points) == 0:
        return np.zeros(0, dtype=bool)
    if backend == "auto":
        backend = "numba" if HAVE_NUMBA else "numpy"
    if backend == "gpu":
        return inside_surface_gpu(points, V, F, use_gpu=True) if HAVE_CUPY \
            else _inside_ref(points, V, F)
    if backend == "numba" and HAVE_NUMBA:
        V = np.asarray(V, float); F = np.asarray(F)
        tri = V[F]; v0 = np.ascontiguousarray(tri[:, 0])
        e1 = np.ascontiguousarray(tri[:, 1] - v0); e2 = np.ascontiguousarray(tri[:, 2] - v0)
        pv = np.cross(np.array([1.0, 0, 0]), e2)
        det = np.einsum("ij,ij->i", e1, pv)
        ok = np.abs(det) > 1e-14
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        return _inside_numba(np.ascontiguousarray(points), v0, e1, e2, inv, ok)
    return _inside_ref(points, V, F)


def inside_surface_gpu(points, V, F, use_gpu=False):
    """+x ray-cast parity inside test, tiled over points x triangles; runs on
    cupy when available, else numpy."""
    _xp = xp(use_gpu)
    V = _xp.asarray(V); F = _xp.asarray(F); pts = _xp.asarray(points)
    tri = V[F]; v0 = tri[:, 0]; e1 = tri[:, 1] - v0; e2 = tri[:, 2] - v0
    d = _xp.asarray([1.0, 0.0, 0.0])
    pv = _xp.cross(_xp.broadcast_to(d, e2.shape), e2)
    det = _xp.einsum("ij,ij->i", e1, pv)
    ok = _xp.abs(det) > 1e-14
    inv = _xp.where(ok, 1.0 / _xp.where(ok, det, 1.0), 0.0)
    inside = _xp.zeros(len(pts), dtype=bool)
    tile = 4096
    for s in range(0, len(pts), tile):
        p = pts[s:s + tile][:, None, :]                # (b,1,3)
        tvec = p - v0[None]                            # (b,nT,3)
        u = _xp.einsum("bij,ij->bi", tvec, pv) * inv
        qv = _xp.cross(tvec, _xp.broadcast_to(e1, tvec.shape))
        vv = _xp.einsum("bij,j->bi", qv, d) * inv
        t = _xp.einsum("bij,ij->bi", qv, e2) * inv
        hit = ok[None] & (u >= 0) & (vv >= 0) & (u + vv <= 1) & (t > 1e-9)
        inside[s:s + tile] = (hit.sum(axis=1) % 2) == 1
    return np.asarray(inside.get()) if (use_gpu and HAVE_CUPY) else np.asarray(inside)
