"""
quality.py  (Phase 6)
=====================
A checkMesh-style quality report for a `PolyMesh`: cell/face/patch counts,
volumes, per-cell closure (openness), face non-orthogonality and skewness.
"""

from __future__ import annotations
import numpy as np


def cell_centroids(mesh):
    areas, fcs = mesh.face_geometry()
    owner = np.asarray(mesh.owner); neigh = np.asarray(mesh.neighbour)
    cc = np.zeros((mesh.n_cells, 3)); cnt = np.zeros(mesh.n_cells)
    np.add.at(cc, owner, fcs); np.add.at(cnt, owner, 1.0)
    m = neigh >= 0
    np.add.at(cc, neigh[m], fcs[m]); np.add.at(cnt, neigh[m], 1.0)
    cnt[cnt == 0] = 1.0
    return cc / cnt[:, None]


def check_mesh(mesh):
    areas, fcs = mesh.face_geometry()
    owner = np.asarray(mesh.owner); neigh = np.asarray(mesh.neighbour)

    vol = np.zeros(mesh.n_cells); closure = np.zeros((mesh.n_cells, 3))
    contrib = np.einsum("ij,ij->i", fcs, areas) / 3.0
    np.add.at(closure, owner, areas); np.add.at(vol, owner, contrib)
    mi = neigh >= 0
    np.add.at(closure, neigh[mi], -areas[mi]); np.add.at(vol, neigh[mi], -contrib[mi])
    openness = np.abs(closure).max(axis=1)

    # cell centroids
    cc = np.zeros((mesh.n_cells, 3)); cnt = np.zeros(mesh.n_cells)
    np.add.at(cc, owner, fcs); np.add.at(cnt, owner, 1.0)
    np.add.at(cc, neigh[mi], fcs[mi]); np.add.at(cnt, neigh[mi], 1.0)
    cnt[cnt == 0] = 1.0; cc /= cnt[:, None]

    # non-orthogonality & skewness over internal faces (vectorised)
    idx = np.where(mi)[0]
    Sf = areas[idx]; Cf = fcs[idx]
    d = cc[neigh[idx]] - cc[owner[idx]]
    sn = np.linalg.norm(Sf, axis=1); dn = np.linalg.norm(d, axis=1)
    good = (sn > 1e-30) & (dn > 1e-30)
    cosang = np.zeros(len(idx))
    cosang[good] = np.einsum("ij,ij->i", Sf[good], d[good]) / (sn[good] * dn[good])
    nonorth = np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0)))
    denom = np.einsum("ij,ij->i", Sf, d)
    skew = np.zeros(len(idx))
    sd = np.abs(denom) > 1e-30
    tfac = np.zeros(len(idx))
    tfac[sd] = np.einsum("ij,ij->i", Sf[sd], (Cf - cc[owner[idx]])[sd]) / denom[sd]
    ci = cc[owner[idx]] + tfac[:, None] * d
    skew[good] = np.linalg.norm((Cf - ci)[good], axis=1) / dn[good]

    from collections import Counter
    patch_counts = dict(Counter(mesh.patch[fi] for fi in range(len(mesh.faces))
                                if neigh[fi] < 0))
    patch_area = {}
    for fi in np.where(~mi)[0]:
        patch_area[mesh.patch[fi]] = patch_area.get(mesh.patch[fi], 0.0) + float(np.linalg.norm(areas[fi]))
    n_int = int(mi.sum()); n_bnd = int((~mi).sum())
    return dict(
        n_cells=int(mesh.n_cells), n_faces=len(mesh.faces),
        n_internal=n_int, n_boundary=n_bnd, patch_counts=patch_counts, patch_area=patch_area,
        vol_min=float(vol.min()), vol_max=float(vol.max()),
        vol_total=float(vol.sum()), n_nonpositive=int((vol <= 0).sum()),
        closure_max=float(openness.max()),
        watertight=bool(openness.max() < 1e-9 and (vol > 0).all()),
        nonorth_max=float(nonorth.max()) if len(nonorth) else 0.0,
        nonorth_mean=float(nonorth.mean()) if len(nonorth) else 0.0,
        skew_max=float(skew.max()) if len(skew) else 0.0,
        faces_per_cell_mean=float((2 * n_int + n_bnd) / mesh.n_cells),
    )


def format_report(rep):
    L = []
    L.append("  mesh quality (checkMesh-style)")
    L.append(f"    cells {rep['n_cells']}, faces {rep['n_faces']} "
             f"(internal {rep['n_internal']}, boundary {rep['n_boundary']})")
    L.append(f"    avg faces/cell        {rep['faces_per_cell_mean']:.1f}")
    L.append(f"    volume  min {rep['vol_min']:.3e}  max {rep['vol_max']:.3e}  "
             f"total {rep['vol_total']:.5g}")
    tag = "OK" if rep['n_nonpositive'] == 0 else f"{rep['n_nonpositive']} NEGATIVE"
    L.append(f"    non-positive cells    {rep['n_nonpositive']}   [{tag}]")
    tag = "OK" if rep['closure_max'] < 1e-9 else "OPEN"
    L.append(f"    max openness          {rep['closure_max']:.2e}   [{tag}]")
    L.append(f"    non-orthogonality     max {rep['nonorth_max']:.1f} deg  "
             f"mean {rep['nonorth_mean']:.1f} deg")
    L.append(f"    skewness              max {rep['skew_max']:.3f}")
    wt = "WATERTIGHT" if rep['watertight'] else "NOT watertight"
    L.append(f"    -> {wt}")
    patches = "  ".join(f"{k}({v})" for k, v in sorted(rep['patch_counts'].items()))
    L.append(f"    patches: {patches}")
    if rep.get("patch_area") and len(rep["patch_area"]) > 1:
        L.append("    patch areas: " + "  ".join(f"{k} {v:.5g}" for k, v in sorted(rep["patch_area"].items())))
    return "\n".join(L)
