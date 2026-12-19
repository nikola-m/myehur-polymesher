#!/usr/bin/env python3
"""
check_pipe.py - Hagen-Poiseuille check of the freeCappuccino run in the hollow-cylinder case.

    python3 check_pipe.py <casedir> [--R 0.5 --L 5 --mu 0.05 --rho 1 --U 1]

Reads polyMesh/ (myehur-polymesher output) and the `restart` file of the solver, rebuilds the cell centres with the
vertex-average face triangulation used by mesh_format = 'myehurMesh', and compares in the slab 3.5 < z < 4.5
(entrance length of laminar pipe flow ~ 0.06 Re_D D = 1.2 D, so the flow is developed there) with the analytic
solution of fully developed laminar flow:  u(r) = 2 U (1 - (r/R)^2),  dp/dz = -8 mu U / R^2 ... = -32 mu U / D^2.
The pipe cross-section of the mesh is a polygon (area slightly below pi R^2), the bulk velocity is corrected by
A_inlet(mesh), so that the mass flow is the same as in the run.
"""
import argparse
import os
import struct
import numpy as np


def read_native(case):
    pm = os.path.join(case, "polyMesh")
    n_nodes, n_cells, n_inner, n_bnd, n_faces = [int(x) for x in open(os.path.join(pm, "size")).read().split()]
    pts = np.loadtxt(os.path.join(pm, "points"))
    faces = [[int(x) - 1 for x in line.split()[1:]] for line in open(os.path.join(pm, "faces"))]
    owner = np.loadtxt(os.path.join(pm, "owner"), dtype=int) - 1
    neigh = np.loadtxt(os.path.join(pm, "neighbour"), dtype=int) - 1
    bnd = []
    for line in open(os.path.join(pm, "boundary")):
        if line.strip() and not line.startswith("#"):
            name, typ, nf, sf = line.split()
            bnd.append((name, typ, int(nf), int(sf)))
    return pts, faces, owner, neigh, bnd, n_cells, n_inner


def geometry(pts, faces, owner, neigh, n_cells, n_inner):
    """Face area vectors / centroids (fan around the vertex average) and cell volumes / centres."""
    nf = len(faces)
    S = np.zeros((nf, 3)); C = np.zeros((nf, 3))
    for i, f in enumerate(faces):
        P = pts[f]; c = P.mean(axis=0); Q = np.roll(P, -1, axis=0)
        tn = 0.5 * np.cross(P - c, Q - c)
        ta = np.linalg.norm(tn, axis=1)
        S[i] = tn.sum(axis=0)
        C[i] = ((P + Q + c) / 3.0 * ta[:, None]).sum(axis=0) / max(ta.sum(), 1e-300)
    own = owner; nb = np.concatenate([neigh, -np.ones(nf - n_inner, dtype=int)])
    ref = np.zeros((n_cells, 3)); cnt = np.zeros(n_cells)
    np.add.at(ref, own, C); np.add.at(cnt, own, 1)
    m = nb >= 0
    np.add.at(ref, nb[m], C[m]); np.add.at(cnt, nb[m], 1)
    ref /= cnt[:, None]
    vol = np.zeros(n_cells); xc = np.zeros((n_cells, 3))
    for sign, idx, cell in ((1.0, np.arange(nf), own), (-1.0, np.where(m)[0], nb[m])):
        h = sign * np.einsum("ij,ij->i", S[idx], C[idx] - ref[cell]) / 3.0       # pyramid volumes
        np.add.at(vol, cell, h)
        np.add.at(xc, cell, h[:, None] * (0.75 * C[idx] + 0.25 * ref[cell]))
    return S, C, vol, xc / vol[:, None]


def read_restart(path):
    b = open(path, "rb").read(); o = 0; recs = []
    while o < len(b):
        n = struct.unpack("<i", b[o:o + 4])[0]; recs.append(b[o + 4:o + 4 + n]); o += 8 + n
    arr = [np.frombuffer(r, dtype="<f8") for r in recs[1:]]
    return arr[1], arr[2], arr[3], arr[4]          # (flmass is arr[0]) u v w p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("case")
    ap.add_argument("--R", type=float, default=0.5); ap.add_argument("--L", type=float, default=5.0)
    ap.add_argument("--mu", type=float, default=0.05); ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--U", type=float, default=1.0)
    a = ap.parse_args()
    pts, faces, owner, neigh, bnd, nc, ni = read_native(a.case)
    S, C, vol, xc = geometry(pts, faces, owner, neigh, nc, ni)
    u, v, w, p = (x[:nc] for x in read_restart(os.path.join(a.case, "restart")))
    inlet = [b for b in bnd if b[0] == "inlet"][0]
    A_in = np.linalg.norm(S[inlet[3]:inlet[3] + inlet[2]], axis=1).sum()
    Q = a.U * A_in
    print(f"cells {nc}, volume {vol.sum():.5f} (pi R^2 L = {np.pi * a.R**2 * a.L:.5f}), inlet area {A_in:.5f} (pi R^2 = {np.pi * a.R**2:.5f})")
    print(f"min cell volume {vol.min():.3e}   max |u_x|, |u_y| = {np.abs(u).max():.2e}, {np.abs(v).max():.2e}")

    ubulk = Q / A_in
    z0, z1 = 3.5, 4.5
    zc = xc[:, 2]; r = np.hypot(xc[:, 0], xc[:, 1])
    slab = (zc > z0) & (zc < z1)
    # mass flow through the slab from the cell data (volume-weighted mean of w over the slab = bulk velocity)
    wb = (w[slab] * vol[slab]).sum() / vol[slab].sum()
    print(f"slab {z0} < z < {z1}: mean w = {wb:.4f}   (inlet bulk velocity {ubulk:.4f})")
    core = slab & (r < 0.08 * a.R * 5)                 # r < 0.2 R around the axis
    print(f"centreline w (r < 0.4 R, slab) = {w[slab & (r < 0.4 * a.R)].max():.4f}   analytic 2 U = {2 * ubulk:.4f}")
    # profile check against 2U(1-(r/R)^2) in the bins of the slab
    edges = np.linspace(0, a.R, 6)
    print("   r/R      w(num)   w(analytic)")
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = slab & (r >= lo) & (r < hi)
        rm = (r[m] * vol[m]).sum() / vol[m].sum()
        print(f"  {rm / a.R:5.2f}   {(w[m] * vol[m]).sum() / vol[m].sum():8.4f}   {2 * ubulk * (1 - (rm / a.R) ** 2):8.4f}")
    # pressure gradient: z-slabs, volume averaged p, linear fit
    zs = np.linspace(2.0, 4.5, 11); pm = []; zm = []
    for lo, hi in zip(zs[:-1], zs[1:]):
        m = (zc > lo) & (zc < hi)
        pm.append((p[m] * vol[m]).sum() / vol[m].sum()); zm.append(0.5 * (lo + hi))
    dpdz = np.polyfit(zm, pm, 1)[0]
    th = -8.0 * a.mu * ubulk / a.R ** 2
    print(f"dp/dz (z 2..4.5) = {dpdz:.4f}   Hagen-Poiseuille -8 mu U/R^2 = {th:.4f}   ({100 * (dpdz / th - 1):+.1f} %)")
    # developing flow: centreline velocity along z
    print("   z      centreline w / (2 U)")
    for lo in (0.25, 0.5, 1.0, 2.0, 3.0, 4.0):
        m = (zc > lo - 0.1) & (zc < lo + 0.1) & (r < 0.3 * a.R)
        print(f"  {lo:4.2f}    {w[m].max() / (2 * ubulk):6.3f}")


if __name__ == "__main__":
    main()
