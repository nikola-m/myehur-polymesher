#!/usr/bin/env python3
"""
plot_section.py - the inlet end of the hollow cylinder, cut by the plane y = 0:
before (every boundary face is a wall and is inflated) and after (openings are not inflated).

    python3 plot_section.py [out.png]
"""
import sys
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from polymesher import generate
from make_step import make_hollow_cylinder, R_IN

DATA = HERE.parent / "data"
LAYERS = dict(n_layers=6, ratio=1.2, first_layer=0.02, core_size=0.14, stl_size=0.1, formats=(), verbose=False)


def section(mesh, y0=0.0):
    """Segments of the faces cut by the plane y = y0 (x, z coordinates)."""
    P = np.asarray(mesh.points)
    seg = []
    for f in mesh.faces:
        q = P[f]; d = q[:, 1] - y0
        for i in range(len(f)):
            a, b = d[i], d[(i + 1) % len(f)]
            if a * b < 0:
                t = a / (a - b)
                seg.append(q[i] + t * (q[(i + 1) % len(f)] - q[i]))
    seg = np.array(seg)
    return seg


def draw(ax, mesh, title):
    P = np.asarray(mesh.points)
    # polygon edges lying in the plane / crossing it: draw the intersection of every face with y = 0
    lines = []
    for f in mesh.faces:
        q = P[f]; d = q[:, 1]
        pts = []
        for i in range(len(f)):
            a, b = d[i], d[(i + 1) % len(f)]
            if a * b < 0 or a == 0:
                t = a / (a - b) if a != b else 0.0
                pts.append(q[i] + t * (q[(i + 1) % len(f)] - q[i]))
        if len(pts) == 2:
            lines.append([(pts[0][0], pts[0][2]), (pts[1][0], pts[1][2])])
    from matplotlib.collections import LineCollection
    ax.add_collection(LineCollection(lines, colors="k", linewidths=0.4))
    ax.set_xlim(-R_IN * 1.02, R_IN * 1.02); ax.set_ylim(-0.03, 1.1); ax.set_aspect("equal")
    ax.set_title(title, fontsize=10); ax.set_xlabel("x"); ax.set_ylabel("z")


def main(out):
    step = DATA / "hollow_cylinder.step"
    if not step.exists():
        make_hollow_cylinder(step)
    new, rep_new = generate(str(step), hollow=True, openings={"inlet": {"normal": (0, 0, -1)},
                                                            "outlet": {"normal": (0, 0, 1)}}, **LAYERS)
    import gmsh                                    # the same bore as a closed fluid solid: old behaviour
    solid = HERE.parent / "data" / "_bore_solid.step"
    gmsh.initialize(); gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.occ.addCylinder(0, 0, 0, 0, 0, 5.0, R_IN); gmsh.model.occ.synchronize(); gmsh.write(str(solid))
    gmsh.finalize()
    old, rep_old = generate(str(solid), grow="inward", **LAYERS)
    solid.unlink()
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    draw(axs[0], old, f"before: all boundary faces inflated ({rep_old['n_cells']} cells)")
    draw(axs[1], new, f"after: walls inflated, openings not ({rep_new['n_cells']} cells)")
    fig.suptitle("Inlet end of the bore, section y = 0", fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(HERE / "inlet_section.png"))
