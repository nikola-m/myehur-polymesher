"""
04 - CAD snapping and dual choice
=================================
Two quality controls, shown on a STEP sphere (a real CAD surface):

  * snap=True projects the wall corners onto the true CAD surface, so the wall
    represents the geometry faithfully instead of a shrunken facetisation;
  * dual_type + smooth_iters trade off interior orthogonality - the median dual
    is robust, and circumcenter *with a few smoothing passes* gives lower
    non-orthogonality (raw circumcenter alone is not recommended).

The script prints a small quality table so you can see the effect.
"""
import sys
import pathlib
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
DATA = HERE / "data"
OUT = HERE / "_output"

from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, check_mesh)

STEP = str(DATA / "sphere.step")
TRUE_VOL = 4.0 / 3.0 * np.pi


def wall_volume(m):
    areas, fcs = m.face_geometry()
    wall = np.array([p == "wall" for p in m.patch])
    return abs(np.einsum("ij,ij->i", fcs[wall], areas[wall]).sum() / 3.0)


def run(snap, dual_type, smooth):
    s = load_surface(STEP, size=0.16)
    block, cap, meta = build_layer_block(s, n_layers=10, ratio=1.25,
                                         grow="outward", snap=snap)
    core = build_core_tets(cap, bbox=([-2, -2, -2], [2, 2, 2]),
                           region="external", core_size=0.35, box_size=0.4)
    dual = build_dual(core, dual_type=dual_type, smooth_iters=smooth)
    mesh = assemble_hybrid(block, cap, core, dual)
    rep = check_mesh(mesh)
    wall_err = 100 * abs(wall_volume(block) - TRUE_VOL) / TRUE_VOL
    return rep, wall_err


print(f"{'config':38s} {'wall err%':>9s} {'nonorth max':>12s} {'mean':>6s}")
for snap, dt, sm in [(False, "median", 0),
                     (True, "median", 0),
                     (True, "circumcenter", 0),
                     (True, "circumcenter", 10)]:
    rep, werr = run(snap, dt, sm)
    label = f"snap={snap!s:5s} {dt}" + (f"+smooth{sm}" if sm else "")
    print(f"{label:38s} {werr:9.2f} {rep['nonorth_max']:12.1f} {rep['nonorth_mean']:6.1f}")

print("\nTakeaway: snapping cuts wall-volume error; circumcenter+smoothing lowers "
      "non-orthogonality. Raw circumcenter (no smoothing) can spike the max.")
