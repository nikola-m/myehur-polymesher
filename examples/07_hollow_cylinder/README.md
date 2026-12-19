# 07 - hollow cylinder, internal flow with un-inflated inlet/outlet

A hollow STEP solid (R_out 0.6, R_in 0.5, L 5 along z) is meshed **inside the bore**.
Only the bore wall gets boundary-layer prisms; the inlet (z=0) and outlet (z=L) are
flat openings without inflation layers.

| file | purpose |
|---|---|
| `make_step.py` | writes `../data/hollow_cylinder.step` (already shipped) |
| `mesh_cylinder.py` | meshes (`hollow=True`, `openings=` inlet/outlet by normal), writes the freeCappuccino case: `polyMesh/`, `0/U`, `input.nml`, VTK templates |
| `check_pipe.py` | Hagen-Poiseuille check of the solver result |
| `plot_section.py` | before/after y=0 section figure (`inlet_section.png`) |

```
python3 mesh_cylinder.py  /tmp/pipe            # mesh + case files
cd /tmp/pipe && cappuccino input.nml monitor restart     # SIMPLE, laminar, Re_D = 20, ~6 s
python3 check_pipe.py /tmp/pipe                # compare with analytic solution
```
`NUMSTEP=...` env variable changes the iteration cap (default 400; the run
converges in ~225 iterations).

Result (14 485 cells; patches inlet 1032 / outlet 1026 / wall 1910 faces;
circumcenter dual + 8 smoothing passes): all cells positive, watertight,
max non-orthogonality 74.5 deg (mean 7.7), max skewness 0.44. freeCappuccino:
mean slab velocity 1.004, centreline 1.998 (analytic 2.0), dp/dz -1.591 vs -1.600
(-0.6 %).

`inlet_section.png`: the same bore meshed with the old behaviour (closed cylinder,
all faces inflated, left) and with openings (right): the inlet is flat, with no
prisms on it.
