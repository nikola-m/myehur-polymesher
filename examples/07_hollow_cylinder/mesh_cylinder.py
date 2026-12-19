"""
07 - Hollow cylinder, internal flow with inlet / outlet, freeCappuccino case
============================================================================
The CAD file is a PIPE WITH WALL THICKNESS (`hollow_cylinder.step`, made by make_step.py): a solid body with a
bore.  The fluid is the bore.  With `hollow=True` polymesher

  1. finds the bore faces of the solid (a face that sees the sky only through the pipe ends),
  2. closes the two open ends of the bore with flat caps -> the openings,
  3. names the openings with `openings={...}` (outward normals of the FLUID domain: the inlet at z = 0
     looks along -z, the outlet at z = 5 along +z),
  4. grows the boundary layers on the WALL only: the layers end flat on the inlet and outlet plane, nothing is
     inflated from the inlet or outlet faces themselves.

Usage:   python3 mesh_cylinder.py [outdir]        (default: ../_output/hollow_cylinder_fc)
Then:    cd <outdir> && cappuccino input.nml monitor restart
         python3 check_pipe.py <outdir>            (Hagen-Poiseuille check of the result)
"""
import os
import sys
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
sys.path.insert(0, str(HERE))

from polymesher import generate
from make_step import make_hollow_cylinder, R_IN, LENGTH

DATA = HERE.parent / "data"
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "_output" / "hollow_cylinder_fc"

# flow: D = 2 R_IN = 1, bulk velocity 1, rho = 1, mu = 0.05  ->  Re_D = 20 (laminar, developing Poiseuille flow)
U_IN, RHO, MU = 1.0, 1.0, 0.05

INPUT_NML = """&input_parameters
              title = 'Hollow cylinder - laminar pipe flow Re_D = {Re:g}, myehur-polymesher mesh'
        mesh_format = 'myehurMesh'
              lread = F
              ltest = F
              calcU = T
               urfU = 0.6, 0.6, 0.6
               gdsU = 1.0
           cSchemeU = 'cds'
           dSchemeU = 'skewness'
            nrelaxU = 0
           lSolverU = 'bicgstab'
           maxiterU = 5
            tolAbsU = 1e-13
            tolRelU = 0.01
            pscheme = 'linear'
              calcP = T
               urfP = 0.2
           lSolverP = 'iccg'
           maxiterP = 100
            tolAbsP = 1e-12
            tolRelP = 0.01
          TurbModel = 'none'
             densit = {rho:g}
             viscos = {mu:g}
              pranl = 1.0
               beta = 1e-3
         ltransient = F
              gauss = T
            limiter = 'no-limit'
             SIMPLE = T
              ncorr = 1
              npcor = 1
           pRefCell = 1
          tolerance = 1e-7
            numstep = {numstep}
           timestep = 1.0
             nzapis = {numstep}
              maxit = 1
/
"""


def main(numstep=int(os.environ.get("NUMSTEP", 400))):
    step = DATA / "hollow_cylinder.step"
    if not step.exists():
        make_hollow_cylinder(step)

    mesh, report = generate(
        str(step),
        hollow=True,                                                  # the fluid is inside the hollow body
        openings={"inlet": {"normal": (0, 0, -1)},                    # outward normal of the fluid domain
                  "outlet": {"normal": (0, 0, 1)}},
        stl_size=0.1,                                                 # CAD facet size
        n_layers=6, ratio=1.2, first_layer=0.02,                      # inflation: walls only
        core_size=0.14,
        dual_type="circumcenter", smooth_iters=8,                   # better orthogonality (see User Guide, section 10)
        outdir=str(OUT), formats=("freecappuccino", "vtu"), fc_vtk_templates=True,
        patch_types={"inlet": "inlet", "outlet": "outlet", "wall": "wall"},
    )

    # boundary conditions for freeCappuccino (patch order of polyMesh/boundary = alphabetical)
    os.makedirs(OUT / "0", exist_ok=True)
    with open(OUT / "0" / "U", "w") as f:
        f.write(f"internalField\n  uniform\n    0 0 {U_IN:g}\nboundaryField\n")
        f.write(f"inlet\n  Dirichlet\n    uniform\n      0 0 {U_IN:g}\n")
        f.write("outlet\n  Neumann\n    zeroGradient\n")
        f.write("wall\n  Dirichlet\n    uniform\n      0 0 0\n")
    with open(OUT / "input.nml", "w") as f:
        f.write(INPUT_NML.format(Re=RHO * U_IN * 2 * R_IN / MU, rho=RHO, mu=MU, numstep=numstep))

    print("\nopenings (area):", report["openings"])
    print("patch areas    :", {k: round(v, 5) for k, v in report["patch_area"].items()})
    print(f"\nfreeCappuccino case written to {OUT}\n  cd {OUT} && cappuccino input.nml monitor restart")
    return mesh, report


if __name__ == "__main__":
    main()
