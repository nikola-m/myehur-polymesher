"""Writes hollow_cylinder.step: a pipe with wall thickness (outer radius 0.6, bore radius 0.5, length 5)
along +z, built from CAD primitives with the OpenCASCADE kernel of gmsh.  The fluid lives in the bore;
the two end faces of the bore are open (inlet at z = 0, outlet at z = 5).

    python3 make_step.py [path]
"""
import sys
import pathlib

R_OUT, R_IN, LENGTH = 0.6, 0.5, 5.0


def make_hollow_cylinder(path):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        occ = gmsh.model.occ
        body = occ.addCylinder(0, 0, 0, 0, 0, LENGTH, R_OUT)
        bore = occ.addCylinder(0, 0, -0.1, 0, 0, LENGTH + 0.2, R_IN)   # sticks out of both ends -> clean cut
        occ.cut([(3, body)], [(3, bore)])
        occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


if __name__ == "__main__":
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else \
        pathlib.Path(__file__).resolve().parents[1] / "data" / "hollow_cylinder.step"
    print(make_hollow_cylinder(out))
