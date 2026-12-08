"""Shared fixtures: build small, coarse test geometries once per session."""
import os
import sys
import pathlib
import numpy as np
import pytest

# make `import polymesher` work from the repo root without installation
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))


def _gmsh_sphere_stl(path, size, center=(0, 0, 0), r=1.0):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addSphere(*center, r)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _gmsh_two_spheres_stl(path, size):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addSphere(-1.2, 0, 0, 0.6)
        gmsh.model.occ.addSphere(1.2, 0, 0, 0.6)
        gmsh.model.occ.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _gmsh_sphere_step(path, r=1.0):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.occ.addSphere(0, 0, 0, r)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def _gmsh_box_hole_step(path):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        box = gmsh.model.occ.addBox(0, 0, 0, 2, 1, 1)
        cyl = gmsh.model.occ.addCylinder(1, 0.5, -0.1, 0, 0, 1.2, 0.25)
        gmsh.model.occ.cut([(3, box)], [(3, cyl)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


@pytest.fixture(scope="session")
def geom(tmp_path_factory):
    d = tmp_path_factory.mktemp("geom")
    sphere_stl = d / "sphere.stl"
    sphere_step = d / "sphere.step"
    part_step = d / "part.step"
    two_stl = d / "two.stl"
    _gmsh_sphere_stl(sphere_stl, 0.4)
    _gmsh_sphere_step(sphere_step)
    _gmsh_box_hole_step(part_step)
    _gmsh_two_spheres_stl(two_stl, 0.35)
    return dict(sphere_stl=str(sphere_stl), sphere_step=str(sphere_step),
               part_step=str(part_step), two_stl=str(two_stl))


def build_small_hybrid(path, size=None, **kw):
    """Coarse hybrid for fast tests."""
    from polymesher import (load_surface, build_layer_block, build_core_tets,
                            build_dual, assemble_hybrid)
    s = load_surface(path, size=size) if size else load_surface(path)
    grow = kw.get("grow", "outward")
    block, cap, meta = build_layer_block(
        s, n_layers=kw.get("n_layers", 4), ratio=1.3, grow=grow,
        snap=kw.get("snap", False))
    region = "external" if grow == "outward" else "internal"
    bbox = kw.get("bbox")
    if region == "external" and bbox is None:
        lo, hi = s.V.min(0), s.V.max(0)
        c = 0.5 * (lo + hi); h = 0.5 * (hi - lo)
        bbox = (c - 2.5 * h, c + 2.5 * h)
    core = build_core_tets(cap, bbox=bbox, region=region,
                           core_size=kw.get("core_size", 0.7),
                           box_size=kw.get("box_size", 0.7))
    dual = build_dual(core, dual_type=kw.get("dual_type", "median"),
                     smooth_iters=kw.get("smooth_iters", 0))
    mesh = assemble_hybrid(block, cap, core, dual)
    return dict(surface=s, block=block, cap=cap, core=core, dual=dual, mesh=mesh)


@pytest.fixture(scope="session")
def sphere_hybrid(geom):
    return build_small_hybrid(geom["sphere_stl"])


WATERTIGHT_TOL = 1e-9


def is_watertight(mesh):
    vol, clo = mesh.cell_volumes_and_closure()
    return np.abs(clo).max() < WATERTIGHT_TOL and (vol > 0).all()
