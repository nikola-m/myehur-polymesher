import numpy as np
import pytest
from scipy.spatial import cKDTree
from polymesher import load_surface, build_layer_block, build_core_tets, build_dual
from conftest import is_watertight, build_small_hybrid


# ------------------------------- prisms ---------------------------------- #
@pytest.mark.parametrize("grow", ["outward", "inward"])
def test_prism_block_watertight(geom, grow):
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=5, ratio=1.3, grow=grow)
    assert is_watertight(block)
    # cap triangulation is manifold
    T = cap["tris"]
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    _, c = np.unique(E, axis=0, return_counts=True)
    assert (c == 2).all()


def test_prism_grading_monotone(geom):
    s = load_surface(geom["sphere_stl"])
    _, _, meta = build_layer_block(s, n_layers=6, ratio=1.4, grow="outward")
    assert meta["total_thickness"] > meta["first_layer"] > 0


# -------------------------------- core ----------------------------------- #
def test_core_cap_conformity_and_volume(geom):
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    bbox = ([-2.5, -2.5, -2.5], [2.5, 2.5, 2.5])
    core = build_core_tets(cap, bbox=bbox, region="external", core_size=0.8)
    assert core["n_negative_tets"] == 0
    # every cap triangle survives as a boundary 'cap' face (100% conformity)
    kd = cKDTree(core["nodes"])
    m = kd.query(cap["nodes"])[1]
    capset = set(map(tuple, np.sort(m[cap["tris"]], axis=1)))
    bf = core["boundary_faces"][core["boundary_patch"] == "cap"]
    assert capset <= set(map(tuple, np.sort(bf, axis=1)))
    # volume: tets fill box minus cap
    tri = cap["nodes"][cap["tris"]]
    capvol = abs(np.einsum("ij,ij->i", tri[:, 0],
                 np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum() / 6)
    assert np.isclose(core["tet_volumes"].sum(), 125.0 - capvol, rtol=1e-3)


# -------------------------------- dual ----------------------------------- #
@pytest.mark.parametrize("dual_type,smooth", [("median", 0),
                                              ("circumcenter", 0),
                                              ("circumcenter", 6)])
def test_dual_watertight_and_volume(geom, dual_type, smooth):
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    core = build_core_tets(cap, bbox=([-2.5, -2.5, -2.5], [2.5, 2.5, 2.5]),
                           region="external", core_size=0.8, box_size=0.8)
    dual = build_dual(core, dual_type=dual_type, smooth_iters=smooth)
    assert is_watertight(dual)
    vol, _ = dual.cell_volumes_and_closure()
    # dual tiles the same region as the tets -> equal total volume
    assert np.isclose(vol.sum(), core["tet_volumes"].sum(), rtol=1e-6)


# ------------------------------ assembly --------------------------------- #
def test_hybrid_watertight_and_cap_consumed(sphere_hybrid):
    mesh = sphere_hybrid["mesh"]
    assert is_watertight(mesh)
    # the cap interface has been welded away -> no 'cap' patch remains
    assert "cap" not in set(mesh.patch)
    assert "wall" in set(mesh.patch)


def test_hybrid_wall_face_count(sphere_hybrid):
    mesh = sphere_hybrid["mesh"]; s = sphere_hybrid["surface"]
    n_wall = sum(1 for p in mesh.patch if p == "wall")
    assert n_wall == len(s.V)          # one wall dual polygon per surface vertex
