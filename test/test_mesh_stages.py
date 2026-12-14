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


def test_graded_core_conformity_volume_and_size(geom):
    """Graded octree seeding: cap preserved, volume exact, far fewer tets than a uniform core of the near size,
    and the local seed spacing grows away from the cap."""
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    bbox = ([-5, -5, -5], [5, 5, 5])
    core = build_core_tets(cap, bbox=bbox, region="external", core_size=2.0, core_size_near=0.5,
                           core_growth=0.3, core_near_dist=0.2)
    assert core["n_negative_tets"] == 0
    kd = cKDTree(core["nodes"])
    m = kd.query(cap["nodes"])[1]
    capset = set(map(tuple, np.sort(m[cap["tris"]], axis=1)))
    bf = core["boundary_faces"][core["boundary_patch"] == "cap"]
    assert capset <= set(map(tuple, np.sort(bf, axis=1)))
    tri = cap["nodes"][cap["tris"]]
    capvol = abs(np.einsum("ij,ij->i", tri[:, 0],
                 np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum() / 6)
    assert np.isclose(core["tet_volumes"].sum(), 1000.0 - capvol, rtol=1e-3)
    uniform = build_core_tets(cap, bbox=bbox, region="external", core_size=0.5, box_size=2.0)
    assert len(core["tets"]) < 0.4 * len(uniform["tets"])
    # mean tet edge length vs distance from the origin: grows
    V, T = core["nodes"], core["tets"]
    e = np.linalg.norm(V[T[:, 0]] - V[T[:, 1]], axis=1)
    r = np.linalg.norm(V[T].mean(1), axis=1)
    assert e[r > 3.5].mean() > 2.0 * e[r < 1.6].mean()


def test_graded_core_refine_box(geom):
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    bbox = ([-5, -5, -5], [5, 5, 5])
    box = ((1.5, -1.0, -1.0), (4.0, 1.0, 1.0), 0.4)           # a "wake" box behind the body
    plain = build_core_tets(cap, bbox=bbox, region="external", core_size=2.0, core_size_near=0.5, core_growth=0.4)
    wake = build_core_tets(cap, bbox=bbox, region="external", core_size=2.0, core_size_near=0.5, core_growth=0.4,
                           refine_boxes=[box])
    def n_in(core):
        c = core["nodes"]
        return int(((c >= box[0]).all(1) & (c <= box[1]).all(1)).sum())
    assert n_in(wake) > 1.5 * n_in(plain)
    assert wake["n_negative_tets"] == 0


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
