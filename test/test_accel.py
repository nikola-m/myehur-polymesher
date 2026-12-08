import numpy as np
import pytest
from polymesher import load_surface, build_layer_block, build_core_tets, build_dual
from polymesher.accel import (weld_points, batched_face_geometry,
                              inside_surface, _inside_ref, HAVE_NUMBA)


def test_weld_points_exact():
    rng = np.random.RandomState(0)
    pts = rng.randint(0, 40, size=(5000, 3)) * 0.1
    P, inv = weld_points(pts, 1e-6)
    assert np.allclose(P[inv], pts)
    assert len(P) <= len(pts)


def test_batched_face_geometry_matches_reference(geom):
    s = load_surface(geom["sphere_stl"])
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    core = build_core_tets(cap, bbox=([-2.5, -2.5, -2.5], [2.5, 2.5, 2.5]),
                           region="external", core_size=0.9)
    dual = build_dual(core)
    A, C = batched_face_geometry(np.asarray(dual.points), dual.faces)
    Aref = np.empty((len(dual.faces), 3)); Cref = np.empty((len(dual.faces), 3))
    for i, f in enumerate(dual.faces):
        Aref[i], Cref[i] = dual._face_area_centroid(f)
    assert np.abs(A - Aref).max() < 1e-12
    assert np.abs(C - Cref).max() < 1e-10


@pytest.mark.skipif(not HAVE_NUMBA, reason="numba not available")
def test_inside_surface_numba_matches_reference(geom):
    s = load_surface(geom["sphere_stl"])
    rng = np.random.RandomState(1)
    P = rng.uniform(-1.4, 1.4, size=(4000, 3))
    ref = _inside_ref(P, s.V, s.F)
    assert np.array_equal(inside_surface(P, s.V, s.F, backend="numba"), ref)
    assert np.array_equal(inside_surface(P, s.V, s.F, backend="numpy"), ref)
    assert np.array_equal(inside_surface(P, s.V, s.F, backend="gpu"), ref)  # cpu fallback


def test_vectorised_closure_consistent(sphere_hybrid):
    mesh = sphere_hybrid["mesh"]
    vol, clo = mesh.cell_volumes_and_closure()
    # closed cells: closure ~ 0 and volumes positive
    assert np.abs(clo).max() < 1e-9
    assert (vol > 0).all()
    # total volume equals sum over boundary faces (divergence) sanity
    areas, fcs = mesh.face_geometry()
    bnd = np.asarray(mesh.neighbour) < 0
    encl = np.einsum("ij,ij->i", fcs[bnd], areas[bnd]).sum() / 3.0
    assert np.isclose(abs(encl), vol.sum(), rtol=1e-6)
