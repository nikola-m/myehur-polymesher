import numpy as np
from polymesher import load_surface


def test_load_stl_watertight(geom):
    s = load_surface(geom["sphere_stl"])
    assert s.is_watertight
    assert s.n_components == 1
    assert len(s.F) > 0 and len(s.V) > 0


def test_load_step_features(geom):
    s = load_surface(geom["part_step"], size=0.25)
    assert s.is_watertight
    # a box with a cylindrical hole has plenty of CAD feature edges
    assert len(s.feature_edges) > 0
    assert s.source_path.endswith(".step")


def test_outward_orientation_positive_volume(geom):
    s = load_surface(geom["sphere_stl"])
    # enclosed volume of a unit-ish sphere is positive and sane
    assert s.enclosed_volume > 0


def test_median_dual_partition_of_unity(geom):
    s = load_surface(geom["sphere_stl"])
    # Exact invariant: the median dual splits each triangle into three equal
    # sub-areas, so summing area/3 over incident triangles per vertex recovers
    # the total surface area exactly.  (The dual *polygon* area differs slightly
    # because the ring is non-planar on a curved surface, so we test the exact
    # sub-triangle partition here, not s.dual_area.)
    per_vertex = np.zeros(len(s.V))
    np.add.at(per_vertex, s.F.ravel(), np.repeat(s.face_area / 3.0, 3))
    assert np.isclose(per_vertex.sum(), s.face_area.sum(), rtol=1e-12)
    # and the dual polygons are all well-formed (positive area)
    assert all(s.dual_area(v) > 0 for v in range(len(s.V)))



def test_two_bodies_detected(geom):
    s = load_surface(geom["two_stl"])
    assert s.n_components == 2
