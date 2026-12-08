import numpy as np
import pytest
from polymesher import (load_surface, build_layer_block, build_core_tets,
                        build_dual, assemble_hybrid, check_mesh, generate)
from conftest import is_watertight, build_small_hybrid


def test_check_mesh_reports_watertight(sphere_hybrid):
    rep = check_mesh(sphere_hybrid["mesh"])
    assert rep["watertight"]
    assert rep["n_nonpositive"] == 0
    assert rep["closure_max"] < 1e-9
    assert rep["nonorth_max"] <= 180.0 and rep["nonorth_mean"] >= 0.0
    assert set(("n_cells", "n_faces", "skew_max")).issubset(rep)


def test_multibody_two_spheres(geom):
    s = load_surface(geom["two_stl"])
    assert s.n_components == 2
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, grow="outward")
    assert len(cap["interior_points"]) == 2
    core = build_core_tets(cap, bbox=([-3, -1.5, -1.5], [3, 1.5, 1.5]),
                           region="external", core_size=0.6, box_size=0.6)
    dual = build_dual(core)
    mesh = assemble_hybrid(block, cap, core, dual)
    assert is_watertight(mesh)
    n_wall = sum(1 for p in mesh.patch if p == "wall")
    assert n_wall == len(s.V)          # both bodies contribute wall faces


def test_snapping_improves_cad_fidelity(geom):
    s = load_surface(geom["sphere_step"])
    true = 4.0 / 3.0 * np.pi

    def wall_vol(m):
        areas, fcs = m.face_geometry()
        wall = np.array([p == "wall" for p in m.patch])
        return abs(np.einsum("ij,ij->i", fcs[wall], areas[wall]).sum() / 3.0)

    b0, _, _ = build_layer_block(s, n_layers=5, ratio=1.3, grow="outward", snap=False)
    b1, _, m1 = build_layer_block(s, n_layers=5, ratio=1.3, grow="outward", snap=True)
    assert is_watertight(b0) and is_watertight(b1)
    err0 = abs(wall_vol(b0) - true) / true
    err1 = abs(wall_vol(b1) - true) / true
    assert err1 < err0                 # snapping reduces wall-volume error
    assert m1["snap"]["applied"] and m1["snap"]["max_disp"] > 0


def test_generate_end_to_end(geom, tmp_path):
    mesh, rep = generate(geom["sphere_stl"], n_layers=4, ratio=1.3,
                        grow="outward", domain_margin=2.5, core_size=0.7,
                        outdir=str(tmp_path / "case"),
                        formats=("openfoam", "freecappuccino", "vtu"),
                        verbose=False)
    assert rep["watertight"]
    assert (tmp_path / "case" / "constant" / "polyMesh" / "faces").exists()
    assert (tmp_path / "case" / "polyMesh" / "size").exists()
    assert (tmp_path / "case" / "hybrid.vtu").exists()


def test_generate_internal_flow(geom, tmp_path):
    mesh, rep = generate(geom["sphere_stl"], n_layers=4, ratio=1.3,
                        grow="inward", core_size=0.6,
                        outdir=str(tmp_path / "int"), formats=("vtu",),
                        verbose=False)
    assert rep["watertight"]
    # internal flow has no box -> only the wall patch
    assert set(rep["patch_counts"]) == {"wall"}
