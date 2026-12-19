"""Internal flow with hollow bodies and flat openings (inlet / outlet): no boundary layers on the openings."""
import math
import numpy as np
import pytest

from polymesher import (load_surface, load_step_domain, build_layer_block, build_core_tets, build_dual,
                        assemble_hybrid, check_mesh, generate, write_freecappuccino)
from polymesher import openings as op
from conftest import is_watertight

R_IN, R_OUT, LEN = 0.5, 0.6, 3.0
SIZE = 0.17


def _write(path, build):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


@pytest.fixture(scope="session")
def tubes(tmp_path_factory):
    d = tmp_path_factory.mktemp("tubes")
    paths = {}

    def hollow_solid(o):                      # pipe with wall thickness: the fluid is the bore
        a = o.addCylinder(0, 0, 0, 0, 0, LEN, R_OUT)
        b = o.addCylinder(0, 0, -0.1, 0, 0, LEN + 0.2, R_IN)
        o.cut([(3, a)], [(3, b)])

    def solid_cyl(o):                         # the fluid domain itself
        o.addCylinder(0, 0, 0, 0, 0, LEN, R_IN)

    def oblique(o):                           # end cut by a plane tilted 25 degrees
        c = o.addCylinder(0, 0, 0, 0, 0, LEN, R_IN)
        box = o.addBox(-2, -2, 2.2, 4, 4, 2)
        o.rotate([(3, box)], 0, 0, 2.6, 0, 1, 0, math.radians(25))
        o.cut([(3, c)], [(3, box)])

    def tee(o):                               # hollow T-piece: three openings
        a = o.addCylinder(0, 0, 0, 0, 0, 4, 0.6)
        b = o.addCylinder(0, 0, 2, 0, 2.5, 0, 0.45)
        outer, _ = o.fuse([(3, a)], [(3, b)])
        a2 = o.addCylinder(0, 0, -0.2, 0, 0, 4.4, 0.5)
        b2 = o.addCylinder(0, 0, 2, 0, 2.7, 0, 0.35)
        bore, _ = o.fuse([(3, a2)], [(3, b2)])
        o.cut(outer, bore)

    for name, fn in (("hollow", hollow_solid), ("solid", solid_cyl), ("oblique", oblique), ("tee", tee)):
        _write(d / f"{name}.step", fn)
        paths[name] = str(d / f"{name}.step")

    import gmsh                               # open tube: lateral surface only, no end caps, no solid
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        o = gmsh.model.occ
        c = o.addCylinder(0, 0, 0, 0, 0, LEN, R_IN)
        o.synchronize()
        o.remove([(3, c)])
        o.synchronize()
        o.remove([(2, t) for _, t in gmsh.model.getEntities(2) if gmsh.model.getType(2, t) == "Plane"])
        o.synchronize()
        gmsh.write(str(d / "sheet.step"))
        paths["sheet"] = str(d / "sheet.step")
        gmsh.model.remove()
        o.addCylinder(0, 0, 0, 0, 0, LEN, R_IN)
        o.synchronize()
        gmsh.option.setNumber("Mesh.MeshSizeMax", SIZE)
        gmsh.model.mesh.generate(2)
        gmsh.write(str(d / "solid.stl"))
        paths["stl"] = str(d / "solid.stl")
    finally:
        gmsh.finalize()
    return paths


INOUT = {"inlet": {"normal": [0, 0, -1]}, "outlet": {"normal": [0, 0, 1]}}
LAYERS = dict(n_layers=4, ratio=1.3, first_layer=0.02, core_size=0.25, stl_size=SIZE, formats=(), verbose=False)


def _poly_area(r, n_edges):
    return 0.5 * n_edges * r * r * math.sin(2 * math.pi / n_edges)


# ------------------------------------------------------------------ geometry --
def test_hollow_solid_finds_bore_and_caps_it(tubes):
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True)
    assert s.is_watertight and s.enclosed_volume > 0
    assert s.has_openings and len(s.open_regions) == 2
    assert abs(s.enclosed_volume - math.pi * R_IN ** 2 * LEN) < 0.03 * math.pi * R_IN ** 2 * LEN
    wall = s.wall_mask
    # no wall triangle lies on an end plane: those are the openings
    zc = s.V[s.F].mean(axis=1)[:, 2]
    assert not np.any(wall & ((zc < 1e-9) | (zc > LEN - 1e-9)))
    # the wall is the bore (radius R_IN), not the outer surface
    r = np.hypot(*s.V[np.unique(s.F[wall])][:, :2].T)
    assert np.allclose(r, R_IN, atol=1e-6)


def test_hollow_solid_names_openings_by_selectors(tubes):
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True, openings=INOUT)
    names = {s.regions[i]["name"]: s.regions[i] for i in s.open_regions}
    assert set(names) == {"inlet", "outlet"}
    assert np.allclose(names["inlet"]["plane_normal"], [0, 0, -1])
    assert np.allclose(names["outlet"]["plane_normal"], [0, 0, 1])
    assert names["inlet"]["plane_point"][2] == pytest.approx(0.0, abs=1e-9)
    assert names["outlet"]["plane_point"][2] == pytest.approx(LEN, abs=1e-9)


def test_open_surface_tube_is_capped(tubes):
    s = load_surface(tubes["sheet"], size=SIZE, hollow=True)
    assert s.is_watertight and len(s.open_regions) == 2
    assert s.enclosed_volume == pytest.approx(math.pi * R_IN ** 2 * LEN, rel=0.03)


def test_closed_fluid_solid_with_named_end_faces(tubes):
    s = load_surface(tubes["solid"], size=SIZE, openings={"inlet": {"plane": ([0, 0, 0], [0, 0, -1])},
                                                            "outlet": {"box": ([-1, -1, LEN - 0.1], [1, 1, LEN + 0.1])}})
    assert sorted(s.regions[i]["name"] for i in s.open_regions) == ["inlet", "outlet"]


def test_stl_openings_by_normal(tubes):
    s = load_surface(tubes["stl"], openings=INOUT)
    assert sorted(s.regions[i]["name"] for i in s.open_regions) == ["inlet", "outlet"]


def test_selector_errors(tubes):
    with pytest.raises(ValueError, match="matches no face"):
        load_surface(tubes["solid"], size=SIZE, openings={"inlet": {"normal": [1, 0, 0]}})
    with pytest.raises(ValueError, match="needs `openings`"):
        load_step_domain(tubes["solid"], size=SIZE)             # closed fluid solid without any opening named
    with pytest.raises(ValueError, match="cavity"):
        load_surface(tubes["solid"], size=SIZE, hollow=True)      # nothing hollow about a solid cylinder
    with pytest.raises(ValueError, match="only meaningful"):
        load_surface(tubes["solid"], size=SIZE, openings="auto")


def test_fluid_faces_override(tubes):
    # force the outer cylinder (tag 1) to be the 'fluid' wall: the caps then close the outside surface
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True, fluid_faces={"tags": [1]})
    assert s.enclosed_volume == pytest.approx(math.pi * R_OUT ** 2 * LEN, rel=0.03)


def test_free_boundary_loops_and_planar_triangulation():
    th = np.linspace(0, 2 * np.pi, 13)[:-1]
    P = np.stack([np.cos(th), np.sin(th), 0.3 * np.ones_like(th)], axis=1)
    pts, tris = op.triangulate_planar_region([P], [0, 0, 1], size_max=0.4)
    assert np.allclose(pts[:12], P)                      # exact boundary vertices, none added on it
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    nz = np.cross(b - a, c - a)[:, 2]
    assert (nz > 0).all()
    assert 0.5 * nz.sum() == pytest.approx(op.polygon_area_about(P, np.array([0, 0, 1.0])))
    assert len(op.free_boundary_loops(tris)) == 1
    assert op.polygon_is_simple(P[:, :2])
    bow = np.array([[0, 0], [1, 1], [1, 0], [0, 1.0]])
    assert not op.polygon_is_simple(bow)


# ----------------------------------------------------------------- prisms --
@pytest.fixture(scope="module")
def tube_block(tubes):
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True, openings=INOUT)
    block, cap, meta = build_layer_block(s, n_layers=4, ratio=1.3, first_layer=0.02, grow="inward",
                                         opening_size=0.25)
    return s, block, cap, meta


def test_prisms_cover_wall_only_and_end_flat_on_openings(tube_block):
    s, block, cap, meta = tube_block
    assert is_watertight(block) and meta["valid"] and meta["thickness_scale"] == 1.0
    nw = cap["n_wall_verts"]
    assert block.n_cells == nw * cap["n_layers"]
    assert len(np.unique(s.F[s.wall_mask])) == nw                  # prism stacks only on wall vertices
    pts = np.asarray(block.points)
    for name, z0 in (("inlet", 0.0), ("outlet", LEN)):
        fi = [i for i, p in enumerate(block.patch) if p == name]
        assert fi, "stack ends on the opening expected"
        z = np.array([pts[v][2] for i in fi for v in block.faces[i]])
        assert np.abs(z - z0).max() < 1e-12                        # in the opening plane
    # the cap meets the opening plane too: rim vertices stay in it, nothing was swept normal to it
    top = cap["nodes"]
    rim_z = top[np.isin(np.arange(len(top)), np.unique(cap["tris"][cap["tri_patch"] != "cap"]))][:, 2]
    assert np.all((np.abs(rim_z) < 1e-12) | (np.abs(rim_z - LEN) < 1e-12))
    # swept radius = bore radius minus the total thickness, at the rim
    rr = np.hypot(*top[:nw][np.abs(top[:nw][:, 2]) < 1e-12][:, :2].T)
    assert rr.max() == pytest.approx(R_IN - meta["total_thickness"], rel=1e-3)
    # the opening part of the cap is a closed planar triangulation of the swept rim
    assert set(cap["tri_patch"]) == {"cap", "inlet", "outlet"}


def test_opening_interior_not_inflated(tube_block):
    s, block, cap, meta = tube_block
    # the cap triangulation of an opening is flat (all its nodes in the plane) - no layers normal to it
    for name, z0 in (("inlet", 0.0), ("outlet", LEN)):
        t = cap["tris"][cap["tri_patch"] == name]
        assert np.abs(cap["nodes"][np.unique(t)][:, 2] - z0).max() < 1e-12


# ----------------------------------------------------------- full hybrid mesh --
@pytest.fixture(scope="module")
def tube_mesh(tubes):
    return generate(tubes["hollow"], hollow=True, openings=INOUT, **LAYERS)


def test_hybrid_mesh_with_openings_is_watertight(tube_mesh, tubes):
    mesh, rep = tube_mesh
    assert rep["watertight"] and rep["n_nonpositive"] == 0
    assert set(rep["patch_counts"]) == {"wall", "inlet", "outlet"}
    area_in = rep["patch_area"]["inlet"]
    assert area_in == pytest.approx(rep["openings"]["inlet"], rel=1e-9)     # band + core tile the opening exactly
    assert rep["patch_area"]["outlet"] == pytest.approx(rep["openings"]["outlet"], rel=1e-9)
    areas, fcs = mesh.face_geometry()
    b = np.asarray(mesh.neighbour) < 0
    assert np.abs(areas[b].sum(axis=0)).max() < 1e-12                      # closed boundary
    pat = np.array(mesh.patch)
    z = fcs[pat == "inlet"][:, 2]
    assert np.abs(z).max() < 1e-12
    n = areas[pat == "inlet"]
    assert np.allclose(n[:, :2], 0, atol=1e-12) and (n[:, 2] < 0).all()      # outward normal -z


def test_walls_inflated_openings_are_not(tube_mesh):
    mesh, rep = tube_mesh
    from polymesher.quality import cell_centroids
    areas, fcs = mesh.face_geometry()
    cc = cell_centroids(mesh)
    pat = np.array(mesh.patch); own = np.asarray(mesh.owner)
    # near-wall cells in the middle of the pipe: first layer is 0.02 thick (centre at ~0.01)
    mid = (pat == "wall") & (fcs[:, 2] > 1.0) & (fcs[:, 2] < 2.0)
    d = np.linalg.norm(cc[own[mid]] - fcs[mid], axis=1)
    assert d.mean() == pytest.approx(0.01, rel=0.2)
    # the inlet away from the walls is covered by core cells of normal size: no first-layer pancakes stacked on it
    pts = np.asarray(mesh.points)
    cells = {}
    for fi in range(len(mesh.faces)):
        for c in {int(mesh.owner[fi]), int(mesh.neighbour[fi])} - {-1}:
            cells.setdefault(c, set()).update(mesh.faces[fi])
    inner = [int(own[fi]) for fi in np.where(pat == "inlet")[0] if np.hypot(*fcs[fi][:2]) < 0.3]
    assert inner
    zext = np.array([np.ptp(pts[list(cells[c])][:, 2]) for c in inner])
    assert np.median(zext) > 4 * 0.02            # first layer height is 0.02; core cells are ~0.25


def test_oblique_opening_plane_is_respected(tubes):
    mesh, rep = generate(tubes["oblique"], openings={"inlet": {"normal": [0, 0, -1]},
                                                    "outlet": {"box": ([-1, -1, 1.5], [1, 1, 3.5])}}, **LAYERS)
    assert rep["watertight"] and rep["n_nonpositive"] == 0
    s = load_surface(tubes["oblique"], size=SIZE, openings={"inlet": {"normal": [0, 0, -1]},
                                                          "outlet": {"box": ([-1, -1, 1.5], [1, 1, 3.5])}})
    out = [r for r in s.regions if r["name"] == "outlet"][0]
    n, p = out["plane_normal"], out["plane_point"]
    assert abs(n[2] - math.cos(math.radians(25))) < 1e-3
    areas, fcs = mesh.face_geometry()
    pat = np.array(mesh.patch)
    assert np.abs((fcs[pat == "outlet"] - p) @ n).max() < 1e-9               # every outlet face in the tilted plane
    assert rep["patch_area"]["outlet"] == pytest.approx(out["area"], rel=1e-9)


def test_tee_has_three_openings(tubes):
    mesh, rep = generate(tubes["tee"], hollow=True, **LAYERS)
    assert rep["watertight"] and rep["n_nonpositive"] == 0
    assert sorted(rep["openings"]) == ["opening1", "opening2", "opening3"]
    for k, a in rep["openings"].items():
        assert rep["patch_area"][k] == pytest.approx(a, rel=1e-9)


def test_snap_and_circumcenter_keep_openings_flat(tubes):
    mesh, rep = generate(tubes["hollow"], hollow=True, openings=INOUT, snap=True,
                         dual_type="circumcenter", smooth_iters=5, **LAYERS)
    assert rep["watertight"] and rep["n_nonpositive"] == 0
    areas, fcs = mesh.face_geometry()
    pat = np.array(mesh.patch)
    assert np.abs(fcs[pat == "inlet"][:, 2]).max() < 1e-9
    assert np.abs(fcs[pat == "outlet"][:, 2] - LEN).max() < 1e-9


def test_thickness_backs_off_when_layers_do_not_fit(tubes):
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True)
    block, cap, meta = build_layer_block(s, n_layers=5, ratio=1.2, total_thickness=1.0, grow="inward")
    assert meta["valid"] and meta["thickness_scale"] < 1.0 and is_watertight(block)


def test_openings_need_inward_growth(tubes):
    s = load_surface(tubes["hollow"], size=SIZE, hollow=True)
    with pytest.raises(ValueError, match="internal-flow"):
        build_layer_block(s, n_layers=3, ratio=1.2, first_layer=0.02, grow="outward")


# ----------------------------------------------------------------- outputs --
def test_freecappuccino_patch_types_for_openings(tube_mesh, tmp_path):
    mesh, rep = tube_mesh
    write_freecappuccino(mesh, str(tmp_path))
    rows = [l.split() for l in (tmp_path / "polyMesh" / "boundary").read_text().splitlines() if not l.startswith("#")]
    assert {r[0]: r[1] for r in rows} == {"inlet": "inlet", "outlet": "outlet", "wall": "wall"}


def test_cli_hollow_with_named_openings(tubes, tmp_path):
    from polymesher.cli import main, parse_selector
    assert parse_selector("plane:0,0,0:0,0,-1") == {"plane": ([0.0, 0.0, 0.0], [0.0, 0.0, -1.0])}
    assert parse_selector("tags:3,4") == {"tags": [3, 4]}
    out = tmp_path / "cli"
    main([tubes["hollow"], "--hollow", "--opening", "inlet=normal:0,0,-1", "--opening", "outlet=normal:0,0,1",
          "--n-layers", "3", "--first-layer", "0.02", "--core-size", "0.3", "--formats", "freecappuccino",
          "-o", str(out), "-q"])
    assert (out / "polyMesh" / "boundary").read_text().count("inlet") >= 1


def test_closed_internal_flow_is_unchanged(geom):
    mesh, rep = generate(geom["sphere_stl"], n_layers=3, ratio=1.3, grow="inward", core_size=0.7,
                         formats=(), verbose=False)
    assert rep["watertight"] and set(rep["patch_counts"]) == {"wall"}
