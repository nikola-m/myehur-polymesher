import pytest
import os
import re
import numpy as np
from polymesher import write_openfoam, write_freecappuccino


def _read_count(path):
    txt = open(path).read()
    m = re.search(r"(\d+)\s*\(", txt)
    return int(m.group(1)) if m else None


def test_openfoam_ordering(sphere_hybrid, tmp_path):
    mesh = sphere_hybrid["mesh"]
    write_openfoam(mesh, str(tmp_path))
    pm = tmp_path / "constant" / "polyMesh"
    for f in ("points", "faces", "owner", "neighbour", "boundary"):
        assert (pm / f).exists()
    n_owner = _read_count(pm / "owner")
    n_neigh = _read_count(pm / "neighbour")
    n_faces = _read_count(pm / "faces")
    assert n_owner == n_faces
    # owner<neighbour and upper-triangular for internal faces
    owner = list(map(int, re.findall(r"-?\d+", open(pm / "owner").read().split("(", 1)[1])))[:n_faces]
    neigh = list(map(int, re.findall(r"-?\d+", open(pm / "neighbour").read().split("(", 1)[1])))[:n_neigh]
    o = np.array(owner[:n_neigh]); nb = np.array(neigh)
    assert (o < nb).all()
    key = o.astype(np.int64) * 10_000_000 + nb
    assert (np.diff(key) >= 0).all()


def test_freecappuccino_format(sphere_hybrid, tmp_path):
    mesh = sphere_hybrid["mesh"]
    info = write_freecappuccino(mesh, str(tmp_path),
                                patch_types={"wall": "wall"})
    pm = tmp_path / "polyMesh"
    for f in ("points", "faces", "owner", "neighbour", "boundary", "size"):
        assert (pm / f).exists()
    size = [int(x) for x in open(pm / "size").read().split()]
    numNodes, numCells, numInner, numBnd, numFaces = size
    assert numFaces == numInner + numBnd
    faces = [l.split() for l in open(pm / "faces") if l.strip()]
    assert len(faces) == numFaces
    # 1-based indices everywhere
    allids = [int(x) for fr in faces for x in fr[1:]]
    assert min(allids) >= 1 and max(allids) <= numNodes
    assert all(int(fr[0]) == len(fr) - 1 for fr in faces)
    owner = [int(x) for x in open(pm / "owner") if x.strip()]
    assert min(owner) >= 1 and max(owner) <= numCells
    # boundary rows: name type nFaces startFace, header commented, startFace 0-based (reader: iface = startFace + i)
    lines = [l.rstrip() for l in open(pm / "boundary") if l.strip()]
    assert lines[0].startswith("#")
    first = lines[1].split()
    assert len(first) == 4 and int(first[3]) == numInner
    # reports max face size (nomax caveat)
    assert info["max_face_nodes"] >= 3


def _solver_geometry(pm):
    """Face area vectors, centroids and cell volumes the way freeCappuccino computes them (src/mesh/geometry.f90):
    every face is fanned from its FIRST node."""
    numNodes, numCells, numInner, numBnd, numFaces = [int(x) for x in open(pm / "size").read().split()]
    P = np.loadtxt(pm / "points")
    faces = [[int(x) - 1 for x in l.split()[1:]] for l in open(pm / "faces") if l.strip()]
    owner = np.array([int(x) for x in open(pm / "owner") if x.strip()]) - 1
    neigh = np.array([int(x) for x in open(pm / "neighbour") if x.strip()]) - 1
    S = np.zeros((numFaces, 3)); vol = np.zeros(numCells); clo = np.zeros((numCells, 3))
    cc = np.zeros((numCells, 3)); den = np.zeros(numCells)
    for k, f in enumerate(faces):
        for i in range(1, len(f) - 1):
            a, b, c = P[f[0]], P[f[i]], P[f[i + 1]]
            n = 0.5 * np.cross(b - a, c - a); cen = (a + b + c) / 3.0
            S[k] += n
            r = np.dot(cen, n)
            vol[owner[k]] += r / 3.0; cc[owner[k]] += 0.75 * r * cen; den[owner[k]] += r
            if k < numInner:
                vol[neigh[k]] -= r / 3.0; cc[neigh[k]] -= 0.75 * r * cen; den[neigh[k]] -= r
        clo[owner[k]] += S[k]
        if k < numInner:
            clo[neigh[k]] -= S[k]
    cc /= den[:, None]
    return dict(size=(numNodes, numCells, numInner, numBnd, numFaces), P=P, faces=faces, owner=owner, neigh=neigh,
                vol=vol, clo=clo, cc=cc)


def test_best_fan_start_twisted_quad():
    from polymesher.freeCappuccino import best_fan_start
    quad = np.array([[0, 0, 0], [1, 0, 0.3], [1, 1, 0], [0, 1, 0.3]], float)
    r, dev = best_fan_start(quad, [[0, 1, 2, 3], [0, 1, 2]])
    assert 0 <= r[0] < 4 and dev[0] >= 0 and r[1] == 0 and dev[1] == 0


def test_freecappuccino_solver_geometry(sphere_hybrid, tmp_path):
    """The geometry freeCappuccino derives from the files (fan from the first node, triangle level) is sound: positive
    volumes close to myehur's, cells closed, wall-cell centres on the fluid side of the wall face, ordering and patch
    rows consistent."""
    mesh = sphere_hybrid["mesh"]
    info = write_freecappuccino(mesh, str(tmp_path), patch_types={"wall": "wall"})
    pm = tmp_path / "polyMesh"
    g = _solver_geometry(pm)
    numNodes, numCells, numInner, numBnd, numFaces = g["size"]
    assert numFaces == numInner + numBnd == len(g["faces"]) == len(g["owner"]) and len(g["neigh"]) == numInner
    assert len(g["P"]) == numNodes and info["max_face_nodes"] == max(len(f) for f in g["faces"])
    assert (g["owner"][:numInner] < g["neigh"]).all()
    assert (np.diff(g["owner"][:numInner].astype(np.int64) * 10_000_000 + g["neigh"]) >= 0).all()
    assert np.abs(g["clo"]).max() < 1e-12
    assert (g["vol"] > 0).all()
    ref, _ = mesh.cell_volumes_and_closure()
    # the solver's fan from the first node differs from myehur's vertex-average fan for non-planar faces
    assert abs(g["vol"].sum() - ref.sum()) < 1e-3 * ref.sum()
    assert (np.abs(g["vol"] - ref) / ref).max() < 0.15 and g["vol"].min() > 0.5 * ref.min()
    rows = [l.split() for l in open(pm / "boundary") if l.strip() and not l.startswith("#")]
    assert sum(int(r[2]) for r in rows) == numBnd and int(rows[0][3]) == numInner
    # wall cells: the cell centre is on the fluid side of the wall face (positive wall distance)
    wall = [r for r in rows if r[1] == "wall"][0]
    n, sf = int(wall[2]), int(wall[3]) - 1
    d = []
    for k in range(sf, sf + n):
        f = g["faces"][k]
        Q = g["P"][f]
        tri = [(Q[0], Q[i], Q[i + 1]) for i in range(1, len(f) - 1)]
        S = sum(0.5 * np.cross(b - a, c - a) for a, b, c in tri)
        C = sum(((a + b + c) / 3.0) * np.linalg.norm(0.5 * np.cross(b - a, c - a)) for a, b, c in tri) / \
            sum(np.linalg.norm(0.5 * np.cross(b - a, c - a)) for a, b, c in tri)
        d.append(np.dot(C - g["cc"][g["owner"][k]], S) / np.linalg.norm(S))
    assert min(d) > 0


def test_freecappuccino_vtk_templates(sphere_hybrid, tmp_path):
    """vtk/mesh templates: well-formed XML, solver-visible layout (4 / 6 header lines), polyhedra consistent."""
    import xml.etree.ElementTree as ET
    mesh = sphere_hybrid["mesh"]
    write_freecappuccino(mesh, str(tmp_path), patch_types={"wall": "wall"}, vtk_templates=True)
    pm = tmp_path / "polyMesh"
    numNodes, numCells, numInner, numBnd, numFaces = [int(x) for x in open(pm / "size").read().split()]
    vtu = tmp_path / "vtk" / "mesh" / "mesh_0_0.vtu"
    head = open(vtu).read().splitlines()[:4]
    assert head[0].startswith("<VTKFile") and "<Piece" in head[2] and head[3].strip() == "<PointData>"
    assert all(len(l) < 200 for l in open(vtu))
    root = ET.parse(vtu).getroot()
    piece = root.find("UnstructuredGrid/Piece")
    assert int(piece.get("NumberOfCells")) == numCells and int(piece.get("NumberOfPoints")) == numNodes
    arr = {a.get("Name"): np.array(a.text.split(), dtype=np.int64) for a in piece.find("Cells")}
    assert (arr["types"] == 42).all() and len(arr["types"]) == numCells
    assert arr["offsets"][-1] == len(arr["connectivity"]) and arr["faceoffsets"][-1] == len(arr["faces"])
    # every face of the cell appears in the 'faces' stream: sum over cells of nFaces == internal*2 + boundary
    fs, k, nf_tot = arr["faces"], 0, 0
    for c in range(numCells):
        nf = fs[k]; nf_tot += nf; k += 1
        for _ in range(nf):
            k += 1 + fs[k]
    assert k == len(fs) and nf_tot == 2 * numInner + numBnd
    # one .vtp per patch in boundary-file order with nFaces polygons
    rows = [l.split() for l in open(pm / "boundary") if l.strip() and not l.startswith("#")]
    for ib, r in enumerate(rows, 1):
        vtp = tmp_path / "vtk" / "mesh" / f"mesh_{ib}_0.vtp"
        assert len(open(vtp).read().splitlines()[:6]) == 6
        pc = ET.parse(vtp).getroot().find("PolyData/Piece")
        assert int(pc.get("NumberOfPolys")) == int(r[2])
