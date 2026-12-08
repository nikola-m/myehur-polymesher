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
    # boundary rows: name type nFaces startFace, header commented, startFace 1-based
    lines = [l.rstrip() for l in open(pm / "boundary") if l.strip()]
    assert lines[0].startswith("#")
    first = lines[1].split()
    assert len(first) == 4 and int(first[3]) == numInner + 1
    # reports max face size (nomax caveat)
    assert info["max_face_nodes"] >= 3
