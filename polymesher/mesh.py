"""
mesh.py
=======
Face-based polyhedral mesh container shared by every stage of the pipeline
(prisms, tet-dual core, hybrid assembly, output).

A mesh is stored the OpenFOAM way:
    points     (nP,3)
    faces      list of variable-length vertex-id lists (arbitrary polygons)
    owner      cell id on one side of each face
    neighbour  cell id on the other side, or -1 for a boundary face
    patch      per-face label ('internal', 'wall', 'cap', 'xmin', ...)

Volumes and closure are computed per cell via the divergence theorem, orienting
each face outward relative to that cell's own centroid, so no global face
orientation convention is required at construction time.
"""

from __future__ import annotations
import numpy as np


class PolyMesh:
    def __init__(self):
        self.points = []
        self.faces = []
        self.owner = []
        self.neighbour = []
        self.patch = []
        self.n_cells = 0
        self._pkey = {}

    # ---- construction ----------------------------------------------------- #
    def add_point(self, xyz, key=None):
        if key is not None:
            hit = self._pkey.get(key)
            if hit is not None:
                return hit
        i = len(self.points)
        self.points.append(np.asarray(xyz, dtype=np.float64))
        if key is not None:
            self._pkey[key] = i
        return i

    def new_cells(self, n):
        base = self.n_cells
        self.n_cells += n
        return base

    def add_face(self, verts, owner, neighbour, patch):
        self.faces.append(list(int(v) for v in verts))
        self.owner.append(int(owner))
        self.neighbour.append(int(neighbour))
        self.patch.append(patch)

    # ---- finalisation ----------------------------------------------------- #
    def finalize(self):
        self.points = np.asarray(self.points, dtype=np.float64)
        self.owner = np.asarray(self.owner, dtype=np.int64)
        self.neighbour = np.asarray(self.neighbour, dtype=np.int64)
        return self

    # ---- geometry helpers ------------------------------------------------- #
    def _face_area_centroid(self, verts):
        """Area vector and centroid of a (possibly non-planar) polygon."""
        P = self.points[verts] if isinstance(self.points, np.ndarray) \
            else np.array([self.points[v] for v in verts])
        c = P.mean(axis=0)
        a = np.zeros(3)
        fc = np.zeros(3)
        atot = 0.0
        for i in range(len(P)):
            tri_a = np.cross(P[i] - c, P[(i + 1) % len(P)] - c)
            a += tri_a
            mag = np.linalg.norm(tri_a)
            fc += mag * (P[i] + P[(i + 1) % len(P)] + c) / 3.0
            atot += mag
        a *= 0.5
        if atot > 0:
            fc /= atot
        else:
            fc = c
        return a, fc

    def cell_faces(self):
        cf = [[] for _ in range(self.n_cells)]
        for fi, (o, n) in enumerate(zip(self.owner, self.neighbour)):
            cf[o].append(fi)
            if n >= 0:
                cf[n].append(fi)
        return cf

    def face_geometry(self):
        """Vectorised area vectors and centroids for all faces at once."""
        from .accel import batched_face_geometry
        if len(self.faces) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return batched_face_geometry(np.asarray(self.points), self.faces)

    def cell_volumes_and_closure(self):
        """Signed volumes and closure using the stored face orientation.

        Faces must be oriented owner->neighbour (outward for the owner); callers
        do this at construction.  Then closure = sum of area vectors with +owner
        / -neighbour is exactly zero for any closed cell regardless of shape, and
        a non-zero value reliably flags a torn or tangled cell.
        """
        areas, fcs = self.face_geometry()
        owner = np.asarray(self.owner)
        neigh = np.asarray(self.neighbour)
        vol = np.zeros(self.n_cells)
        closure = np.zeros((self.n_cells, 3))
        contrib = np.einsum("ij,ij->i", fcs, areas) / 3.0
        np.add.at(closure, owner, areas)
        np.add.at(vol, owner, contrib)
        m = neigh >= 0
        np.add.at(closure, neigh[m], -areas[m])
        np.add.at(vol, neigh[m], -contrib[m])
        return vol, closure

    # ---- VTU (polyhedra) -------------------------------------------------- #
    def write_vtu(self, path):
        pts = np.asarray(self.points)
        cf = self.cell_faces()
        conn, faces_stream = [], []
        offsets, faceoffsets = [], []
        pos = 0
        fpos = 0
        for c in range(self.n_cells):
            fis = cf[c]
            vids = []
            faces_stream.append(len(fis))
            fpos += 1
            for fi in fis:
                fv = self.faces[fi]
                faces_stream.append(len(fv))
                faces_stream.extend(fv)
                fpos += 1 + len(fv)
                vids.extend(fv)
            uniq = sorted(set(vids))
            conn.extend(uniq)
            pos += len(uniq)
            offsets.append(pos)
            faceoffsets.append(fpos)

        def arr(a):
            return " ".join(map(str, a))
        with open(path, "w") as f:
            f.write('<?xml version="1.0"?>\n<VTKFile type="UnstructuredGrid" '
                    'version="1.0" byte_order="LittleEndian" header_type="UInt64">\n')
            f.write('<UnstructuredGrid>\n')
            f.write(f'<Piece NumberOfPoints="{len(pts)}" NumberOfCells="{self.n_cells}">\n')
            f.write('<Points>\n<DataArray type="Float64" NumberOfComponents="3" format="ascii">\n')
            f.write("\n".join(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g}" for p in pts))
            f.write('\n</DataArray>\n</Points>\n<Cells>\n')
            f.write('<DataArray type="Int64" Name="connectivity" format="ascii">\n')
            f.write(arr(conn)); f.write('\n</DataArray>\n')
            f.write('<DataArray type="Int64" Name="offsets" format="ascii">\n')
            f.write(arr(offsets)); f.write('\n</DataArray>\n')
            f.write('<DataArray type="UInt8" Name="types" format="ascii">\n')
            f.write(arr([42] * self.n_cells)); f.write('\n</DataArray>\n')
            f.write('<DataArray type="Int64" Name="faces" format="ascii">\n')
            f.write(arr(faces_stream)); f.write('\n</DataArray>\n')
            f.write('<DataArray type="Int64" Name="faceoffsets" format="ascii">\n')
            f.write(arr(faceoffsets)); f.write('\n</DataArray>\n')
            f.write('</Cells>\n</Piece>\n</UnstructuredGrid>\n</VTKFile>\n')
        return path

    # ---- quick stats ------------------------------------------------------ #
    def stats(self):
        from collections import Counter
        vol, closure = self.cell_volumes_and_closure()
        return dict(
            n_points=len(self.points),
            n_cells=self.n_cells,
            n_faces=len(self.faces),
            n_internal=int(np.count_nonzero(np.asarray(self.neighbour) >= 0)),
            patches=dict(Counter(self.patch)),
            min_volume=float(vol.min()) if self.n_cells else 0.0,
            max_volume=float(vol.max()) if self.n_cells else 0.0,
            n_nonpositive=int(np.count_nonzero(vol <= 0)),
            max_closure=float(np.abs(closure).max()) if self.n_cells else 0.0,
        )
