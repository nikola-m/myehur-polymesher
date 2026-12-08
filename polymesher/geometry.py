"""
geometry.py  (Phase 1)
======================
Unified geometry front-end for the hybrid polyhedral mesher.

Reads either an **STL** (discrete triangulation) or a **STEP** (BREP CAD) file
and returns a single `Surface` object carrying everything the downstream stages
need:

    V              (nV,3)  welded vertex coordinates
    F              (nF,3)  outward-oriented triangles
    fnormals       (nF,3)  unit face normals            (+ areas)
    vnormals       (nV,3)  area-weighted unit vertex normals
    feature_edges  set of frozenset({i,j})  sharp / CAD edges
    feature_verts  set of vertex ids on feature edges
    EM, TC         midpoints of unique edges / triangle centroids
    rings          per-vertex ordered median-dual polygon (ids into EM/TC)

The **median dual** is the key construction for the whole rewrite: every surface
vertex owns a polygon built from the midpoints of its incident edges and the
centroids of its incident triangles.  Adjacent vertices share those midpoint /
centroid nodes, so the dual polygons tile the surface *conformally* - which is
exactly what lets the extruded prism caps match the polyhedral-core boundary
faces at Phase 5.

STEP feature edges come exactly from the CAD topology (gmsh 1-D mesh elements on
model curves); STL feature edges are detected by dihedral angle.

NOTE (for Phase 5): gmsh's cell/vertex ordering convention differs from
OpenFOAM's polyMesh face ordering.  We never emit gmsh *volume* cells - we build
our own polyhedra - but any place we consume gmsh connectivity we normalise
orientation explicitly (outward face normals here), so the OpenFOAM writer at
Phase 5 can rely on a single, known convention.
"""

from __future__ import annotations
import os
import numpy as np


# --------------------------------------------------------------------------- #
#  Surface container
# --------------------------------------------------------------------------- #
def _connected_components(n, edges):
    """Per-vertex component id via union-find on undirected edges."""
    parent = np.arange(n)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    for a, b in edges:
        ra, rb = find(int(a)), find(int(b))
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    return comp.astype(np.int64).ravel()


class Surface:
    def __init__(self, V, F, feature_edges=None, source=""):
        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.F = np.ascontiguousarray(F, dtype=np.int64)
        self.source = source
        self.source_path = ""
        self._build(feature_edges or set())

    # ---- construction ----------------------------------------------------- #
    def _build(self, feature_edges):
        V, F = self.V, self.F
        tri = V[F]                                             # (nF,3,3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        area2 = np.linalg.norm(n, axis=1)
        self.face_area = 0.5 * area2
        with np.errstate(invalid="ignore", divide="ignore"):
            self.fnormals = n / area2[:, None]
        self.fnormals[~np.isfinite(self.fnormals)] = 0.0

        # enforce globally-outward orientation (assumes watertight solid)
        self.enclosed_volume = float(
            np.einsum("ij,ij->i", tri[:, 0], n).sum() / 6.0)
        if self.enclosed_volume < 0:
            self.F = F = F[:, ::-1].copy()
            self.fnormals = -self.fnormals
            self.enclosed_volume = -self.enclosed_volume

        # area-weighted vertex normals
        vn = np.zeros_like(V)
        w = self.fnormals * self.face_area[:, None]
        for k in range(3):
            np.add.at(vn, F[:, k], w)
        ln = np.linalg.norm(vn, axis=1)
        ln[ln == 0] = 1.0
        self.vnormals = vn / ln[:, None]

        # unique undirected edges + edge->faces adjacency
        e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        e_sorted = np.sort(e, axis=1)
        uniq, inv = np.unique(e_sorted, axis=0, return_inverse=True)
        inv = inv.ravel()
        self.edges = uniq                                     # (nE,2)
        self.EM = 0.5 * (V[uniq[:, 0]] + V[uniq[:, 1]])       # edge midpoints
        self.TC = tri.mean(axis=1)                            # tri centroids

        # face id per (3*nF) half-edge, to get the 1-2 faces of each edge
        face_of_he = np.tile(np.arange(len(F)), 3)
        order = np.argsort(inv, kind="stable")
        inv_s = inv[order]
        faces_s = face_of_he[order]
        bnd = np.searchsorted(inv_s, np.arange(len(uniq)))
        e2f = [[] for _ in range(len(uniq))]
        for ei in range(len(uniq)):
            a = bnd[ei]
            b = bnd[ei + 1] if ei + 1 < len(uniq) else len(inv_s)
            e2f[ei] = faces_s[a:b].tolist()
        self.edge_faces = e2f
        self.is_watertight = all(len(f) == 2 for f in e2f)

        # connected components (one per body) via union-find on edges
        self.components = _connected_components(len(V), uniq)
        self.n_components = int(self.components.max()) + 1 if len(V) else 0

        # map undirected edge -> global edge id
        self._eid = {(int(a), int(b)): i for i, (a, b) in enumerate(uniq)}

        # ---- feature edges ------------------------------------------------ #
        self.feature_edges = set(feature_edges)               # from CAD, if any

        # ---- ordered median-dual ring per vertex -------------------------- #
        self.rings = self._build_rings()
        self.feature_verts = set()
        for (a, b) in self.feature_edges:
            self.feature_verts.add(a); self.feature_verts.add(b)

    def eid(self, a, b):
        if a > b:
            a, b = b, a
        return self._eid[(int(a), int(b))]

    def _build_rings(self):
        """Ordered ring [TC(t0), EM(v,s0), TC(t1), EM(v,s1), ...] per vertex."""
        F = self.F
        nV = len(self.V)
        # incident triangles per vertex, with the CCW 'next' vertex around v
        inc = [dict() for _ in range(nV)]   # v: {prev_vertex: (tri, next_vertex)}
        for t, (a, b, c) in enumerate(F):
            # ccw order a->b->c; around a: prev=c,next=b ; b: prev=a,next=c ; c: prev=b,next=a
            inc[a][int(c)] = (t, int(b))
            inc[b][int(a)] = (t, int(c))
            inc[c][int(b)] = (t, int(a))

        rings = []
        for v in range(nV):
            fan = inc[v]
            if not fan:
                rings.append(None)
                continue
            # start anywhere; walk cycle: next-vertex of one = prev-key of next
            start_prev = next(iter(fan))
            ring = []
            prev = start_prev
            guard = 0
            closed = True
            visited_first = prev
            while True:
                if prev not in fan:
                    closed = False
                    break
                t, nxt = fan[prev]
                ring.append(("T", t))
                ring.append(("E", self.eid(v, nxt)))
                prev = nxt
                guard += 1
                if prev == visited_first:
                    break
                if guard > len(fan) + 2:
                    closed = False
                    break
            rings.append((ring, closed))
        return rings

    # ---- dual polygon helpers -------------------------------------------- #
    def dual_polygon(self, v):
        """Return the ordered (K,3) points of vertex v's median-dual polygon."""
        entry = self.rings[v]
        if entry is None:
            return np.zeros((0, 3))
        ring, _ = entry
        pts = []
        for kind, idx in ring:
            pts.append(self.TC[idx] if kind == "T" else self.EM[idx])
        return np.array(pts)

    def dual_area(self, v):
        P = self.dual_polygon(v)
        if len(P) < 3:
            return 0.0
        c = P.mean(axis=0)
        a = 0.0
        for i in range(len(P)):
            a += np.linalg.norm(np.cross(P[i] - c, P[(i + 1) % len(P)] - c))
        return 0.5 * a

    # ---- reporting -------------------------------------------------------- #
    def stats(self):
        # vertex dual area should equal 1/3 of incident triangle area
        incarea = np.zeros(len(self.V))
        for k in range(3):
            np.add.at(incarea, self.F[:, k], self.face_area)
        incarea /= 3.0
        dual = np.array([self.dual_area(v) for v in range(len(self.V))])
        rings_closed = sum(1 for r in self.rings if r and r[1])
        return dict(
            source=self.source,
            n_vertices=len(self.V),
            n_triangles=len(self.F),
            n_edges=len(self.edges),
            watertight=self.is_watertight,
            enclosed_volume=self.enclosed_volume,
            total_area=float(self.face_area.sum()),
            dual_area_sum=float(dual.sum()),
            dual_vs_tri_area_max_err=float(np.max(np.abs(dual - incarea))),
            n_feature_edges=len(self.feature_edges),
            n_feature_verts=len(self.feature_verts),
            rings_closed=rings_closed,
        )

    # ---- VTK dumps -------------------------------------------------------- #
    def write_surface_vtk(self, path):
        with open(path, "w") as f:
            f.write("# vtk DataFile Version 3.0\nsurface\nASCII\nDATASET POLYDATA\n")
            f.write(f"POINTS {len(self.V)} float\n")
            for p in self.V:
                f.write(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g}\n")
            f.write(f"POLYGONS {len(self.F)} {len(self.F)*4}\n")
            for a, b, c in self.F:
                f.write(f"3 {a} {b} {c}\n")
        return path

    def write_feature_vtk(self, path):
        fe = [tuple(e) for e in self.feature_edges]
        with open(path, "w") as f:
            f.write("# vtk DataFile Version 3.0\nfeatures\nASCII\nDATASET POLYDATA\n")
            f.write(f"POINTS {len(self.V)} float\n")
            for p in self.V:
                f.write(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g}\n")
            f.write(f"LINES {len(fe)} {len(fe)*3}\n")
            for a, b in fe:
                f.write(f"2 {a} {b}\n")
        return path

    def write_dual_vtk(self, path):
        """Dump the median-dual polygons as polygons for inspection."""
        pts = []
        polys = []
        for v in range(len(self.V)):
            P = self.dual_polygon(v)
            if len(P) < 3:
                continue
            base = len(pts)
            pts.extend(P.tolist())
            polys.append([base + i for i in range(len(P))])
        with open(path, "w") as f:
            f.write("# vtk DataFile Version 3.0\ndual\nASCII\nDATASET POLYDATA\n")
            f.write(f"POINTS {len(pts)} float\n")
            for p in pts:
                f.write(f"{p[0]:.8g} {p[1]:.8g} {p[2]:.8g}\n")
            total = sum(len(p) + 1 for p in polys)
            f.write(f"POLYGONS {len(polys)} {total}\n")
            for p in polys:
                f.write(f"{len(p)} " + " ".join(map(str, p)) + "\n")
        return path


# --------------------------------------------------------------------------- #
#  Vertex welding (for STL, which stores unshared per-triangle vertices)
# --------------------------------------------------------------------------- #
def weld(V, F, tol=1e-8):
    key = np.round(V / tol).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_index=True)
    # inv gives first-occurrence indices; build a full remap instead
    _, remap = np.unique(key, axis=0, return_inverse=True)
    remap = remap.ravel()
    order = {}
    newV = []
    old2new = np.empty(len(V), dtype=np.int64)
    for i, r in enumerate(remap):
        if r not in order:
            order[r] = len(newV)
            newV.append(V[i])
        old2new[i] = order[r]
    newV = np.array(newV)
    newF = old2new[F]
    # drop degenerate triangles (collapsed by welding)
    good = (newF[:, 0] != newF[:, 1]) & (newF[:, 1] != newF[:, 2]) & (newF[:, 0] != newF[:, 2])
    return newV, newF[good]


# --------------------------------------------------------------------------- #
#  Loaders
# --------------------------------------------------------------------------- #
def _dihedral_feature_edges(surf: Surface, angle_deg=40.0):
    thr = np.cos(np.deg2rad(angle_deg))
    feats = set()
    for ei, faces in enumerate(surf.edge_faces):
        if len(faces) == 2:
            n0, n1 = surf.fnormals[faces[0]], surf.fnormals[faces[1]]
            if float(np.dot(n0, n1)) < thr:
                a, b = surf.edges[ei]
                feats.add(frozenset((int(a), int(b))))
        elif len(faces) == 1:                        # open boundary edge
            a, b = surf.edges[ei]
            feats.add(frozenset((int(a), int(b))))
    return feats


def load_stl(path, feature_angle=40.0, weld_tol=1e-8):
    import meshio
    m = meshio.read(path)
    if "triangle" not in m.cells_dict:
        raise ValueError("STL has no triangles")
    V, F = weld(m.points.astype(np.float64), m.cells_dict["triangle"], weld_tol)
    s = Surface(V, F, source=os.path.basename(path))
    s.source_path = os.path.abspath(path)
    s.feature_edges = _dihedral_feature_edges(s, feature_angle)
    s.feature_verts = set(int(x) for e in s.feature_edges for x in e)
    return s


def load_step(path, size=None, size_min=None, curvature=12):
    """Read a STEP file and triangulate it with gmsh (OCC kernel)."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("step")
        gmsh.model.occ.importShapes(path)
        gmsh.model.occ.synchronize()

        bb = gmsh.model.getBoundingBox(-1, -1)
        diag = float(np.linalg.norm(np.array(bb[3:]) - np.array(bb[:3])))
        if size is None:
            size = diag / 40.0
        gmsh.option.setNumber("Mesh.MeshSizeMax", size)
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_min or size / 5.0)
        # let curvature refine feature regions
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
        gmsh.model.mesh.generate(2)

        ntag, ncoord, _ = gmsh.model.mesh.getNodes()
        coords = ncoord.reshape(-1, 3)
        order = {int(t): i for i, t in enumerate(ntag)}
        remap = np.vectorize(order.get)

        _, _, enodes = gmsh.model.mesh.getElements(2)
        tris = remap(enodes[0].reshape(-1, 3)).astype(np.int64)

        # exact CAD feature edges = 1-D mesh elements on model curves
        feats = set()
        et1, _, en1 = gmsh.model.mesh.getElements(1)
        for arr in en1:
            seg = remap(arr.reshape(-1, 2))
            for a, b in seg:
                feats.add(frozenset((int(a), int(b))))
    finally:
        gmsh.finalize()

    # weld (curve nodes are shared already, but be safe) and rebuild feature ids
    V0 = coords
    s = Surface(V0, tris, feature_edges=feats, source=os.path.basename(path))
    s.source_path = os.path.abspath(path)
    s.feature_verts = set(int(x) for e in s.feature_edges for x in e)
    return s


def load_surface(path, **kw):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".stl",):
        return load_stl(path, feature_angle=kw.get("feature_angle", 40.0),
                        weld_tol=kw.get("weld_tol", 1e-8))
    if ext in (".step", ".stp"):
        return load_step(path, size=kw.get("size"),
                         size_min=kw.get("size_min"),
                         curvature=kw.get("curvature", 12))
    raise ValueError(f"unsupported geometry format: {ext}")
