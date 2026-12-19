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
    def __init__(self, V, F, feature_edges=None, source="", orient=True,
                 tri_region=None, regions=None, group=None):
        """orient=False keeps the winding of F as given (open surfaces, e.g. the wall
        part of an internal-flow domain, have no meaningful enclosed volume).

        tri_region / regions: per-triangle region id and the region table
        [{'name': 'wall', 'kind': 'wall'}, {'name': 'inlet', 'kind': 'open', ...}, ...];
        by default the whole surface is one 'wall' region.  group: per-triangle group id
        (CAD face tag of a STEP file)."""
        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.F = np.ascontiguousarray(F, dtype=np.int64)
        self.source = source
        self.source_path = ""
        self._orient = orient
        self.nonmanifold_verts = set()
        self._build(feature_edges or set())
        nF = len(self.F)
        self.tri_region = (np.zeros(nF, dtype=np.int64) if tri_region is None
                           else np.ascontiguousarray(tri_region, dtype=np.int64))
        self.regions = regions if regions is not None else [dict(name="wall", kind="wall")]
        self.group = (np.zeros(nF, dtype=np.int64) if group is None
                      else np.ascontiguousarray(group, dtype=np.int64))

    # ---- regions (wall / open) ---------------------------------------------- #
    @property
    def open_regions(self):
        """Indices of the regions of kind 'open' (inlets / outlets)."""
        return [i for i, r in enumerate(self.regions) if r["kind"] == "open"]

    @property
    def has_openings(self):
        return bool(self.open_regions)

    @property
    def wall_mask(self):
        """Boolean per triangle: True where the triangle belongs to a wall region."""
        kinds = np.array([r["kind"] == "wall" for r in self.regions])
        return kinds[self.tri_region]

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
        if self.enclosed_volume < 0 and self._orient:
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
        """Ordered ring per vertex.

        closed fan : [TC(t0), EM(v,s0), TC(t1), EM(v,s1), ...]                (closed=True)
        open fan   : [EM(v,a), TC(t1), EM(v,b1), ..., TC(tk), EM(v,z)]         (closed=False)
                     (a boundary vertex of an open surface; its median-dual polygon is
                     [v] + ring).  A vertex whose triangles form more than one fan
                     (pinched surface) is recorded in `nonmanifold_verts`."""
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
            nexts = set(nx for _, nx in fan.values())
            starts = [p for p in fan if p not in nexts]
            if starts:                                   # open fan: walk the chain from its start
                ring = [("E", self.eid(v, starts[0]))]
                prev = starts[0]
                n_tri = 0
                while prev in fan:
                    t, nxt = fan[prev]
                    ring.append(("T", t))
                    ring.append(("E", self.eid(v, nxt)))
                    prev = nxt
                    n_tri += 1
                if len(starts) > 1 or n_tri != len(fan):
                    self.nonmanifold_verts.add(v)
                rings.append((ring, False))
                continue
            # closed fan: walk the cycle (next-vertex of one = prev-key of the next)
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
            if closed and guard != len(fan):
                self.nonmanifold_verts.add(v)
            rings.append((ring, closed))
        return rings

    # ---- dual polygon helpers -------------------------------------------- #
    def dual_polygon(self, v):
        """Return the ordered (K,3) points of vertex v's median-dual polygon."""
        entry = self.rings[v]
        if entry is None:
            return np.zeros((0, 3))
        ring, closed = entry
        pts = [] if closed else [self.V[v]]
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


def _read_step_gmsh(path, size=None, size_min=None, curvature=12):
    """Read a STEP file with gmsh/OpenCASCADE and triangulate every CAD face.

    Returns dict(coords, tris, cad_tag, feats, kind, has_volume): `cad_tag` is the CAD face tag of
    every triangle, `kind` maps tag -> gmsh surface type ('Plane', 'Cylinder', ...), `feats` are the
    exact CAD feature edges (1-D mesh elements of the model curves) as frozenset vertex pairs and
    `has_volume` tells whether the file contains solids (3-D entities) or only surfaces."""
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

        tris, cad_tag, kind = [], [], {}
        for dim, tag in gmsh.model.getEntities(2):
            _, _, en = gmsh.model.mesh.getElements(2, tag)
            kind[int(tag)] = gmsh.model.getType(2, tag)
            if len(en) == 0:
                continue
            t = remap(en[0].reshape(-1, 3)).astype(np.int64)
            tris.append(t); cad_tag.append(np.full(len(t), tag, dtype=np.int64))
        tris = np.vstack(tris)
        cad_tag = np.concatenate(cad_tag)

        # exact CAD feature edges = 1-D mesh elements on model curves
        feats = set()
        et1, _, en1 = gmsh.model.mesh.getElements(1)
        for arr in en1:
            seg = remap(arr.reshape(-1, 2))
            for a, b in seg:
                feats.add(frozenset((int(a), int(b))))
        has_volume = len(gmsh.model.getEntities(3)) > 0
    finally:
        gmsh.finalize()
    return dict(coords=coords, tris=tris, cad_tag=cad_tag, feats=feats, kind=kind,
                has_volume=has_volume)


def load_step(path, size=None, size_min=None, curvature=12):
    """Read a STEP file and triangulate it with gmsh (OCC kernel).

    The returned Surface keeps the CAD face tag of every triangle in `surface.group`."""
    d = _read_step_gmsh(path, size=size, size_min=size_min, curvature=curvature)
    s = Surface(d["coords"], d["tris"], feature_edges=d["feats"], source=os.path.basename(path),
                group=d["cad_tag"])
    s.source_path = os.path.abspath(path)
    s.feature_verts = set(int(x) for e in s.feature_edges for x in e)
    return s


# --------------------------------------------------------------------------- #
#  internal flow: hollow bodies and flat openings
# --------------------------------------------------------------------------- #
def assign_openings(surface, names, tol_planar=1e-4):
    """Mark groups of a closed fluid-domain surface as openings (inlet / outlet).

    names: {group id: opening name}.  Adjacent triangles of open groups that carry the SAME
    name form one region; adjacent triangles with different names are refused (separate the
    openings by a strip of wall).  Every region must be flat; its plane is stored in the region
    table (`plane_point`, `plane_normal`, outward normal of the fluid domain).  Sets
    `surface.tri_region` / `surface.regions` and returns the surface."""
    from .openings import fit_plane
    F = surface.F
    nF = len(F)
    name_of_tri = np.array([names.get(int(g), "") for g in surface.group], dtype=object)
    is_open = name_of_tri != ""
    tri_region = np.zeros(nF, dtype=np.int64)
    regions = [dict(name="wall", kind="wall")]
    seen = np.zeros(nF, dtype=bool)
    for s0 in np.where(is_open)[0]:
        if seen[s0]:
            continue
        nm = name_of_tri[s0]
        comp = [int(s0)]; seen[s0] = True; stack = [int(s0)]
        while stack:
            t = stack.pop()
            a, b, c = F[t]
            for u, v in ((a, b), (b, c), (c, a)):
                for o in surface.edge_faces[surface.eid(u, v)]:
                    if o == t or not is_open[o]:
                        continue
                    if name_of_tri[o] != nm:
                        raise NotImplementedError(
                            f"openings '{nm}' and '{name_of_tri[o]}' share an edge: separate them by wall")
                    if not seen[o]:
                        seen[o] = True; comp.append(int(o)); stack.append(int(o))
        comp = np.asarray(comp)
        vid = np.unique(F[comp])
        c, n, dev = fit_plane(surface.V[vid])
        tn = surface.fnormals[comp]
        mean_n = (tn * surface.face_area[comp, None]).sum(axis=0)
        mean_n /= np.linalg.norm(mean_n)
        diam = float(np.linalg.norm(surface.V[vid].max(0) - surface.V[vid].min(0)))
        if dev > tol_planar * max(diam, 1e-300) or float((tn @ mean_n).min()) < np.cos(np.radians(5.0)):
            raise ValueError(f"opening '{nm}' is not flat (max distance from its plane {dev:.3g}); "
                             "only planar inlets / outlets are supported")
        if float(n @ mean_n) < 0:
            n = -n
        tri_region[comp] = len(regions)
        regions.append(dict(name=str(nm), kind="open", plane_point=c, plane_normal=n,
                            area=float(surface.face_area[comp].sum()), n_tris=int(len(comp))))
    surface.tri_region = tri_region
    surface.regions = regions
    return surface


def _openings_to_names(spec, info, groups_order):
    """Resolve the `openings` specification to {group id: name}.

    spec: {name: selector, ...} (see openings.make_selector).  Every selector must match at least
    one group and no group may be matched by two names."""
    from .openings import make_selector
    diag = info.get("_diag", 1.0)
    names = {}
    for name, sel in spec.items():
        f = make_selector(sel, diag)
        hit = [g for g in groups_order if f(info[g])]
        if not hit:
            raise ValueError(f"opening '{name}': the selector matches no face "
                             f"(groups: " + ", ".join(
                                 f"{g}:{info[g]['kind'] if 'kind' in info[g] else ''}"
                                 f"@({', '.join(f'{x:.3g}' for x in info[g]['center'])})" for g in groups_order) + ")")
        for g in hit:
            if g in names and names[g] != name:
                raise ValueError(f"face {g} matches both openings '{names[g]}' and '{name}'")
            names[g] = name
    return names


def load_step_domain(path, size=None, size_min=None, curvature=12, hollow=False, openings=None,
                     fluid_faces=None, cavity_threshold=0.5, cap_size=None, verbose=False):
    """Load a STEP file as the boundary of an INTERNAL-flow domain with flat openings.

    hollow=False : the STEP is the closed boundary of the fluid domain (e.g. a solid cylinder that
                   stands for the fluid in a pipe).  `openings` names the flat CAD faces that are
                   inlets / outlets.
    hollow=True  : the STEP is a hollow object: a SOLID with a bore / cavity (a pipe with wall
                   thickness, a flanged tee, ...) or open SURFACES (a tube without end caps).  The
                   fluid occupies the inside.  For a solid the faces that wet the fluid are found by
                   sky visibility (a cavity face sees the sky only through its openings, see
                   openings.classify_cavity_faces) unless `fluid_faces` selects them; every free
                   boundary loop of the wetted faces is closed by a flat cap that becomes an opening.

    openings : None | "auto" | {name: selector}   (selectors: openings.make_selector; normals are
               the outward normals of the fluid domain).  With hollow=True the caps that no selector
               claims are named opening1, opening2, ...  Without hollow, `openings` is required.
    fluid_faces : selector (hollow solids) overriding the sky-visibility classification; the group
               info it sees has the extra key 'sky' and 'normal' pointing out of the SOLID.
    cap_size : target edge length for the interior of the flat caps (default: mean boundary edge).

    Returns a Surface whose triangles are wound outward from the fluid and that carries the region
    table (wall / open regions) in `tri_region` / `regions` and the CAD face tag in `group`."""
    from . import openings as op
    d = _read_step_gmsh(path, size=size, size_min=size_min, curvature=curvature)
    V = d["coords"]; F = d["tris"]; G = d["cad_tag"]
    diag_all = float(np.linalg.norm(V.max(0) - V.min(0)))
    extra = {t: dict(kind=k) for t, k in d["kind"].items()}

    F, nflip, ok = op.orient_consistently(F)
    if not ok:
        raise ValueError("the CAD surface triangulation is not consistently orientable")

    cap_tags = []
    if hollow:
        if d["has_volume"]:
            tri = V[F]
            vol = float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])).sum() / 6.0)
            if vol < 0:
                F = F[:, ::-1].copy()                       # now wound outward from the solid
            groups = np.unique(G)
            sky = op.sky_visibility(V, F, G)
            info = op.group_info(V, F, G, extra={g: dict(kind=extra[g]["kind"], sky=sky[g]) for g in groups})
            info["_diag"] = diag_all
            if fluid_faces is not None:
                sel = op.make_selector(fluid_faces, diag_all)
                fluid = [int(g) for g in groups if sel(info[int(g)])]
            else:
                fluid = [int(g) for g in groups if sky[int(g)] < cavity_threshold]
            if verbose:
                for g in groups:
                    print(f"    face {int(g):3d} {extra[int(g)]['kind']:<10s} sky={sky[int(g)]:.2f} "
                          f"{'FLUID' if int(g) in fluid else 'solid'}")
            if not fluid:
                raise ValueError("hollow=True: no face of the solid was found that bounds a cavity; "
                                 "select the wetted faces with fluid_faces={'tags': [...]}")
            if len(fluid) == len(groups):
                raise ValueError("hollow=True: every face wets the fluid - this is a closed fluid-domain "
                                 "surface, use hollow=False (and name the openings)")
            keep = np.isin(G, fluid)
            F = F[keep][:, ::-1].copy()                      # wound outward from the FLUID now
            G = G[keep]
        # (open surfaces: nothing to select; the winding sense is fixed by the closed volume below)
        used = np.unique(F)
        remap = -np.ones(len(V), dtype=np.int64); remap[used] = np.arange(len(used))
        V = V[used]; F = remap[F]
        feats = set()
        for e in d["feats"]:
            a, b = tuple(e)
            if remap[a] >= 0 and remap[b] >= 0:
                feats.add(frozenset((int(remap[a]), int(remap[b]))))
        # close every free boundary loop with a flat cap (exact boundary vertices)
        loops = op.free_boundary_loops(F)
        Vs = [V]; Fs = [F]; Gs = [G]
        nV = len(V)
        for k, loop in enumerate(loops):
            P = V[loop]
            c, n, dev = op.fit_plane(P)
            ext = float(np.linalg.norm(P.max(0) - P.min(0)))
            if dev > 1e-4 * ext:
                raise ValueError(f"free boundary loop {k} is not planar (deviation {dev:.3g}): "
                                 "only flat inlets / outlets are supported")
            n_cap = op.newell_normal(P[::-1]); n_cap /= np.linalg.norm(n_cap)
            el = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
            pts, tr = op.triangulate_planar_region([P], n_cap, size_max=cap_size or float(el.mean()))
            # new vertices: loop vertices keep their ids, the rest are appended
            ids = np.concatenate([loop, nV + np.arange(len(pts) - len(loop))])
            Vs.append(pts[len(loop):]); nV += len(pts) - len(loop)
            Fs.append(ids[tr])
            tag = -(k + 1)
            Gs.append(np.full(len(tr), tag, dtype=np.int64)); cap_tags.append(tag)
            extra[tag] = dict(kind="Cap")
        V = np.vstack(Vs); F = np.vstack(Fs); G = np.concatenate(Gs)
    else:
        feats = d["feats"]
        if openings is None or (isinstance(openings, str) and openings == "auto"):
            raise ValueError("hollow=False needs `openings` ({name: selector}) to say which faces are "
                             "inlets / outlets; or use hollow=True to cap a hollow body automatically")

    s = Surface(V, F, feature_edges=feats, source=os.path.basename(path), group=G)
    s.source_path = os.path.abspath(path)
    s.feature_verts = set(int(x) for e in s.feature_edges for x in e)
    if not s.is_watertight:
        raise ValueError("the fluid-domain surface is not watertight after selecting / capping faces")
    if s.nonmanifold_verts:
        raise ValueError(f"the fluid-domain surface has {len(s.nonmanifold_verts)} non-manifold vertices")

    info = op.group_info(s.V, s.F, s.group, extra=extra)
    info["_diag"] = diag_all
    groups_order = sorted(g for g in info if g != "_diag")
    spec = openings if isinstance(openings, dict) else {}
    names = _openings_to_names(spec, info, groups_order)
    n_auto = 0
    for t in cap_tags:                                      # unclaimed caps -> opening1, opening2, ...
        if t not in names:
            n_auto += 1
            names[t] = f"opening{n_auto}"
    if names:
        assign_openings(s, names)
    return s


def load_surface(path, **kw):
    ext = os.path.splitext(path)[1].lower()
    hollow = kw.get("hollow", False)
    openings = kw.get("openings")
    if isinstance(openings, str) and not hollow:
        raise ValueError("openings='auto' is only meaningful with hollow=True; otherwise give {name: selector}")
    if ext in (".stl",):
        if hollow:
            raise NotImplementedError("hollow=True needs a STEP file (CAD faces); an STL carries no face "
                                      "information - give the closed fluid-domain surface and `openings`")
        s = load_stl(path, feature_angle=kw.get("feature_angle", 40.0),
                     weld_tol=kw.get("weld_tol", 1e-8))
        if isinstance(openings, dict) and openings:
            from . import openings as op
            s.group = op.smooth_patches(s, kw.get("feature_angle", 40.0))
            diag = float(np.linalg.norm(s.V.max(0) - s.V.min(0)))
            info = op.group_info(s.V, s.F, s.group)
            info["_diag"] = diag
            names = _openings_to_names(openings, info, sorted(g for g in info if g != "_diag"))
            assign_openings(s, names)
        return s
    if ext in (".step", ".stp"):
        if hollow or (isinstance(openings, dict) and openings):
            return load_step_domain(path, size=kw.get("size"), size_min=kw.get("size_min"),
                                    curvature=kw.get("curvature", 12), hollow=hollow, openings=openings,
                                    fluid_faces=kw.get("fluid_faces"),
                                    cavity_threshold=kw.get("cavity_threshold", 0.5),
                                    cap_size=kw.get("cap_size"), verbose=kw.get("verbose", False))
        return load_step(path, size=kw.get("size"),
                         size_min=kw.get("size_min"),
                         curvature=kw.get("curvature", 12))
    raise ValueError(f"unsupported geometry format: {ext}")
