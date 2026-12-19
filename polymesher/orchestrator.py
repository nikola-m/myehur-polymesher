"""
orchestrator.py  (Phase 6)
==========================
One entry point, `generate(...)`, that runs the whole pipeline:

    load surface -> boundary-layer prisms -> tetrahedral core -> polyhedral dual
                 -> weld into a hybrid PolyMesh -> quality report -> write output

Example
-------
    from polymesher import generate
    mesh, report = generate("part.step", n_layers=12, ratio=1.2, grow="outward",
                            core_size=0.3, outdir="run1",
                            formats=("openfoam", "freecappuccino"))
"""

from __future__ import annotations
import time
from dataclasses import dataclass, field
import numpy as np

from .geometry import load_surface, Surface
from .prisms import build_layer_block
from .core_tet import build_core_tets
from .dual import build_dual
from .assemble import assemble_hybrid
from .openfoam import write_openfoam
from .freeCappuccino import write_freecappuccino
from .quality import check_mesh, format_report


@dataclass
class Config:
    # geometry
    stl_size: float = None            # facet size for STEP / weld tol for STL
    # internal flow: hollow bodies and openings (inlets / outlets get no boundary layers)
    hollow: bool = False              # STEP is a hollow object (solid with a bore, or open surfaces): mesh its inside
    openings: object = None           # {name: selector} naming the flat inlet/outlet faces (see openings.make_selector)
    fluid_faces: object = None        # hollow solids: selector overriding the automatic detection of the wetted faces
    cavity_threshold: float = 0.5     # hollow solids: a face with sky visibility below this wets the fluid
    opening_size: float = None        # edge length inside the openings (default core_size, else rim edge length)
    # boundary layers
    n_layers: int = 10
    ratio: float = 1.2
    total_thickness: float = None
    first_layer: float = None
    grow: str = "outward"             # outward = external flow, inward = internal
    smooth_passes: int = 5
    snap: bool = False                # project wall corners onto the true surface
    # core
    bbox: tuple = None                # ((xmin,ymin,zmin),(xmax,ymax,zmax)); auto if None
    domain_margin: float = 4.0        # auto box half-size = margin * body half-extent
    core_size: float = None
    box_size: float = None
    core_size_near: float = None      # graded core: spacing next to the cap (default: mean cap edge)
    core_growth: float = None         # graded core: spacing growth rate dh/dd (None = uniform core_size)
    core_near_dist: float = 0.0       # graded core: distance from the cap with constant spacing
    refine_boxes: list = None         # graded core: [((x0,y0,z0),(x1,y1,z1), h), ...]
    minratio: float = 1.3
    dual_type: str = "median"         # median | circumcenter
    smooth_iters: int = 0             # Laplacian passes on interior dual nodes
    backend: str = "auto"             # inside-surface kernel: auto | numpy | numba | gpu
    # output
    outdir: str = "polymesher_case"
    formats: tuple = ("openfoam",)    # subset of {openfoam, freecappuccino, vtu}
    patch_types: dict = field(default_factory=dict)
    fc_vtk_templates: bool = False    # freeCappuccino: also write vtk/mesh/*.vtu|vtp templates for its VTK output
    verbose: bool = True


def _auto_bbox(surface, margin):
    lo = surface.V.min(0); hi = surface.V.max(0)
    c = 0.5 * (lo + hi); h = 0.5 * (hi - lo)
    h = np.maximum(h, 1e-6 * h.max())
    return (c - margin * h, c + margin * h)


def _log(cfg, msg):
    if cfg.verbose:
        print(msg, flush=True)


def generate(geometry, config=None, **overrides):
    cfg = config or Config()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise TypeError(f"unknown config option: {k}")
        setattr(cfg, k, v)

    t0 = time.time()
    _log(cfg, "polymesher: hybrid polyhedral mesh generator")

    # 1. geometry
    if isinstance(geometry, Surface):
        s = geometry
    else:
        kw = {}
        if cfg.stl_size:
            kw["size"] = cfg.stl_size
        if cfg.hollow or cfg.openings:
            kw.update(hollow=cfg.hollow, openings=cfg.openings, fluid_faces=cfg.fluid_faces,
                      cavity_threshold=cfg.cavity_threshold)
        s = load_surface(geometry, **kw)
    wt = "watertight" if s.is_watertight else "NOT watertight"
    nb = f", {s.n_components} bodies" if s.n_components > 1 else ""
    _log(cfg, f"[1/5] geometry: {len(s.V)} verts, {len(s.F)} tris, {wt}{nb}, "
              f"{len(s.feature_edges)} feature edges")
    if s.has_openings:
        if cfg.grow == "outward":
            cfg.grow = "inward"
            _log(cfg, "      openings given -> internal flow (grow='inward')")
        desc = ", ".join(f"{s.regions[i]['name']} (area {s.regions[i]['area']:.4g})" for i in s.open_regions)
        _log(cfg, f"      openings, no boundary layers there: {desc}")

    # 2. boundary layers
    t = time.time()
    block, cap, meta = build_layer_block(
        s, n_layers=cfg.n_layers, ratio=cfg.ratio,
        total_thickness=cfg.total_thickness, first_layer=cfg.first_layer,
        grow=cfg.grow, smooth_passes=cfg.smooth_passes, snap=cfg.snap,
        opening_size=(cfg.opening_size or cfg.core_size) if s.has_openings else None)
    snapmsg = ""
    if meta.get("snap", {}).get("applied"):
        snapmsg = f", snapped (max {meta['snap']['max_disp']:.3g})"
    _log(cfg, f"[2/5] prisms: {cfg.n_layers} layers, ratio {cfg.ratio}, "
              f"{cfg.grow} -> {block.n_cells} cells "
              f"(thickness {meta['total_thickness']:.3g}"
              f"{', scaled '+format(meta['thickness_scale'],'.2f') if meta['thickness_scale']<1 else ''}"
              f"{snapmsg}, {time.time()-t:.1f}s)")

    if not meta.get("valid", True):
        _log(cfg, "  WARNING: no valid boundary-layer block even after backing the thickness off "
                  f"{8} times - reduce n_layers / total_thickness")

    # 3. core tets
    region = "external" if cfg.grow == "outward" else "internal"
    bbox = cfg.bbox
    if region == "external" and bbox is None:
        bbox = _auto_bbox(s, cfg.domain_margin)
    t = time.time()
    core = build_core_tets(cap, bbox=bbox, region=region,
                           minratio=cfg.minratio, core_size=cfg.core_size,
                           box_size=cfg.box_size, backend=cfg.backend,
                           core_size_near=cfg.core_size_near, core_growth=cfg.core_growth,
                           core_near_dist=cfg.core_near_dist, refine_boxes=cfg.refine_boxes)
    _log(cfg, f"[3/5] core: {region}, core_size={cfg.core_size} -> "
              f"{len(core['tets'])} tets ({time.time()-t:.1f}s)")

    # 4. dual
    t = time.time()
    dual = build_dual(core, dual_type=cfg.dual_type, smooth_iters=cfg.smooth_iters)
    extra = "" if cfg.dual_type == "median" else \
        f", {cfg.dual_type}, {getattr(dual, '_circ_fallback', 0)} centroid-fallbacks"
    sm = f", smooth×{cfg.smooth_iters}" if cfg.smooth_iters else ""
    _log(cfg, f"[4/5] polyhedral dual -> {dual.n_cells} cells{extra}{sm} "
              f"({time.time()-t:.1f}s)")

    # 5. assemble
    t = time.time()
    mesh = assemble_hybrid(block, cap, core, dual)
    _log(cfg, f"[5/5] assembled hybrid -> {mesh.n_cells} cells "
              f"({time.time()-t:.1f}s)")

    # quality report
    report = check_mesh(mesh)
    _log(cfg, format_report(report))
    if not report["watertight"]:
        _log(cfg, "  WARNING: mesh is not watertight - check inputs")

    # output
    written = {}
    for fmt in cfg.formats:
        if fmt == "openfoam":
            written["openfoam"] = write_openfoam(mesh, cfg.outdir, cfg.patch_types)
            _log(cfg, f"  wrote OpenFOAM -> {cfg.outdir}/constant/polyMesh")
        elif fmt == "freecappuccino":
            info = write_freecappuccino(mesh, cfg.outdir, cfg.patch_types,
                                        vtk_templates=cfg.fc_vtk_templates)
            written["freecappuccino"] = info
            _log(cfg, f"  wrote freeCappuccino -> {cfg.outdir}/polyMesh")
        elif fmt == "vtu":
            path = f"{cfg.outdir}/hybrid.vtu"
            import os
            os.makedirs(cfg.outdir, exist_ok=True)
            mesh.write_vtu(path)
            written["vtu"] = path
            _log(cfg, f"  wrote VTU -> {path}")
        else:
            raise ValueError(f"unknown format: {fmt}")

    if s.has_openings:
        report["openings"] = {s.regions[i]["name"]: float(s.regions[i]["area"]) for i in s.open_regions}
    report["outputs"] = written
    report["runtime_s"] = time.time() - t0
    _log(cfg, f"done in {report['runtime_s']:.1f}s")
    return mesh, report
