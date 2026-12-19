"""
polymesher - hybrid polyhedral CFD mesh generator (rewrite).

Phase 1 exposes the geometry front-end.
"""
from .geometry import Surface, load_surface, load_stl, load_step, load_step_domain, assign_openings
from .mesh import PolyMesh
from .prisms import build_layer_block
from .core_tet import build_core_tets, write_tets_vtu
from .dual import build_dual
from .assemble import assemble_hybrid
from .openfoam import write_openfoam
from .freeCappuccino import write_freecappuccino
from .quality import check_mesh, format_report
from .orchestrator import generate, Config
from . import accel
from . import openings

__all__ = ["Surface", "load_surface", "load_stl", "load_step",
           "PolyMesh", "build_layer_block",
           "build_core_tets", "write_tets_vtu", "build_dual",
           "assemble_hybrid", "write_openfoam", "write_freecappuccino",
           "check_mesh", "format_report", "generate", "Config", "accel",
           "load_step_domain", "assign_openings", "openings"]
