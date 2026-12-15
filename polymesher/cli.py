"""Command-line interface for polymesher."""

from __future__ import annotations
import argparse
import sys
from .orchestrator import generate, Config


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="polymesher",
        description="Hybrid polyhedral mesh generator for CFD (OpenFOAM / freeCappuccino)",
    )
    p.add_argument("geometry", help="Input geometry (STEP or STL)")
    p.add_argument("-o", "--outdir", default="polymesher_case",
                   help="Output directory (default: polymesher_case)")
    p.add_argument("--n-layers", type=int, default=10,
                   help="Number of boundary-layer cells (default: 10)")
    p.add_argument("--ratio", type=float, default=1.2,
                   help="Geometric grading ratio (default: 1.2)")
    p.add_argument("--first-layer", type=float, default=None,
                   help="First-layer thickness")
    p.add_argument("--total-thickness", type=float, default=None,
                   help="Total boundary-layer thickness")
    p.add_argument("--grow", choices=["outward", "inward"], default="outward",
                   help="outward=external flow, inward=internal (default: outward)")
    p.add_argument("--core-size", type=float, default=None,
                   help="Far-field / core cell size")
    p.add_argument("--box-size", type=float, default=None,
                   help="Box-face triangle size (defaults to core-size)")
    p.add_argument("--domain-margin", type=float, default=4.0,
                   help="Auto-box size multiplier (default: 4.0)")
    p.add_argument("--minratio", type=float, default=1.3,
                   help="Tetgen radius-edge quality (default: 1.3)")
    p.add_argument("--dual-type", choices=["median", "circumcenter"],
                   default="median", help="Dual type (default: median)")
    p.add_argument("--smooth-iters", type=int, default=0,
                   help="Laplacian smoothing iterations on dual nodes")
    p.add_argument("--snap", action="store_true",
                   help="Project wall corners onto the true CAD/STL surface")
    p.add_argument("--formats", nargs="+",
                   default=["openfoam"],
                   choices=["openfoam", "freecappuccino", "vtu"],
                   help="Output formats (default: openfoam)")
    p.add_argument("--backend", choices=["auto", "numpy", "numba", "gpu"],
                   default="auto", help="Acceleration backend (default: auto)")
    p.add_argument("-q", "--quiet", action="store_true",
                   help="Suppress progress messages")
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)

    mesh, report = generate(
        args.geometry,
        n_layers=args.n_layers,
        ratio=args.ratio,
        first_layer=args.first_layer,
        total_thickness=args.total_thickness,
        grow=args.grow,
        core_size=args.core_size,
        box_size=args.box_size,
        domain_margin=args.domain_margin,
        minratio=args.minratio,
        dual_type=args.dual_type,
        smooth_iters=args.smooth_iters,
        snap=args.snap,
        outdir=args.outdir,
        formats=tuple(args.formats),
        backend=args.backend,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())