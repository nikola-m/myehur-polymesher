# polymesher examples

Each script is self-contained and runnable from anywhere:

```
python examples/01_quickstart_external.py
```

Geometries live in `examples/data/` (`sphere.stl`, `sphere.step`, `part.step`);
the artery example builds its own CAD with boolean primitives.

| script | what it shows |
|---|---|
| `01_quickstart_external.py` | external flow around a sphere, one `generate()` call |
| `02_internal_flow.py` | internal flow (mesh *inside* a closed surface) |
| `03_multibody.py` | several bodies in one run (two spheres) |
| `04_cad_snapping_and_dual.py` | CAD snapping + median vs circumcenter+smoothing quality |
| `05_artery_bifurcation.py` | hemodynamics: boolean-built bifurcation, internal mesh, inlet/outlet patches |
| `06_output_formats.py` | OpenFOAM + freeCappuccino + VTU, and the freeCappuccino `nomax` note |

Outputs are written under `examples/_output/`.
