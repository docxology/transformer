# Tests

Install the [development requirements](../requirements.txt) as described in
the [quick start](../docs/guides/quickstart.md). From the repository root run

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 python -m pytest -q
python -m pytest -q tests/test_model.py::TestTransformer::test_forward_shape
```

| Modules | Coverage |
| --- | --- |
| [Components](test_components.py) and [model](test_model.py) | Embeddings, attention, residuals, state capture, gradients and generation |
| [Configuration](test_config.py) and [evaluation](test_evaluation.py) | Presets, JSON and YAML, metrics and benchmarking |
| [Visualization](test_visualization.py) and [subway map](test_subway_map.py) | Figures, animations, graph structure and frame validation |
| [Features](test_features.py) | 3D plots, comparisons, color schemes, HTML reports and trends |
| [Documentation](test_documentation.py) and [metadata](test_metadata.py) | Manifest, generated references, dependency declarations and license |

Use `python -m pytest --collect-only -q` to see the current test cases.
The [system report](../outputs/reports/SYSTEM_REPORT.md) counts test
definitions before parametrization.
