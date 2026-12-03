# Guides

- [Quick start](quickstart.md) prepares a Python 3.12 CPU environment and
  captures a forward pass.
- [Running and configuration](running.md) covers presets, configuration files,
  output paths, and the full test command.
- [Analysis](analysis.md) explains the statistics and runs the seeded causal
  probe in a fresh output directory.
- [Visualization](visualization.md) shows how to create a plot or a small GIF.

After setup, run this focused mask regression from the repository root.

```bash
MPLBACKEND=Agg OMP_NUM_THREADS=1 python -m pytest -q tests/test_model.py::TestTransformer::test_causal_masking
```

Use the [manuscript recipe](../manuscript/README.md#generate-the-evidence-and-render)
for the pinned versions used to reproduce the measured probe and reader.
