# Transformer documentation

- [Quick start](guides/quickstart.md) sets up a CPU environment and runs the
  first traced forward pass. The [guide index](guides/README.md) collects the
  runnable workflows.
- [Running and configuration](guides/running.md) covers presets, config files,
  examples, output paths, and verification.
- [Information flow](concepts/information_flow.md) follows a token through
  embeddings, attention, both residual updates, and the output projection. The
  [concept index](concepts/README.md) links the captured-state references.
- [Theory](theory/README.md) describes causal masking, attention entropy, and
  the grid path model.
- [Analysis](guides/analysis.md) explains what the metrics measure and how to
  reproduce the manuscript evidence.
- [Visualization](guides/visualization.md) and its [API reference](api/README.md)
  cover Matplotlib, Plotly, and GIF outputs.
- [Technical manuscript](manuscript/README.md) contains the canonical source,
  results, and pinned build instructions.
- [Archive](archive/README.md) indexes earlier guides and validation records.

## Repository metadata

The [Sidecar manifest](../.docxology/manifest.toml) identifies this repository
as `transformer`. The [lock file](../.docxology/.sidecar-lock.toml) records
plain mode with no recipients or sealed files. Model configuration and
weights are independent of these files.
