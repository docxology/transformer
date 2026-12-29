# Maintaining examples

Run the [examples](README.md) as modules from the repository root so
`src` resolves consistently. Use small synthetic token sequences and
show what the example writes to [outputs](../outputs/README.md).

The [manuscript probe](manuscript_probe.py) has a separate seeded CPU
workflow. Use a fresh `--output-dir` and follow the
[manuscript instructions](../docs/manuscript/README.md) when changing
the evidence or its reported values.
