# Native outputs

Two bundled artifacts illustrate a run. The [system report](reports/SYSTEM_REPORT.md)
indexes project files and examples. The [subway animation](animations/README.md)
shows the graph for a captured forward pass.

From the repository root, `python scripts/generate_complete_documentation.py`
refreshes the tracked report and writes `MASTER_INDEX.json` and `FILE_COUNTS.json`
under `reports/`. The JSON counts include local media and logs.

Examples can create `visualizations/`, `animations/`, `analysis/`, `configs/`,
`data/` and `logs/`. See the [running guide](../docs/guides/running.md).
The [manuscript workflow](../docs/manuscript/README.md) uses a separate
`output/` directory.
