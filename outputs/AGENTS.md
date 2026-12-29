# Maintaining native outputs

Regenerate [the report](reports/SYSTEM_REPORT.md) from its
[manifest and renderer](../src/utils/documentation.py) with
`python scripts/generate_complete_documentation.py`. Review the report diff
and run `python -m pytest -q tests/test_documentation.py`.

Preserve the [example animation](animations/README.md) during routine runs.
Keep local logs, measurements and scratch media out of the change. Use
[the manuscript instructions](../docs/manuscript/README.md) for reader builds.
