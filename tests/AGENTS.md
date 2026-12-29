# Maintaining the test suite

Run tests from the repository root using the [suite guide](README.md).
Use small real tensors, set dropout to zero for exact comparisons, and
write generated fixtures under `tmp_path`. Use `MPLBACKEND=Agg` for plots.

Keep CLI wrappers thin. Exercise their underlying package code here.
After adding or removing tests, regenerate the
[system report](../outputs/reports/SYSTEM_REPORT.md) with
`python scripts/generate_complete_documentation.py` and rerun
`python -m pytest -q tests/test_documentation.py`.
