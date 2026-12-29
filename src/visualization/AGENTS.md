# Maintaining visualizations

Keep layer, head and token indices zero-based. Verify sample selection,
tensor axes, return type and file format against the
[visualization reference](../../docs/api/visualization.md). Keep public
exports in [__init__.py](__init__.py) synchronized with the API index.

Use `MPLBACKEND=Agg` for [plots](../../tests/test_visualization.py) and
[feature tests](../../tests/test_features.py). For graph or frame changes,
run [subway-map tests](../../tests/test_subway_map.py) and direct generated
files to a temporary directory.
