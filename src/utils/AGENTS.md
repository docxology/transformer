# Maintaining utilities

Keep `DOC_STRUCTURE` in [documentation.py](documentation.py) synchronized
with maintained pages. Generate the snapshot from the project root with
`python scripts/generate_complete_documentation.py`. Leave local media
and timestamped log counts in the JSON file so repeated runs produce the
same tracked Markdown.

Run [documentation tests](../../tests/test_documentation.py) after changing
the manifest or report. Use [feature tests](../../tests/test_features.py)
for HTML output, run comparisons and trends. Use temporary output paths.
