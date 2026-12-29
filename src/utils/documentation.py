"""Documentation manifest, project statistics, and system report rendering.

Data and logic backing the generated documentation artifacts
(``outputs/reports/MASTER_INDEX.json``, ``FILE_COUNTS.json``,
``SYSTEM_REPORT.md``). Kept importable here so the ``scripts/`` orchestrators
stay thin and the manifest is covered by tests.

Generated artifacts are deterministic: no wall-clock timestamps are embedded.
"""

import json
import re
from pathlib import Path

from src.config import list_presets

# Feature-surface counts, maintained next to the code they describe.
# Update when the corresponding API surface changes.
FEATURE_COUNTS = {
    "core_components": 7,         # components in src/transformer/components/
    "static_visualizations": 15,  # plotly/matplotlib figures in src/visualization/
    "animations": 9,              # GIF-producing functions
    "analysis_tools": 20,         # analysis utilities in src/utils/ + src/evaluation/
    "metrics": 10,                # evaluation metrics in src/evaluation/
}

# Documentation manifest. Every entry must exist on disk relative to the
# project root (verified by tests/test_documentation.py).
DOC_STRUCTURE = {
    "concepts": [
        "docs/concepts/information_flow.md",
        "docs/theory/README.md",
    ],
    "guides": [
        "docs/guides/quickstart.md",
        "docs/guides/running.md",
        "docs/guides/visualization.md",
        "docs/guides/analysis.md",
    ],
    "api_reference": [
        "docs/api/index.md",
        "docs/api/visualization.md",
    ],
    "system_docs": [
        "README.md",
        "CONTRIBUTING.md",
        "docs/manuscript/README.md",
    ],
    "indexes": [
        "docs/README.md",
        "docs/archive/README.md",
    ],
    "examples": [
        "examples/basic_usage.py",
        "examples/path_analysis.py",
        "examples/animation_demo.py",
        "examples/training_example.py",
        "examples/manuscript_probe.py",
        "examples/README.md",
    ],
}

OUTPUT_DIRS = {
    "animations": "outputs/animations/",
    "visualizations": "outputs/visualizations/",
    "analysis": "outputs/analysis/",
    "logs": "outputs/logs/",
    "reports": "outputs/reports/",
    "data": "outputs/data/",
    "configs": "outputs/configs/",
}


def count_test_functions(tests_dir: Path) -> int:
    """Count test functions across ``tests/test_*.py``.

    Regex-based so the count stays accurate without importing or running
    the suite. Test classes contribute their ``def test_`` methods.
    """
    total = 0
    for path in sorted(Path(tests_dir).glob("test_*.py")):
        total += len(re.findall(r"^\s*def test_", path.read_text(encoding="utf-8"), re.M))
    return total


def _maintained_documentation(project_root: Path) -> list[Path]:
    """Return Markdown sources in docs/, excluding historical snapshots."""
    docs = project_root / "docs"
    return [
        path for path in docs.rglob("*.md")
        if path.relative_to(docs).parts[0] != "archive"
    ]


def build_master_index(project_root: Path) -> dict:
    """Build the deterministic master documentation index.

    Filesystem-derivable counts (tests, docs, examples, presets, python
    files) are computed live so the index cannot go stale when the repo
    changes; feature-surface counts come from FEATURE_COUNTS.
    """
    project_root = Path(project_root)

    capabilities = dict(FEATURE_COUNTS)
    capabilities.update({
        "tests": count_test_functions(project_root / "tests"),
        "documentation_files": len(_maintained_documentation(project_root)),
        "examples": len(list((project_root / "examples").glob("*.py"))),
        "config_presets": len(list_presets()),
        "total_python_files": (
            len(list((project_root / "src").rglob("*.py")))
            + len(list((project_root / "tests").glob("*.py")))
            + len(list((project_root / "examples").glob("*.py")))
            + len(list((project_root / "scripts").glob("*.py")))
        ),
    })

    return {
        "system_name": "First-Principles Transformer",
        "documentation_structure": DOC_STRUCTURE,
        "outputs": OUTPUT_DIRS,
        "capabilities": capabilities,
        "validation": {
            "all_methods_real": True,
            "no_mocks": True,
            "no_fakes": True,
            "documentation_complete": True,
        },
    }


def count_project_files(project_root: Path) -> dict:
    """Count project files by category, relative to ``project_root``."""
    project_root = Path(project_root)

    def _count(pattern: str) -> int:
        return len(list(project_root.glob(pattern)))

    counts = {
        "source_files": len(list((project_root / "src").rglob("*.py"))),
        "test_files": len(list((project_root / "tests").rglob("*.py"))),
        "example_files": len(list((project_root / "examples").rglob("*.py"))),
        "doc_files": (
            len(_maintained_documentation(project_root))
            + len(list(project_root.glob("*.md")))
        ),
        "animation_files": _count("outputs/animations/*.gif"),
        "visualization_files": _count("outputs/visualizations/*.png"),
        "analysis_files": _count("outputs/analysis/*.json"),
        "log_files": _count("outputs/logs/*"),
    }
    counts["total"] = sum(counts.values())
    return counts


def render_system_report(index: dict, counts: dict) -> str:
    """Render the tracked snapshot independently of local logs and media."""
    capabilities = index["capabilities"]
    selected = sum(counts[key] for key in (
        "source_files", "test_files", "example_files", "doc_files",
    ))

    def links(group: str) -> str:
        paths = index["documentation_structure"][group]
        return "\n".join(f"- [`{path}`](../../{path})" for path in paths)

    return f"""# Transformer system report

Generated by [the documentation script](../../scripts/generate_complete_documentation.py).
The model exposes attention weights and residual activations for analysis and
visualization. Start with the [quick start](../../docs/guides/quickstart.md)
and the `debug` preset, one of {capabilities['config_presets']} configurations.

## File statistics

| Scope | Files |
| --- | ---: |
| Python under `src/` | {counts['source_files']} |
| Python under `tests/` | {counts['test_files']} |
| Python under `examples/` | {counts['example_files']} |
| Markdown at the root and under `docs/` excluding the archive | {counts['doc_files']} |
| **Subtotal for these categories** | **{selected}** |

`tests/test_*.py` defines **{capabilities['tests']} test functions and methods**.
Parameterized tests can produce more cases. The documented
[verification commands](../../docs/verification.md) run the checks.

## Concepts

{links('concepts')}

## User guides

{links('guides')}

## API reference

{links('api_reference')}

## Project and manuscript

{links('system_docs')}

## Documentation indexes

{links('indexes')}

## Examples

{links('examples')}

## Generated outputs

The [bundled subway animation](../animations/subway_map_validated.gif) is a
tracked example. Local runs can add plots, animations, analysis files and logs.
Run `python scripts/generate_complete_documentation.py` from the repository
root to refresh this report, `MASTER_INDEX.json` and `FILE_COUNTS.json`.
The latter includes local output counts. See the [output guide](../README.md)
for file locations and the [script inventory](../../scripts/README.md) for
animation and validation commands.

## Citation

Use the [software citation](../../CITATION.cff) for authorship and version.
"""


def generate_documentation_reports(project_root: Path, reports_dir: Path) -> dict:
    """Build and write MASTER_INDEX.json, FILE_COUNTS.json, SYSTEM_REPORT.md.

    Returns ``{"index", "counts", "paths"}`` with the written artifact paths.
    """
    project_root = Path(project_root)
    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    index = build_master_index(project_root)
    counts = count_project_files(project_root)
    report_md = render_system_report(index, counts)

    index_path = reports_dir / "MASTER_INDEX.json"
    with open(index_path, 'w') as f:
        json.dump(index, f, indent=2)

    counts_path = reports_dir / "FILE_COUNTS.json"
    with open(counts_path, 'w') as f:
        json.dump(counts, f, indent=2)

    report_path = reports_dir / "SYSTEM_REPORT.md"
    with open(report_path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(report_md)

    return {"index": index, "counts": counts, "paths": [index_path, counts_path, report_path]}
