"""Tests for the documentation manifest and report module."""

import re
from pathlib import Path

from src.api_docs import build_api_docs
from src.utils.documentation import (
    DOC_STRUCTURE,
    build_master_index,
    count_project_files,
    count_test_functions,
    generate_documentation_reports,
    render_system_report,
)

PROJECT_ROOT = Path(__file__).parent.parent


class TestDocumentationManifest:
    """Test the documentation manifest stays in sync with the repo."""

    def test_all_manifest_paths_exist(self):
        """Every documented file must exist on disk (staleness guard)."""
        missing = [
            path
            for group in DOC_STRUCTURE.values()
            for path in group
            if not (PROJECT_ROOT / path).exists()
        ]
        assert missing == []

    def test_master_index_is_deterministic(self):
        """Repeated builds produce identical output; no wall-clock stamps."""
        index1 = build_master_index(PROJECT_ROOT)
        index2 = build_master_index(PROJECT_ROOT)

        assert index1 == index2
        assert 'generated' not in index1

    def test_capabilities_derive_from_repo(self):
        """Derivable capability counts match the live repo."""
        index = build_master_index(PROJECT_ROOT)

        assert index['capabilities']['tests'] > 0
        assert index['capabilities']['config_presets'] == 7
        assert index['capabilities']['documentation_files'] > 0
        assert index['capabilities']['total_python_files'] > 0

    def test_folder_guides_are_filled(self):
        """Reject the original scaffold markers in directory guidance."""
        roots = [".github", "docs/archive/legacy", "examples", "outputs", "src", "tests"]
        markers = ("Status: SKELETON", "fleet pass in progress", "(to be filled")
        stubs = []
        for folder in roots:
            for path in (PROJECT_ROOT / folder).rglob("*.md"):
                if path.name in {"README.md", "AGENTS.md"}:
                    text = path.read_text(encoding="utf-8")
                    if any(marker in text for marker in markers):
                        stubs.append(path.relative_to(PROJECT_ROOT))
        assert stubs == []


class TestApiIndex:
    """The generated index must track source changes without importing modules."""

    def test_committed_index_is_current(self):
        assert build_api_docs(PROJECT_ROOT, check=True) == 0
        index = (PROJECT_ROOT / "docs/api/index.md").read_text(encoding="utf-8")
        assert "get_preset_config(name: str) -> TransformerConfig" in index
        assert "TransformerConfig(vocab_size: int" in index
        assert "Transformer.forward(input_ids: torch.Tensor" in index
        assert "visualize_attention(attention_weights: torch.Tensor" in index

    def test_check_reports_missing_and_stale_index_without_writing(self, tmp_path):
        package = tmp_path / "src" / "sample"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(
            "from .maths import scale\n__all__ = ['scale']\n"
        )
        module = package / "maths.py"
        module.write_text("def scale(x: int) -> int:\n    return x * 2\n")
        index = tmp_path / "docs/api/index.md"

        assert build_api_docs(tmp_path, check=True) != 0
        assert not index.exists()
        assert build_api_docs(tmp_path) == 0
        original = index.read_bytes()
        assert b"scale(x: int) -> int" in original
        assert build_api_docs(tmp_path, check=True) == 0

        module.write_text("def scale(x: float) -> float:\n    return x * 2\n")
        assert build_api_docs(tmp_path, check=True) != 0
        assert index.read_bytes() == original


class TestFileCounts:
    """Test project file counting."""

    def test_counts_are_positive_integers(self):
        """All categories count a non-negative number of files."""
        counts = count_project_files(PROJECT_ROOT)

        assert counts['source_files'] > 0
        assert counts['test_files'] > 0
        assert counts['total'] == sum(
            v for k, v in counts.items() if k != 'total'
        )

    def test_count_test_functions_on_tmp_tree(self, tmp_path):
        """Regex counts test methods inside classes and bare functions."""
        (tmp_path / "test_a.py").write_text(
            "def test_bare():\n    pass\n\n"
            "class TestX:\n"
            "    def test_one(self):\n        pass\n"
            "    def test_two(self):\n        pass\n"
        )
        (tmp_path / "test_b.py").write_text("def test_other():\n    pass\n")
        (tmp_path / "not_a_test.py").write_text("def test_ignored():\n    pass\n")

        assert count_test_functions(tmp_path) == 4


class TestReportGeneration:
    """Test the report generation entrypoint."""

    def test_generate_documentation_reports(self, tmp_path):
        """Writes three deterministic artifacts under the target dir."""
        reports_dir = tmp_path / "reports"

        result = generate_documentation_reports(PROJECT_ROOT, reports_dir)

        names = [p.name for p in result['paths']]
        assert names == ["MASTER_INDEX.json", "FILE_COUNTS.json", "SYSTEM_REPORT.md"]
        for path in result['paths']:
            assert path.exists() and path.stat().st_size > 0

        # Determinism: regenerating yields byte-identical artifacts
        first = {p.name: p.read_text() for p in result['paths']}
        generate_documentation_reports(PROJECT_ROOT, reports_dir)
        for name, content in first.items():
            assert (reports_dir / name).read_text() == content

    def test_committed_report_is_current(self):
        """The snapshot must reflect the manifest, file counts and real test suite."""
        index = build_master_index(PROJECT_ROOT)
        counts = count_project_files(PROJECT_ROOT)
        path = PROJECT_ROOT / "outputs/reports/SYSTEM_REPORT.md"
        report = path.read_text(encoding="utf-8")
        assert report == render_system_report(index, counts)

        links = re.findall(r"\]\(([^)]+)\)", report)
        assert "../../docs/guides/quickstart.md" in links
        assert "../../docs/api/index.md" in links
        for link in links:
            assert (path.parent / link).is_file(), link

    def test_local_outputs_do_not_change_snapshot(self, tmp_path):
        """Logging from the generator itself must not invalidate the report."""
        logs = tmp_path / "outputs/logs"
        logs.mkdir(parents=True)
        index = build_master_index(tmp_path)
        before = count_project_files(tmp_path)
        (logs / "run.log").write_text("generated")
        after = count_project_files(tmp_path)

        assert after["log_files"] == before["log_files"] + 1
        assert render_system_report(index, before) == render_system_report(index, after)
