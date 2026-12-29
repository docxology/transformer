"""Check metadata used by installers and software catalogues."""

import json
from pathlib import Path

import yaml
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib


ROOT = Path(__file__).resolve().parents[1]


def test_install_dependencies_match_requirements():
    """The core, plotting and reporting imports must work after a project install."""
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = [Requirement(line) for line in project["dependencies"]]
    requirements = {}
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        spec = line.partition("#")[0].strip()
        if spec:
            dependency = Requirement(spec)
            requirements[dependency.name.lower()] = dependency
    runtime = {
        "torch", "numpy", "matplotlib", "seaborn", "einops", "plotly",
        "networkx", "tqdm", "pyyaml", "scikit-learn", "pillow",
    }

    for name in sorted(runtime):
        assert requirements[name] in declared
    assert project["requires-python"] == ">=3.10"


def test_codemeta_matches_software_license():
    """The license text, citation and CodeMeta must identify the same license."""
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))
    codemeta = json.loads((ROOT / "codemeta.json").read_text(encoding="utf-8"))

    assert (ROOT / "LICENSE").read_text(encoding="utf-8").startswith("MIT License")
    assert citation["license"] == "MIT"
    assert codemeta["license"] == f"https://spdx.org/licenses/{citation['license']}"
