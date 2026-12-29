"""Generate or check the public API index."""

import argparse
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from src.api_docs import build_api_docs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Fail if the index is stale")
    args = parser.parse_args()
    raise SystemExit(build_api_docs(project_root, check=args.check))
