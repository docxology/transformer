# Verification — transformer

Run both checks from a clean checkout.

```bash
python scripts/build_api_docs.py --check
MPLBACKEND=Agg OMP_NUM_THREADS=1 python -m pytest -q
```

| Surface | Verified by |
| --- | --- |
| Tests | `python -m pytest -q` |
| Manuscript sources | files listed in `docs/manuscript/config.yaml` exist, are non-empty, and contain no unresolved placeholders |
| API | `python scripts/build_api_docs.py --check` compares the [index](api/index.md) with package exports |
| Documentation | `python -m pytest -q tests/test_documentation.py` checks the manifest, snapshot and report links |
| Versioning | check that `2026.12.29` is consistent across metadata files |

## Expected results

Tests pass and the repository satisfies the required checks of
`docs/repository-standard.md`. Record exact command output when changing
results, figures, or manuscript claims.
