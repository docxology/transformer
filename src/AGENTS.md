# Maintaining the Python packages

Keep computation in the [model](transformer/model.py) and its components.
Analysis and plots consume the captured state. Keep those consumers usable
without changing the default forward-pass result.

Package `__all__` lists define the [API index](../docs/api/index.md).
After changing exports, signatures or summaries, run
`python scripts/build_api_docs.py` and verify with `--check`. Keep the
[source parser](api_docs.py) independent of the model and plotting stack.
Run the relevant [tests](../tests/README.md) from the project root.
