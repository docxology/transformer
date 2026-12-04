# Maintaining the theory note

Follow the [documentation guidance](../AGENTS.md). Check causal-mask
examples against [attention implementation](../../src/transformer/components/attention.py)
and the [causal masking test](../../tests/test_model.py). Use evaluation
mode when checking attention row sums because the captured weights include
dropout during training.

Check grid-path examples against [path analysis](../../src/visualization/path_analysis.py).
When changing an example, compare the formula with enumerated paths as the
[path-analysis tests](../../tests/test_visualization.py) do. Keep diagram
edges and claims about actual tensor attention grounded in their respective
models. Use the repository's [test setup](../../tests/README.md#running),
then run the focused checks from the root.

```sh
pytest -q tests/test_model.py::TestTransformer::test_causal_masking \
  tests/test_visualization.py::TestPathAnalysis
```
