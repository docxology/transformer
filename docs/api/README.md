# API reference

The [generated API index](index.md) lists the names each Python package
exports through `__all__`. It groups signatures and summaries by implementation
module. Class entries include constructors and the public methods and
properties defined on that class. The [quick start](../guides/quickstart.md)
shows the imports and a complete forward pass.

Call `model(tokens, return_state=True)` with integer IDs of shape
`[batch, sequence]` to receive logits and a trace. A call with the default
`return_state=False` returns the same pair with `None` in the second slot.
`state.get_attention_weights(0)` selects the first layer's tensor with axes
`[batch, head, query, key]`. See [information flow](../concepts/information_flow.md)
for residual checkpoints.

The [visualization reference](visualization.md) describes figure types, arrays
and GIF output. The [visualization guide](../guides/visualization.md) shows
how to save a figure or build a small animation. For command-line entry
points see the [script inventory](../../scripts/README.md).

## Regeneration

From the repository root, run

```bash
python scripts/build_api_docs.py
python scripts/build_api_docs.py --check
```

The [generator](../../src/api_docs.py) reads Python syntax without importing
the model or plotting libraries. Change the source signatures, docstrings or
exports and regenerate `index.md`. The check exits with a nonzero status if
the file is missing or differs from the expected bytes. It leaves the file
untouched.
