# Transformer model

[TransformerConfig](model.py) controls vocabulary size, layer count, hidden
width, head count and sequence limit. Pass it to `Transformer`. Calling the
model with integer IDs shaped `[batch, sequence]` returns a pair of logits
shaped `[batch, sequence, vocabulary]` and an optional state.

With `return_state=True`, `state.get_attention_weights(0)` selects layer zero
and `state.get_residual_stream()` starts with the embeddings. See the
[component map](components/README.md) and
[information flow](../../docs/concepts/information_flow.md).
