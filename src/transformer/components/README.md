# Transformer components

[Embedding](embedding.py) scales token vectors by the square root of the
model width and adds sinusoidal positions. Each sine shares a frequency
with the following cosine. An odd width ends with a sine.

A [block](transformer_block.py) applies [normalization](normalization.py)
before [attention](attention.py) and the [feed-forward network](feedforward.py).
Each sublayer updates the residual stream. With state capture enabled,
attention weights have axes `[batch, head, query, key]`. See the
[model](../README.md) for the enclosing forward pass.
