# Maintaining the model

[model.py](model.py) combines the [components](components/README.md), builds
a default mask and optionally captures `TransformerState`. Keep the
`(logits, state)` return shape and the initial residual checkpoint stable.
Check [visualization consumers](../visualization/README.md) before changing
tensor axes or state fields.

Run [model tests](../../tests/test_model.py) for masking, gradients,
generation and state capture. Extend [configuration tests](../../tests/test_config.py)
when adding a configuration field.
