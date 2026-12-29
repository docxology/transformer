# Maintaining transformer components

Preserve the residual width through both sublayers. Split attention into
equal heads and keep the sequence dimension aligned with the mask.
The positional table is a registered buffer and should move with the module.

Use [component tests](../../../tests/test_components.py) for shape and
numerical checks, then [model tests](../../../tests/test_model.py) to verify
the resulting trace. Disable dropout for deterministic comparisons.
