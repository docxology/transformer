# Maintaining configuration

Keep preset arguments and serialization aligned with
[TransformerConfig](../transformer/model.py). The presets contain shared
instances. Use `dataclasses.replace` for a modified example or fixture.

Exercise JSON and YAML round trips in [test_config.py](../../tests/test_config.py).
For shape changes, also construct a model from a validated configuration
and run [test_model.py](../../tests/test_model.py).
