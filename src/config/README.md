# Configuration

Use `get_preset_config("debug")` for a small CPU run. The
[preset table](presets.py) also defines the larger configurations.
`list_presets()` returns a mapping of names to `TransformerConfig` instances.

[ConfigManager](config_manager.py) validates dimensions and dropout.
`save_config` and `load_config` use YAML for `.yaml` or `.yml` and JSON
otherwise. These files hold model settings. For a round trip see the
[running guide](../../docs/guides/running.md).
