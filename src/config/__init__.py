"""Configuration management system."""

__version__ = "2026.12.29"

from .config_manager import ConfigManager, save_config, load_config
from .presets import get_preset_config, list_presets, print_presets

__all__ = [
    '__version__',
    'ConfigManager',
    'save_config',
    'load_config',
    'get_preset_config',
    'list_presets',
    'print_presets'
]

