"""
YAML Configuration Management, CLI Override Merger, and Validation Engine.
"""

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Set
import yaml


class ConfigurationError(Exception):
    """Exception raised when required configuration parameters are missing."""
    pass


def resolve_yaml_path(filepath: str, subfolder: Optional[str] = None) -> str:
    """
    Bidirectionally resolve YAML config paths between root config/yaml/ and subfolders.
    For example:
        'config/yaml/sft_data.yaml' -> 'config/yaml/sft/sft_data.yaml' (if root doesn't exist)
        'config/yaml/sft/sft_data.yaml' -> 'config/yaml/sft_data.yaml' (if subfolder doesn't exist)
    """
    if not filepath:
        return filepath
    if os.path.exists(filepath):
        return filepath

    basename = os.path.basename(filepath)
    candidates_subfolders = [subfolder] if subfolder else ["sft", "dpo", "rl", "stage1", "stage2"]

    for sf in candidates_subfolders:
        if not sf:
            continue
        cand = os.path.join("config/yaml", sf, basename)
        if os.path.exists(cand):
            return cand

    cand_root = os.path.join("config/yaml", basename)
    if os.path.exists(cand_root):
        return cand_root

    return filepath


def load_yaml_config(filepath: str, subfolder: Optional[str] = None) -> Dict[str, Any]:
    """
    Load YAML configuration file into a dictionary.
    Resolves paths across subfolders and returns empty dict if file does not exist.
    """
    resolved_path = resolve_yaml_path(filepath, subfolder=subfolder)
    if not os.path.exists(resolved_path):
        return {}
    with open(resolved_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
        return data if isinstance(data, dict) else {}


def merge_cli_args(
    yaml_config: Dict[str, Any],
    cli_args: argparse.Namespace,
    parser: Optional[argparse.ArgumentParser] = None,
    raw_args: Optional[list] = None,
) -> Dict[str, Any]:
    """
    Merge YAML defaults with explicit CLI argument overrides.
    CLI arguments explicitly specified by the user override YAML values.
    Unspecified CLI arguments fallback to YAML values or defaults.
    """
    resolved = dict(yaml_config)
    args_dict = vars(cli_args)

    argv_check = raw_args if raw_args is not None else sys.argv

    # Detect which arguments were explicitly passed on the CLI
    explicit_keys: Set[str] = set()
    if parser is not None:
        for action in parser._actions:
            for opt in action.option_strings:
                if opt in argv_check:
                    explicit_keys.add(action.dest)

    for key, val in args_dict.items():
        if val is not None:
            if key in explicit_keys or key not in resolved or resolved[key] is None:
                resolved[key] = val

    return resolved


def validate_required_config(
    resolved_config: Dict[str, Any],
    required_keys: List[str],
    config_path: str = "config/yaml/default.yaml",
) -> None:
    """
    Validate that all required configuration parameters are present.
    Hard fails if YAML file is missing AND parameters were not supplied via CLI.
    
    Args:
        resolved_config: The merged resolved configuration dictionary.
        required_keys: List of required parameter names.
        config_path: Path to the expected YAML configuration file.
        
    Raises:
        ConfigurationError: If required keys are missing or config file is missing.
    """
    missing_keys = []
    for key in required_keys:
        val = resolved_config.get(key)
        if val is None or (isinstance(val, str) and not val.strip()):
            missing_keys.append(key)

    if missing_keys:
        resolved_path = resolve_yaml_path(config_path)
        if not os.path.exists(resolved_path):
            raise ConfigurationError(
                f"\n❌ HARD CONFIGURATION FAILURE: Configuration file '{config_path}' was not found, "
                f"and required parameters were not passed via CLI!\n"
                f"Missing required parameters: {missing_keys}\n"
                f"Fix: Create '{config_path}' or pass parameters via CLI flags."
            )
        else:
            raise ConfigurationError(
                f"\n❌ HARD CONFIGURATION FAILURE: Configuration file '{resolved_path}' is missing required parameters!\n"
                f"Missing required parameters: {missing_keys}\n"
                f"Fix: Add {missing_keys} to '{resolved_path}' or pass via CLI flags."
            )


def save_resolved_config(config: Dict[str, Any], output_filepath: str) -> str:
    """
    Save resolved configuration dictionary to a YAML file.
    """
    os.makedirs(os.path.dirname(output_filepath) or ".", exist_ok=True)
    with open(output_filepath, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    return output_filepath
