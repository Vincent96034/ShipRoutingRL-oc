import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from dotenv import load_dotenv
from yacs.config import CfgNode

from core.utils import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


def _load_env():
    env_loaded = load_dotenv(".env")
    if not env_loaded:
        load_dotenv("../.env")


_load_env()

# #### Configuration Definition ####
config = CfgNode()

# --- Data ---
config.data = CfgNode()
# config.data.version = "main"
config.data.dataset = "route-2023-outliers-removed"
config.data.split_mode = "mixed"
config.data.split_version = "main"

# --- Monitoring ---
config.monitoring = CfgNode()
config.monitoring.wandb_project = os.getenv("WANDB_PROJECT", None)
config.monitoring.wandb_key = os.getenv("WANDB_KEY", None)

# --- Saving ---
config.saving = CfgNode()
config.saving.save_model = False
config.saving.model_dir = None

# --- Evaluation ---
config.eval = CfgNode()
config.eval.evaluate_per_voyage = True
config.eval.plot_per_voyage = True
config.eval.plot_per_voyage_plots_limit = 12
config.eval.evaluate_per_general_route = True
config.eval.plot_per_general_route = True


def _dict_to_cfg_node(d):
    """Recursively convert nested dicts to yacs CfgNode objects."""
    out = CfgNode()
    for k, v in d.items():
        if isinstance(v, dict):
            out[k] = _dict_to_cfg_node(v)
        else:
            out[k] = v
    return out


def _cli_list_to_nested_dict(cli_opts):
    """Convert a flat list of CLI args (["a.b", "val", ...]) to a nested dict."""
    nested = {}
    i = 0
    while i < len(cli_opts):
        key = cli_opts[i]
        try:
            # Get its corresponding value
            val = cli_opts[i + 1]
        except IndexError:
            raise ValueError(f"Missing value for key {key}")

        # Split the key by periods
        parts = key.split(".")
        current = nested
        # Traverse (or create) the nested structure except for the last part
        for part in parts[:-1]:
            if part not in current:
                current[part] = {}
            current = current[part]
        current[parts[-1]] = val
        i += 2
    return nested


def get_config(config_file=None) -> CfgNode:
    """Get a yacs CfgNode object with default values and optional overrides.

    Attempts to get config_src in the following order:
    1. From command line arguments (--config_src)
    2. From environment variable (CONFIG_SRC)
    3. Uses default values if neither is available
    """
    _load_env()

    # Try to get config_src from command line arguments
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config_src", type=str, help="Path to config file")
    args, unknown_args = parser.parse_known_args(sys.argv[1:])

    if config_file is None:
        if args.config_src is not None:
            logger.debug(f"Config file from command line: {args.config_src}")
            config_file = args.config_src
        else:
            # Try to get config_src from environment variable
            config_file = os.getenv("CONFIG_SRC")
            logger.debug(f"Config file from environment variable: {config_file}")

    cfg = config.clone()
    cfg.set_new_allowed(True)

    # --- 1. Merge from YAML file ---
    config_file = Path(config_file)
    if config_file.is_file():
        logger.debug(f"Merging configuration from YAML: {config_file}")
        try:
            with open(config_file, "r") as f:
                user_dict = yaml.safe_load(f)
                if user_dict:  # Ensure file is not empty
                    user_cfg = _dict_to_cfg_node(user_dict)
                    cfg.merge_from_other_cfg(user_cfg)
                else:
                    logger.warning(f"WARNING: Config file {config_file} is empty.")
        except Exception as e:
            logger.error(f"Error loading config file {config_file}: {e}")
            raise e
            # Decide if you want to exit or continue with defaults/CLI only
            # sys.exit(1)
    else:
        logger.warning(f"WARNING: Specified config file not found: {config_file}")
        raise FileNotFoundError(
            f"Config file {config_file} does not exist. Please provide a valid config file."
        )

    # --- 2. Merge from Command Line Arguments ---
    # Handles both '--key value' and '--key=value' formats
    cli_opts = []
    i = 0
    while i < len(unknown_args):
        arg = unknown_args[i]
        if arg.startswith("--"):
            # Check if the format is --key=value
            if "=" in arg:
                key_part, value = arg.split("=", 1)  # Split only on the first '='
                key = key_part[2:]  # Remove '--'
                cli_opts.extend([key, value])
                i += 1  # Move to the next argument
            # Check if the format is --key value
            # Ensure there is a value following the key and it doesn't start with '--'
            elif i + 1 < len(unknown_args) and not unknown_args[i + 1].startswith("--"):
                key = arg[2:]  # Remove '--'
                value = unknown_args[i + 1]
                cli_opts.extend([key, value])
                i += 2  # Move past key and value
            # Handle flags or keys without values (treat as potential error or boolean flag)
            else:
                key = arg[2:]  # Remove '--'
                # Option 1: Treat as boolean flag (set to True)
                # cli_opts.extend([key, True])
                # i += 1
                # Option 2: Print warning and skip
                logger.warning(
                    f"Warning: Argument '{arg}' provided without a value or followed by another key. Ignoring."
                )
                i += 1  # Skip this key
                # Option 3: Raise error
                # raise ValueError(f"Argument '{arg}' requires a value.")
        else:
            # Handle unexpected arguments that don't start with '--'
            logger.warning(
                f"Warning: Unexpected argument format: '{arg}'. Expected '--key value' or '--key=value'. Ignoring."
            )
            i += 1

    if cli_opts:
        # logger.debug(f"Merging configuration from CLI arguments: {cli_opts}")
        # cfg.merge_from_list(cli_opts)

        logger.debug(f"Original CLI arguments: {cli_opts}")
        nested_overrides = _cli_list_to_nested_dict(cli_opts)
        logger.debug(f"Parsed nested overrides: {nested_overrides}")
        override_cfg = _dict_to_cfg_node(nested_overrides)
        cfg.merge_from_other_cfg(override_cfg)

    cfg["_cfg_src"] = config_file
    cfg.freeze()
    return cfg
