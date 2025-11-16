import os
import yaml
import time
import logging
import logging.config
import functools
from typing import Callable, Any, Optional, Tuple

import pandas as pd
import numpy as np


utils_dir = os.path.dirname(os.path.abspath(__file__))
proj_root = os.path.dirname(utils_dir)
DEFAULT_LOGGING_CONFIG = os.path.join(proj_root, "configs", "logger_config.yaml")


def track_inference_time(inference_func):
    """
    Decorator or Wrapper to track the execution time of an inference function.

    This function measures the wall-clock time taken by the provided
    `inference_func` to execute. It includes optional GPU synchronization
    for more accurate timing with PyTorch/TensorFlow on CUDA devices.

    Args:
        inference_func (callable): The function or method that performs
                                   the model inference (e.g., model.predict,
                                   pytorch_model_instance).

    Returns:
        callable: A wrapped function that, when called, executes the original
                  inference_func, measures its execution time, and returns
                  a tuple: (original_result, inference_time_seconds).
    """

    @functools.wraps(inference_func)
    def wrapper(*args, **kwargs):
        """
        The actual timing wrapper.

        Args:
            *args: Positional arguments to pass to the original inference_func.
            **kwargs: Keyword arguments to pass to the original inference_func.

        Returns:
            tuple: A tuple containing:
                - The result returned by the original inference_func.
                - The time taken for inference in seconds (float).
        """
        # --- Optional: GPU Synchronization (Before Timing) ---
        # Important for accurate GPU timing as CPU might return before GPU finishes
        # synchronize_gpu_pytorch()
        # synchronize_gpu_tensorflow()
        # -----------------------------------------------------

        start_time = time.perf_counter()  # Use perf_counter for high resolution

        # --- Execute the actual inference ---
        result = inference_func(*args, **kwargs)
        # ------------------------------------

        # --- Optional: GPU Synchronization (After Timing) ---
        # Ensures all GPU operations triggered by inference_func are complete
        # synchronize_gpu_pytorch()
        # synchronize_gpu_tensorflow()
        # ----------------------------------------------------

        end_time = time.perf_counter()
        inference_time_seconds = end_time - start_time

        print(f"Inference completed in {inference_time_seconds:.6f} seconds.")
        return result, inference_time_seconds

    return wrapper


def setup_logging(
    config_path: str = DEFAULT_LOGGING_CONFIG,
    default_level: int = logging.INFO,
    env_key: str = "LOG_CFG",
):
    """
    Set up logging configuration from a YAML file.

    Args:
        config_path: Path to the logging configuration file (YAML).
        default_level: Logging level to use if the config file is not found.
        env_key: Environment variable to check for an alternative config file path.
    """
    path = config_path
    value = os.getenv(env_key, None)
    if value:
        path = value  # Use path from environment variable if set

    if os.path.exists(path):
        try:
            with open(path, "rt") as f:
                config = yaml.safe_load(f.read())
            logging.config.dictConfig(config)
            logging.info("Logging with level %s", logging.getLevelName(default_level))
        except Exception as e:
            logging.basicConfig(level=default_level)  # Fallback
            logging.warning(
                f"Error loading logging configuration from {path}: {e}. "
                f"Falling back to basicConfig with level {logging.getLevelName(default_level)}."
            )
    else:
        logging.basicConfig(level=default_level)  # Fallback
        logging.warning(
            f"Logging configuration file not found at {path}. "
            f"Falling back to basicConfig with level {logging.getLevelName(default_level)}."
        )


def log_timing(label: Optional[str] = None) -> Callable:
    """
    Measure wall-clock duration of the decorated function and log it.

    Usage:
        @log_timing()
        def foo(...):

        @log_timing("fuel_loop")
        def _calculate_fuel_consumption_along_path(...):
    """
    prof_logger = logging.getLogger("core.profiler")

    def decorate(func: Callable) -> Callable:
        _lbl = label or func.__qualname__

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            # Quickly skip the whole timing if INFO is off
            if not prof_logger.isEnabledFor(logging.INFO):
                return func(*args, **kwargs)

            t0 = time.perf_counter()
            try:
                return func(*args, **kwargs)
            finally:
                dt_ms = (time.perf_counter() - t0) * 1000
                prof_logger.info("%s: %.2f ms", _lbl, dt_ms)

        return wrapper

    return decorate


def _deg2rad(deg: float) -> float:
    """Converts degrees to radians."""
    return np.deg2rad(deg)


def _to_vector(
    direction_deg: pd.Series, magnitude: pd.Series
) -> Tuple[pd.Series, pd.Series]:
    """
    Converts direction (degrees clockwise from North) and magnitude
    into u (east) and v (north) vector components.

    Args:
        direction_deg: Pandas Series of directions in degrees.
        magnitude: Pandas Series of corresponding magnitudes.

    Returns:
        Tuple of Pandas Series: (u_component, v_component)
    """
    # Ensure inputs are numeric
    direction_deg = pd.to_numeric(direction_deg, errors="coerce")
    magnitude = pd.to_numeric(magnitude, errors="coerce")

    rad = _deg2rad(direction_deg)
    u = magnitude * np.sin(rad)
    v = magnitude * np.cos(rad)
    return u, v
