"""TensorFlow device detection and configuration utilities.

This module provides utilities for automatic device detection (CUDA/MPS/CPU)
and TensorFlow device configuration for optimal performance.
"""

import logging
from typing import Dict, Optional, List
import tensorflow as tf

# Configure logging
logger = logging.getLogger(__name__)


def is_gpu_available() -> bool:
    """Check if CUDA GPU is available.

    Returns:
        bool: True if CUDA GPU is available, False otherwise.
    """
    gpus = tf.config.list_physical_devices('GPU')
    return len(gpus) > 0


def is_mps_available() -> bool:
    """Check if Apple Metal Performance Shaders (MPS) is available.

    MPS is available on Apple Silicon (M1/M2/M3) Macs with macOS 12.3+.

    Returns:
        bool: True if MPS is available, False otherwise.
    """
    # TensorFlow on macOS uses Metal through GPU device type
    # Check if running on macOS with Apple Silicon
    try:
        # Try to build on MPS - if it fails, MPS is not available
        physical_devices = tf.config.list_physical_devices('GPU')
        if physical_devices:
            # On Apple Silicon, GPU devices use Metal backend
            return True
    except Exception:
        pass
    return False


def get_device() -> str:
    """Get the best available device for TensorFlow computation.

    Priority order: CUDA GPU > MPS (Apple Silicon) > CPU

    Returns:
        str: Device identifier ('GPU' or 'CPU').
    """
    if is_gpu_available():
        gpus = tf.config.list_physical_devices('GPU')
        logger.info(f"CUDA GPU detected: {len(gpus)} device(s) available")
        return 'GPU'
    elif is_mps_available():
        logger.info("Apple Metal Performance Shaders (MPS) detected")
        return 'GPU'
    else:
        logger.info("No GPU detected, using CPU")
        return 'CPU'


def get_device_info() -> Dict[str, any]:
    """Get detailed information about the current device configuration.

    Returns:
        dict: Dictionary containing device information with keys:
            - device_type: 'GPU' or 'CPU'
            - device_name: Name/description of the device
            - device_count: Number of devices available
            - memory_growth_enabled: Whether memory growth is enabled (GPU only)
            - mixed_precision_enabled: Whether mixed precision is enabled
    """
    device_type = get_device()
    info = {
        'device_type': device_type,
        'device_name': 'Unknown',
        'device_count': 0,
        'memory_growth_enabled': False,
        'mixed_precision_enabled': False,
    }

    if device_type == 'GPU':
        gpus = tf.config.list_physical_devices('GPU')
        info['device_count'] = len(gpus)

        if gpus:
            # Get device details
            gpu_details = tf.config.experimental.get_device_details(gpus[0])
            info['device_name'] = gpu_details.get('device_name', 'Unknown GPU')

            # Check if memory growth is enabled
            try:
                info['memory_growth_enabled'] = tf.config.experimental.get_memory_growth(gpus[0])
            except Exception:
                pass
    else:
        # CPU info
        cpus = tf.config.list_physical_devices('CPU')
        info['device_count'] = len(cpus)
        info['device_name'] = 'CPU'

    # Check mixed precision policy
    policy = tf.keras.mixed_precision.global_policy()
    info['mixed_precision_enabled'] = policy.name != 'float32'

    return info


def configure_device(
    memory_growth: bool = True,
    mixed_precision: bool = False,
    gpu_memory_limit_mb: Optional[int] = None,
    visible_devices: Optional[List[int]] = None
) -> None:
    """Configure TensorFlow device settings for optimal performance.

    Args:
        memory_growth (bool): Enable memory growth for GPUs to avoid
            allocating all GPU memory at once. Default: True.
        mixed_precision (bool): Enable mixed precision (float16) training
            for faster computation on compatible GPUs. Default: False.
        gpu_memory_limit_mb (int, optional): Limit GPU memory usage to
            specified MB. Default: None (no limit).
        visible_devices (list of int, optional): List of GPU device IDs
            to make visible. Default: None (all devices visible).

    Example:
        >>> configure_device(memory_growth=True, mixed_precision=True)
        >>> configure_device(gpu_memory_limit_mb=4096, visible_devices=[0])
    """
    gpus = tf.config.list_physical_devices('GPU')

    if not gpus:
        logger.info("No GPU detected. Device configuration applies to CPU only.")
        if mixed_precision:
            logger.warning("Mixed precision requested but not recommended for CPU.")
        return

    try:
        # Set visible devices if specified
        if visible_devices is not None:
            visible_gpus = [gpus[i] for i in visible_devices if i < len(gpus)]
            tf.config.set_visible_devices(visible_gpus, 'GPU')
            logger.info(f"Visible GPUs set to indices: {visible_devices}")
            gpus = visible_gpus

        # Configure each GPU
        for gpu in gpus:
            # Set memory growth
            if memory_growth:
                tf.config.experimental.set_memory_growth(gpu, True)
                logger.info(f"Memory growth enabled for {gpu.name}")

            # Set memory limit if specified
            if gpu_memory_limit_mb is not None:
                tf.config.set_logical_device_configuration(
                    gpu,
                    [tf.config.LogicalDeviceConfiguration(
                        memory_limit=gpu_memory_limit_mb
                    )]
                )
                logger.info(f"GPU memory limit set to {gpu_memory_limit_mb} MB for {gpu.name}")

        # Configure mixed precision
        if mixed_precision:
            policy = tf.keras.mixed_precision.Policy('mixed_float16')
            tf.keras.mixed_precision.set_global_policy(policy)
            logger.info("Mixed precision (float16) enabled")

        # Log final configuration
        device_info = get_device_info()
        logger.info(f"Device configuration complete: {device_info}")

    except RuntimeError as e:
        logger.error(
            f"Device configuration must be set before GPUs are initialized. "
            f"Error: {e}"
        )
        raise


def print_device_info() -> None:
    """Print detailed device information to console.

    This is a convenience function for debugging and verification.
    """
    info = get_device_info()
    print("\n" + "="*60)
    print("TensorFlow Device Configuration")
    print("="*60)
    print(f"Device Type:              {info['device_type']}")
    print(f"Device Name:              {info['device_name']}")
    print(f"Device Count:             {info['device_count']}")
    print(f"Memory Growth Enabled:    {info['memory_growth_enabled']}")
    print(f"Mixed Precision Enabled:  {info['mixed_precision_enabled']}")
    print(f"TensorFlow Version:       {tf.__version__}")
    print("="*60 + "\n")


# Auto-configure on import (optional - can be disabled by user)
def auto_configure(enable: bool = True) -> None:
    """Automatically configure device with sensible defaults.

    Args:
        enable (bool): Whether to enable auto-configuration. Default: True.
    """
    if enable:
        try:
            configure_device(memory_growth=True, mixed_precision=False)
        except Exception as e:
            logger.warning(f"Auto-configuration failed: {e}")
