from __future__ import annotations

import importlib
import subprocess
import sys


ROS_MODULES = ("rclpy", "unitree_go", "dls2_interface")


def test_core_import_does_not_import_ros2_modules() -> None:
    for module_name in ROS_MODULES:
        sys.modules.pop(module_name, None)

    importlib.import_module("iekf_jax.iekf_math")

    for module_name in ROS_MODULES:
        assert module_name not in sys.modules


def test_package_import_does_not_import_torch() -> None:
    # The deploy runs without PyTorch installed;
    # The IEKF never needs torch, the CoCo contact module included (it is pure JAX).
    code = "import sys, iekf_jax; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0
