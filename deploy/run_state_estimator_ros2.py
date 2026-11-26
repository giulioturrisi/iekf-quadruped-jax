from __future__ import annotations

"""ROS 2 node for the JAX/MJX contact-aided invariant EKF."""
import os

# Fail-safe: se non è stato scelto esplicitamente altro,
# ROS 2 comunica solamente sulla macchina locale.
os.environ.setdefault("ROS_LOCALHOST_ONLY", "1")

print(
    "ROS 2 network mode:",
    "LOCALHOST" if os.environ["ROS_LOCALHOST_ONLY"] == "1" else "NETWORK",
)

import sys
import shlex
import subprocess
from pathlib import Path

# Make the project root importable (for `deploy` and `iekf_jax`).
dir_path = Path(__file__).resolve().parent
sys.path.append(str(dir_path / ".."))

ros_ws = dir_path / "ros2_ws"
setup_bash = ros_ws / "install" / "setup.bash"

# Build the custom ROS 2 message packages (dls2_interface, unitree_go) on first run.
if not setup_bash.exists():
    print("Building the msgs first...")
    subprocess.run(["colcon", "build"], cwd=ros_ws, check=True)

# The message packages are only importable after sourcing the workspace's
# setup.bash. Python can't source a bash script, so re-exec this same script
# inside a bash shell that sources it first. The env flag prevents an endless
# re-exec loop on the second run.
if os.environ.get("BASIC_LOCOMOTION_ROS2_SOURCED") != "1":
    print("Sourcing ROS2 workspace and restarting script...")
    cmd = (
        f"source {shlex.quote(str(setup_bash))} && "
        "export BASIC_LOCOMOTION_ROS2_SOURCED=1 && "
        f"exec {shlex.quote(sys.executable)} "
        + " ".join(shlex.quote(arg) for arg in [str(Path(__file__).resolve()), *sys.argv[1:]])
    )
    os.execv("/bin/bash", ["bash", "-c", cmd])


import threading
import time
from pathlib import Path
from typing import Iterable, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import jax
import jax.numpy as jnp
# Run the filter in float64; must be set before any JAX array is created.
jax.config.update("jax_enable_x64", True)

import numpy as np
import rclpy
from rclpy.node import Node

from deploy import config
from iekf_jax import CONTACT_MODE_LEARNED_CONTACT, CONTACT_MODE_MOMENTUM_BASED_RESIDUALS, IEKFEstimator
from iekf_jax.momentum_based_residuals import MomentumBasedResiduals

from dls2_interface.msg import BaseState, BlindState, Imu

# Contact modes of the deploy: the foot contacts come from the momentum observer or the CoCo network, never from
# the foot force sensors.
DEPLOY_CONTACT_MODES = (CONTACT_MODE_MOMENTUM_BASED_RESIDUALS, CONTACT_MODE_LEARNED_CONTACT)


def estimator_model_path() -> Path:
    # MuJoCo XML used for forward kinematics. Defaults to the robot in
    # deploy/config.py; IEKF_MUJOCO_XML overrides it (relative paths are
    # resolved from the project root).
    default_path = PROJECT_ROOT / "robot_model" / config.robot / f"{config.robot}.xml"
    model_path = Path(os.environ.get("IEKF_MUJOCO_XML", default_path)).expanduser()
    return model_path if model_path.is_absolute() else PROJECT_ROOT / model_path


class StateEstimatorROS2(Node):
    def __init__(self) -> None:
        super().__init__("StateEstimatorROS2")

        if config.iekf_contact_mode not in DEPLOY_CONTACT_MODES:
            raise ValueError(f"iekf_contact_mode {config.iekf_contact_mode!r} is not one of {DEPLOY_CONTACT_MODES}")
        self.leg_order = tuple(config.leg_order)

        # The filter steps and publishes on a timer at output_rate_hz, the rate of the IsaacLab training data
        # (collect_dataset.py), with the latest BlindState and Imu readings; it is decoupled from their rates.
        self.output_rate_hz = config.output_rate_hz

        # The momentum-based residuals give the foot contacts of the filter.
        self.momentum_based_residuals = None
        if config.iekf_contact_mode == CONTACT_MODE_MOMENTUM_BASED_RESIDUALS:
            self.momentum_based_residuals = MomentumBasedResiduals(
                estimator_model_path(),
                config.joint_names,
                config.foot_names,
                gain=config.momentum_based_residuals_gain,
                contact_force_threshold=config.momentum_based_residuals_force_threshold,
            )

        # Same estimator class and settings (deploy/config.py) used in IsaacLab, with a single robot.
        self.filter = IEKFEstimator(
            num_robots=1,
            model_path=estimator_model_path(),
            joint_names=config.joint_names,
            foot_names=config.foot_names,
            contact_mode=config.iekf_contact_mode,
            contact_covariance_model_path=PROJECT_ROOT / config.iekf_contact_covariance_model
            if config.iekf_contact_mode == CONTACT_MODE_LEARNED_CONTACT
            else None,
            noise_std=config.iekf_noise_std,
            initial_std=config.iekf_initial_std,
            imu_site_name=os.environ.get("IEKF_IMU_SITE_NAME", "imu"),
            base_body_name=os.environ.get("IEKF_BASE_BODY_NAME", "base"),
            dtype=jnp.float64,
        )
        print("IEKF contact mode:", config.iekf_contact_mode)
        # BlindState index of each joint of config.joint_names, from BlindState.joints_name (first message).
        self.joint_indices: list[int] | None = None

        self.subscription_blind_state = self.create_subscription(BlindState, "/blind_state", self.blind_state_callback, 1)
        self.subscription_imu = self.create_subscription(Imu, "/imu", self.imu_callback, 1)
        self.publisher_estimated_base_state = self.create_publisher(BaseState, "/base_state_iekf", 1)

        self.output_timer = self.create_timer(1.0 / self.output_rate_hz, self.update_and_publish)

        # Filter bookkeeping: the filter is initialized once both a BlindState and
        # an Imu have arrived; dt between updates is measured with the host clock.
        self.initialized = False
        self.last_update_time: float | None = None
        self.publish_count = 0

        # Latest sensor readings, overwritten on every BlindState and Imu message.
        self.joint_positions = np.zeros(len(config.joint_names), dtype=np.float64)
        self.joint_velocities = np.zeros(len(config.joint_names), dtype=np.float64)
        self.joint_torques = np.zeros(len(config.joint_names), dtype=np.float64)
        # learned_contact ignores the contacts given to the filter; the momentum observer replaces them.
        self.contacts = np.zeros(len(self.leg_order), dtype=bool)
        self.received_blind_state = False
        self.received_imu = False
        self.imu_accel = np.zeros(3, dtype=np.float64)
        self.imu_gyro = np.zeros(3, dtype=np.float64)
        self.imu_quat_wxyz = np.asarray((1.0, 0.0, 0.0, 0.0), dtype=np.float64)

        # Interactive Command Line ----------------------------
        from console_state_estimator import ConsoleStateEstimator
        self.console = ConsoleStateEstimator(estimator_node=self)
        thread_console = threading.Thread(target=self.console.interactive_command_line)
        thread_console.daemon = True
        thread_console.start()


    def _joint_indices(self, joints_name: Sequence[str]) -> list[int]:
        # BlindState index of each joint of config.joint_names. Without names, the joints are in config.joint_names
        # order (the MuJoCo order).
        if len(joints_name) == 0:
            return list(range(len(config.joint_names)))
        names = list(joints_name)
        missing = [joint for joint in config.joint_names if joint not in names]
        if missing:
            raise ValueError(f"BlindState.joints_name {names} misses {missing}")
        return [names.index(joint) for joint in config.joint_names]

    def blind_state_callback(self, msg) -> None:
        # Joint angles, velocities and torques, reordered to config.joint_names.
        if self.joint_indices is None:
            self.joint_indices = self._joint_indices(msg.joints_name)
        positions = np.asarray(msg.joints_position, dtype=np.float64)
        velocities = np.asarray(msg.joints_velocity, dtype=np.float64)
        efforts = np.asarray(msg.joints_effort, dtype=np.float64)
        self.joint_positions = positions[self.joint_indices]
        self.joint_velocities = velocities[self.joint_indices]
        # Joint torques are used by the momentum observer and the CoCo network; zeros if not published.
        self.joint_torques = efforts[self.joint_indices] if efforts.size else np.zeros(len(config.joint_names))
        self.received_blind_state = True
        self.initialize_if_ready()

    def imu_callback(self, msg) -> None:
        self.imu_accel = np.asarray(msg.linear_acceleration, dtype=np.float64).reshape(3)
        self.imu_gyro = np.asarray(msg.angular_velocity, dtype=np.float64).reshape(3)
        # Imu.orientation is xyzw; the filter uses wxyz.
        quat_wxyz = np.roll(np.asarray(msg.orientation, dtype=np.float64).reshape(4), 1)
        # Renormalize; guard against an all-zero quaternion before the IMU is ready.
        quat_norm = np.linalg.norm(quat_wxyz)
        if quat_norm > 1e-12:
            self.imu_quat_wxyz = quat_wxyz / quat_norm
        self.received_imu = True
        self.initialize_if_ready()

    def initialize_if_ready(self) -> None:
        # Once both a BlindState and an Imu have arrived: initialize the filter (orientation from the IMU
        # quaternion, feet from kinematics with a negligible dt) instead of propagating.
        # From then on the output timer steps it.
        if self.initialized or not (self.received_blind_state and self.received_imu):
            return
        # The odometry starts with the base (whose state is published), not the IMU, at the origin.
        self.filter.reset(orientation_wxyz=self.imu_quat_wxyz, base_position=np.zeros(3))
        self.step_filter(1e-6)
        self.last_update_time = time.perf_counter()
        self.initialized = True
        print("Filter initialized from the first BlindState and Imu messages")

    def update_and_publish(self) -> None:
        # Timer callback at output_rate_hz: propagate with the IMU and correct with the
        # leg kinematics of the latest readings, then publish the estimate.
        if not self.initialized:
            return
        now = time.perf_counter()
        dt = now - self.last_update_time
        self.last_update_time = now
        self.step_filter(dt)
        self.publish_estimated_state()

    def step_filter(self, dt: float) -> None:
        contacts = self.contacts
        if self.momentum_based_residuals is not None:
            # The observer reads the base state of the last filter step.
            base_state = self.estimated_state()
            contacts = self.momentum_based_residuals.step(
                self.joint_positions,
                self.joint_velocities,
                self.joint_torques,
                base_state["quat_wxyz"],
                base_state["linear_velocity"],
                base_state["angular_velocity"],
                dt,
            )
        self.filter.step(
            np.concatenate((self.imu_gyro, self.imu_accel)),
            self.joint_positions,
            contacts,
            dt,
            joint_velocities=self.joint_velocities,
            joint_torques=self.joint_torques,
            # Orientation from the IMU's own estimator, for a contact model that uses projected gravity.
            imu_orientation_wxyz=self.imu_quat_wxyz,
        )

    def estimated_state(self) -> dict[str, np.ndarray]:
        # The estimator is batched; this node runs a single robot (row 0). The filter estimates the IMU frame: this is
        # the state of the base origin, with the angular velocity from the latest gyro reading.
        return {name: value[0] for name, value in self.filter.base_state_dict(self.imu_gyro).items()}


    def publish_estimated_state(self) -> None:
        # Publish the latest filter estimate as a BaseState.
        state = self.estimated_state()
        msg = BaseState()
        msg.frame_id = "world"
        msg.robot_name = config.robot
        msg.sequence_id = int(self.publish_count)
        msg.timestamp = float(self.get_clock().now().nanoseconds) * 1e-9
        
        msg.pose.position = state["position"].tolist()
        # Filter quaternion is wxyz; BaseState expects xyzw.
        msg.pose.orientation = np.roll(state["quat_wxyz"], -1).tolist()
        msg.velocity.linear = state["linear_velocity"].tolist()
        # The filter does not estimate angular velocity: the latest gyro
        # reading corrected by the estimated gyro bias (base frame).
        msg.velocity.angular = state["angular_velocity"].tolist()

        # Foot contacts the filter currently uses (4 feet, calf candidates excluded).
        contact_states = state["contact_active"].astype(bool).tolist()
        msg.stance_status = contact_states

        self.publisher_estimated_base_state.publish(msg)
        self.publish_count += 1




def main(args: Iterable[str] | None = None) -> None:
    rclpy.init(args=args)
    node = StateEstimatorROS2()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
