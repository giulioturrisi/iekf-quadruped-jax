"""The IEKF on a MuJoCo simulation, to test a controller with the state estimator in the play_mujoco of any policy repo.

``MujocoStateEstimator`` reads the sensors of a running ``MjData`` (IMU, joint encoders, actuator torques), steps the
same ``IEKFEstimator`` of the robot node (deploy/run_state_estimator_ros2.py) at ``rate_hz`` of simulated time, and
returns the estimated base state, also as a kinematic copy of the robot that the policy input can be built from in
place of the ground truth. Typical use, after ``mj_step`` in the simulation loop::

    estimator = MujocoStateEstimator.from_deploy_config(mj_model, mj_data)
    ...
    mujoco.mj_step(mj_model, mj_data)
    estimator.update()                     # steps the filter at rate_hz of simulated time
    policy_data = estimator.estimate_data()  # MjData with the estimated base, the true joints

The contacts come from the momentum observer ("momentum_based_residuals") or the CoCo network ("learned_contact"),
as on the robot: no foot force sensor is used. The repo using it needs JAX and this
package importable (``pip install -e`` of this repo, or PYTHONPATH).

This is the estimator of the former deploy/play_mujoco.py of this repo, extracted; no script uses it yet.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import mujoco
import numpy as np

from .iekf_estimator import SUPPORTED_CONTACT_MODES as CONTACT_MODES, IEKFEstimator
from .momentum_based_residuals import CONTACT_MODE_MOMENTUM_BASED_RESIDUALS, MomentumBasedResiduals
from .types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_FOOT_NAMES, DEFAULT_JOINT_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _sensor_slice(mj_model: mujoco.MjModel, name: str) -> slice:
    sensor_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        raise ValueError(f"No sensor named {name!r} in the MuJoCo model")
    address = mj_model.sensor_adr[sensor_id]
    return slice(address, address + mj_model.sensor_dim[sensor_id])


class MujocoStateEstimator:
    """IEKF of one simulated robot, stepped with the simulated time.

    ``mj_model``/``mj_data``: the simulation (scene). ``estimator_model_path``: MuJoCo XML of the robot alone, used
    by the filter for the leg kinematics (and the momentum observer for the dynamics). ``contact_model_path``: the
    CoCo checkpoint, required by learned_contact. ``noise_std``/``initial_std``: as in deploy/config.py.
    The sensors and joints are looked up by name; the IMU is the ``imu_site_name`` site on the base body.
    """

    def __init__(
        self,
        mj_model: mujoco.MjModel,
        mj_data: mujoco.MjData,
        estimator_model_path: str | Path,
        *,
        contact_mode: str = CONTACT_MODE_MOMENTUM_BASED_RESIDUALS,
        contact_model_path: str | Path | None = None,
        noise_std: Mapping[str, Any] | None = None,
        initial_std: Mapping[str, Any] | None = None,
        rate_hz: float = 400.0,
        momentum_gain: float = 100.0,
        momentum_force_threshold: float = 20.0,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
        imu_site_name: str = "imu",
        base_body_name: str = "base",
        accelerometer_sensor: str = "imu_acc",
        gyro_sensor: str = "imu_gyro",
        quaternion_sensor: str = "imu_quat",
        print_interval: float | None = 5.0,
    ) -> None:
        if contact_mode not in CONTACT_MODES:
            raise ValueError(f"contact_mode {contact_mode!r} is not one of {CONTACT_MODES}")
        if contact_mode != CONTACT_MODE_MOMENTUM_BASED_RESIDUALS and contact_model_path is None:
            raise ValueError(f"contact_mode {contact_mode!r} needs contact_model_path (a CoCo checkpoint)")
        # The filter runs in float64.
        jax.config.update("jax_enable_x64", True)

        self.mj_model = mj_model
        self.mj_data = mj_data
        self.contact_mode = contact_mode
        self.dt = 1.0 / rate_hz
        self.print_interval = print_interval

        # Sensors and joints of the simulation, by name.
        self.accelerometer = _sensor_slice(mj_model, accelerometer_sensor)
        self.gyro = _sensor_slice(mj_model, gyro_sensor)
        self.quaternion = _sensor_slice(mj_model, quaternion_sensor)
        joint_ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
        missing = [name for name, joint_id in zip(joint_names, joint_ids) if joint_id < 0]
        if missing:
            raise ValueError(f"No joints named {missing} in the MuJoCo model")
        self.joint_qpos = np.asarray([mj_model.jnt_qposadr[joint_id] for joint_id in joint_ids])
        self.joint_dof = np.asarray([mj_model.jnt_dofadr[joint_id] for joint_id in joint_ids])
        # The estimate is written into a kinematic copy of the robot: the free joint of the base.
        base_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, base_body_name)
        free_joint = mj_model.body_jntadr[base_id]
        if free_joint < 0 or mj_model.jnt_type[free_joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"Body {base_body_name!r} has no free joint")
        self.base_qpos = mj_model.jnt_qposadr[free_joint]
        self.base_dof = mj_model.jnt_dofadr[free_joint]
        # The filter estimates the IMU frame: the imu site, on the base with the base orientation.
        self.imu_site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, imu_site_name)
        if self.imu_site_id < 0 or mj_model.site_bodyid[self.imu_site_id] != base_id:
            raise ValueError(f"Site {imu_site_name!r} is not on body {base_body_name!r}")

        # The momentum-based residuals give the foot contacts of the filter; learned_contact ignores the contacts.
        self.momentum_based_residuals = None
        if contact_mode == CONTACT_MODE_MOMENTUM_BASED_RESIDUALS:
            self.momentum_based_residuals = MomentumBasedResiduals(
                estimator_model_path,
                list(joint_names),
                list(foot_names),
                gain=momentum_gain,
                contact_force_threshold=momentum_force_threshold,
            )
        self.filter = IEKFEstimator(
            num_robots=1,
            model_path=estimator_model_path,
            joint_names=list(joint_names),
            foot_names=list(foot_names),
            contact_mode=contact_mode,
            contact_covariance_model_path=contact_model_path,
            noise_std=noise_std,
            initial_std=initial_std,
            imu_site_name=imu_site_name,
            base_body_name=base_body_name,
            dtype=jnp.float64,
        )
        self.no_contacts = np.zeros(len(foot_names), dtype=bool)

        self._estimate_data = mujoco.MjData(mj_model)
        self.squared_errors: list[tuple[float, float]] = []
        self.reset()

    @classmethod
    def from_deploy_config(cls, mj_model: mujoco.MjModel, mj_data: mujoco.MjData, **overrides: Any) -> "MujocoStateEstimator":
        """The settings of deploy/config.py of this repo (robot, contact mode, CoCo checkpoint, noise, rate);
        ``overrides`` replace any constructor argument."""
        from deploy import config

        settings = dict(
            estimator_model_path=PROJECT_ROOT / "robot_model" / config.robot / f"{config.robot}.xml",
            contact_mode=config.iekf_contact_mode,
            contact_model_path=None
            if config.iekf_contact_mode == CONTACT_MODE_MOMENTUM_BASED_RESIDUALS
            else PROJECT_ROOT / config.iekf_contact_covariance_model,
            noise_std=config.iekf_noise_std,
            initial_std=config.iekf_initial_std,
            rate_hz=config.output_rate_hz,
            momentum_gain=config.momentum_based_residuals_gain,
            momentum_force_threshold=config.momentum_based_residuals_force_threshold,
            joint_names=config.joint_names,
            foot_names=config.foot_names,
        )
        settings.update(overrides)
        return cls(mj_model, mj_data, settings.pop("estimator_model_path"), **settings)

    def reset(self) -> None:
        """Start from the ground-truth pose of the IMU (unlike the robot, which starts at the origin), so that the
        estimate and the goals share the world frame of the simulator; then a first step with a negligible dt, as the
        robot node. Call it after resetting the simulation too."""
        self.filter.reset(
            position=[self.mj_data.site_xpos[self.imu_site_id]],
            orientation_wxyz=[self.mj_data.qpos[self.base_qpos + 3 : self.base_qpos + 7]],
        )
        if self.momentum_based_residuals is not None:
            self.momentum_based_residuals.reset()
        self.step(1e-6)
        self.next_time = self.mj_data.time
        self.squared_errors = []

    def step(self, dt: float) -> None:
        """One filter step with the current sensor readings."""
        data = self.mj_data
        joint_positions = data.qpos[self.joint_qpos]
        joint_velocities = data.qvel[self.joint_dof]
        # tau_est: the torque the actuators applied in the last step (on the robot, from the motor current).
        joint_torques = data.qfrc_actuator[self.joint_dof]
        gyro = data.sensordata[self.gyro]
        contacts = self.no_contacts
        if self.momentum_based_residuals is not None:
            # As the robot node: the observer reads the base state of the last filter step.
            base_state = self.base_state()
            contacts = self.momentum_based_residuals.step(
                joint_positions,
                joint_velocities,
                joint_torques,
                base_state["quat_wxyz"],
                base_state["linear_velocity"],
                base_state["angular_velocity"],
                dt,
            )
        self.filter.step(
            np.concatenate((gyro, data.sensordata[self.accelerometer])),
            joint_positions,
            contacts,
            dt,
            joint_velocities=joint_velocities,
            joint_torques=joint_torques,
            # Orientation of the imu site (the IMU's own estimate), for a contact model that uses projected gravity.
            imu_orientation_wxyz=data.sensordata[self.quaternion],
        )

    def update(self) -> int:
        """Step the filter at ``rate_hz`` of simulated time up to ``mj_data.time``, so it does not depend on the
        real-time factor nor on the simulation step. Returns the number of filter steps."""
        steps = 0
        while self.mj_data.time >= self.next_time - 1e-9:
            self.step(self.dt)
            self.next_time += self.dt
            steps += 1
            if self.print_interval is not None:
                self._log_error()
        return steps

    def imu_state(self) -> dict[str, np.ndarray]:
        """The filter state (the IMU frame): R, quat_wxyz, position, linear_velocity, biases, covariance."""
        return {name: value[0] for name, value in self.filter.state_dict().items()}

    def base_state(self) -> dict[str, np.ndarray]:
        """The state of the base origin, world frame; angular_velocity is the latest gyro reading minus the estimated
        bias, base frame."""
        gyro = self.mj_data.sensordata[self.gyro][None]
        return {name: value[0] for name, value in self.filter.base_state_dict(gyro).items()}

    def estimate_data(self) -> mujoco.MjData:
        """Kinematic copy of the simulation with the estimated base (qvel in MuJoCo convention: world-frame linear,
        base-frame angular velocity) and the true joints, to build the policy input as from the ground truth."""
        state = self.base_state()
        data = self._estimate_data
        data.qpos[:] = self.mj_data.qpos
        data.qvel[:] = self.mj_data.qvel
        data.qpos[self.base_qpos : self.base_qpos + 3] = state["position"]
        data.qpos[self.base_qpos + 3 : self.base_qpos + 7] = state["quat_wxyz"]
        data.qvel[self.base_dof : self.base_dof + 3] = state["linear_velocity"]
        data.qvel[self.base_dof + 3 : self.base_dof + 6] = state["angular_velocity"]
        return data

    def _log_error(self) -> None:
        """Accumulate the velocity errors against the ground truth of the IMU, and print them with the position and
        yaw errors. The body-frame error (the training metric) does not see a yaw drift: the world-frame one does."""
        state = self.imu_state()
        rotation = self.mj_data.site_xmat[self.imu_site_id].reshape(3, 3)
        imu_velocity = np.zeros(6)  # [angular, linear], world frame
        mujoco.mj_objectVelocity(self.mj_model, self.mj_data, mujoco.mjtObj.mjOBJ_SITE, self.imu_site_id, imu_velocity, 0)
        error_world = state["linear_velocity"] - imu_velocity[3:6]
        error_body = state["R"].T @ state["linear_velocity"] - rotation.T @ imu_velocity[3:6]
        self.squared_errors.append((float(np.sum(error_body**2)), float(np.sum(error_world**2))))
        if len(self.squared_errors) * self.dt < self.print_interval:
            return
        body_rmse, world_rmse = np.sqrt(np.mean(self.squared_errors, axis=0))
        position_error = state["position"] - self.mj_data.site_xpos[self.imu_site_id]
        rotation_error = state["R"] @ rotation.T
        yaw_error = np.degrees(np.arctan2(rotation_error[1, 0], rotation_error[0, 0]))
        print(
            f"[IEKF] last {self.print_interval:.0f} s: velocity RMSE body {body_rmse:.3f} / world {world_rmse:.3f} m/s, "
            f"position error xy {np.linalg.norm(position_error[0:2]):.3f} m z {position_error[2]:+.3f} m, "
            f"yaw error {yaw_error:+.1f} deg"
        )
        self.squared_errors = []
