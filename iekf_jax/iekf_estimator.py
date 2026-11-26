"""Stateful contact-aided IEKF for one or many robots.

``IEKFEstimator`` holds the IEKF states and calls the pure equations in
``iekf_math.py``. It is the only IEKF class: the ROS2 deploy uses it with ``num_robots=1`` and IsaacLab uses it with one robot per
environment, so both run exactly the same code. All robots are updated in a
single ``jax.vmap``-ed call.

Two contact modes are available:

- ``"momentum_based_residuals"``: binary foot contacts with the fixed ``noise.contact`` covariance on the feet in
  contact. The contacts are given to ``step``: the stance of the generalized momentum observer
  (``momentum_based_residuals.py``), run by the caller (deploy node, ``MujocoStateEstimator``, offline evaluation);
- ``"learned_contact"``: CoCo-InEKF. All the contact candidates are always active and a TCN
  (``learning/contact/contact_tcn.py``, pure JAX) predicts the covariance of each contact-point velocity from
  proprioception, learned end to end through the IEKF.

In the learned mode the contact candidates are those of the checkpoint: the
four feet, then the extra candidates it was trained with (the four calf
midpoints, or a set chosen from simulated contacts by
``learning/contact/find_contact_candidates.py``). The momentum_based_residuals mode uses the
feet only (its four default extra slots stay inactive).
"""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from . import iekf_math
from .momentum_based_residuals import CONTACT_MODE_MOMENTUM_BASED_RESIDUALS
from .mjx_kinematics import (
    contact_candidate_positions_body_mjx,
    foot_angular_velocities_body_mjx,
    load_mjx_kinematics,
)
from .types import (
    DEFAULT_FOOT_BODY_NAMES,
    DEFAULT_JOINT_NAMES,
    N_CONTACTS,
    IEKFNoise,
    IEKFState,
)


CONTACT_MODE_LEARNED_CONTACT = "learned_contact"
SUPPORTED_CONTACT_MODES = (CONTACT_MODE_MOMENTUM_BASED_RESIDUALS, CONTACT_MODE_LEARNED_CONTACT)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "robot_model" / "go2" / "go2.xml"


def _to_numpy(value: Any, dtype: Any, shape: tuple[int, ...]) -> np.ndarray:
    """Accept numpy, JAX, lists, or torch tensors (on any device)."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype).reshape(shape)


def _projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Unit gravity direction in the frame of the orientation ``[..., 4]`` [w, x, y, z]: R^T (0, 0, -1)."""
    w, x, y, z = np.moveaxis(quat_wxyz / np.linalg.norm(quat_wxyz, axis=-1, keepdims=True), -1, 0)
    return -np.stack((2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)), axis=-1)


def _quat_multiply_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton product of [w, x, y, z] quaternions, broadcast over the leading dimensions."""
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


class IEKFEstimator:
    """Hold one IEKF state per robot and update all of them together.

    ``noise_std`` maps ``IEKFNoise`` fields to standard deviations and
    ``initial_std`` maps ``iekf_math.INITIAL_STD_BLOCKS`` names to initial
    standard deviations (one value or x, y, z each); missing entries keep the
    defaults. Deploy and IsaacLab both take them from ``deploy/config.py``.

    ``foot_radius`` is the radius of the spherical feet, whose rolling the filter compensates (see
    ``iekf_math.propagate``); by default it comes from the foot collision spheres of the model, 0 disables it.
    The compensation needs the joint velocities at every step.

    The filter estimates the IMU frame (``state_dict``); ``base_state_dict`` moves the estimate to the origin of the
    base body, using the IMU site pose on the base from the model.
    """

    def __init__(
        self,
        num_robots: int = 1,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
        *,
        contact_mode: str = CONTACT_MODE_MOMENTUM_BASED_RESIDUALS,
        contact_covariance_model_path: str | Path | None = None,
        noise_std: Optional[Mapping[str, Any]] = None,
        initial_std: Optional[Mapping[str, Any]] = None,
        imu_site_name: str = "imu",
        base_body_name: str = "base",
        foot_radius: Optional[float] = None,
        dtype: Any = jnp.float64,
    ) -> None:
        if contact_mode not in SUPPORTED_CONTACT_MODES:
            raise ValueError(f"contact_mode must be one of {SUPPORTED_CONTACT_MODES}, got {contact_mode!r}")
        self.num_robots = int(num_robots)
        self.num_joints = len(joint_names)
        self.dtype = dtype
        self.model_path = Path(model_path)
        # The learned contact module, read first: its checkpoint holds the contact candidates of the kinematics.
        contact_model = None
        extra_candidates = None
        if contact_mode == CONTACT_MODE_LEARNED_CONTACT:
            if contact_covariance_model_path is None or not str(contact_covariance_model_path).strip():
                raise ValueError(f"contact_mode={contact_mode!r} requires contact_covariance_model_path")
            # The learned contact module lives with its trainer in learning/.
            from .learning.contact.contact_tcn import checkpoint_candidates, load_contact_tcn

            contact_model = load_contact_tcn(contact_covariance_model_path, dtype)
            extra_candidates = checkpoint_candidates(contact_model[2])
        kinematics = load_mjx_kinematics(
            model_path,
            joint_names,
            foot_names,
            extra_candidates=extra_candidates,
            imu_site_name=imu_site_name,
            base_body_name=base_body_name,
            dtype=dtype,
        )
        self.config = kinematics.config
        # Contact candidates of the state: the four feet, then the extra ones.
        self.n_candidates = self.config.n_candidates
        self.foot_radius = self.config.foot_radius if foot_radius is None else float(foot_radius)
        # Pose of the IMU site in the base frame, for base_state_dict: the site must be fixed on the base body.
        model = kinematics.mujoco_model
        if model.site_bodyid[self.config.imu_site_id] != self.config.base_body_id:
            raise ValueError(f"The IMU site {imu_site_name!r} must be on the base body {base_body_name!r}")
        self.imu_position_base = np.array(model.site_pos[self.config.imu_site_id], dtype=np.float64)
        self.imu_quat_base_wxyz = np.array(model.site_quat[self.config.imu_site_id], dtype=np.float64)
        self.imu_rotation_base = np.array(iekf_math.quat_wxyz_to_rot(self.imu_quat_base_wxyz, jnp.float64))
        # Noise is passed to the jitted step as an argument, so it can be
        # changed at runtime (e.g. tuning) without recompiling.
        self.noise = IEKFNoise.from_std(noise_std or {}, dtype)
        self.initial_std = dict(initial_std or {})
        self.contact_noise_scale = 1.0

        self.contact_mode = contact_mode
        self._contact_step = None
        self.contact_uses_projected_gravity = False
        self.contact_model_metadata: Optional[dict[str, Any]] = None
        if contact_model is not None:
            from .learning.contact.contact_tcn import contact_module_step, init_contact_history

            params, contact_config, self.contact_model_metadata = contact_model
            if contact_config.n_candidates != self.n_candidates:
                raise ValueError(
                    f"{contact_covariance_model_path}: {contact_config.n_candidates} candidates in the network, "
                    f"{self.n_candidates} in its contact_candidates"
                )
            self.contact_uses_projected_gravity = "projected_gravity" in contact_config.imu_inputs
            # One feature history per robot; the network input advances at the step of its training data.
            self._fresh_contact_history = jax.vmap(lambda _: init_contact_history(contact_config, dtype))(
                jnp.arange(self.num_robots)
            )
            self._contact_history = self._fresh_contact_history
            self._contact_step = jax.jit(
                jax.vmap(
                    partial(contact_module_step, params, contact_config, float(self.contact_model_metadata["step_dt"]))
                )
            )

        # Compile the batched kernels once. Every array keeps a fixed shape
        # (num_robots, ...), so resets and steps never trigger recompilation.
        self._contact_positions = jax.jit(
            jax.vmap(partial(contact_candidate_positions_body_mjx, kinematics.mjx_model, kinematics.mjx_data, self.config))
        )
        self._foot_angular_velocities = jax.jit(
            jax.vmap(partial(foot_angular_velocities_body_mjx, kinematics.mjx_model, kinematics.mjx_data, self.config))
        )
        self._step = jax.jit(self._step_all)
        self._reset = jax.jit(self._reset_selected)
        self._state_dict = jax.jit(jax.vmap(iekf_math.state_dict))

        # Contact positions and learned covariances of the last step, for logging.
        self.last_contact_positions: Optional[np.ndarray] = None
        self.last_contact_velocity_covariance: Optional[np.ndarray] = None
        self.states: IEKFState = self._initial_states(
            np.zeros((self.num_robots, 3)),
            np.tile(np.asarray((1.0, 0.0, 0.0, 0.0)), (self.num_robots, 1)),
            np.zeros((self.num_robots, 3)),
        )

    def set_noise(self, noise: IEKFNoise) -> None:
        """Change the noise covariances; takes effect at the next step, no recompilation."""
        current = self.noise
        # Keep each field's dtype so the jitted kernels see identical input types.
        self.noise = IEKFNoise(
            *(jnp.asarray(new, dtype=jnp.asarray(old).dtype) for new, old in zip(noise, current))
        )

    def set_contact_noise_scale(self, scale: float) -> None:
        """Multiply the kinematic contact measurement covariance (larger = trust contacts less)."""
        if scale <= 0.0:
            raise ValueError(f"contact noise scale must be positive, got {scale}")
        self.contact_noise_scale = float(scale)

    def reset(
        self,
        robot_ids: Any = None,
        *,
        position: Any = None,
        orientation_wxyz: Any = None,
        linear_velocity: Any = None,
        base_position: Any = None,
    ) -> None:
        """Re-initialize the selected robots (all when ``robot_ids`` is None).

        ``position``, ``orientation_wxyz`` and ``linear_velocity`` (of the IMU, the frame the filter estimates) hold
        one row per selected robot; when omitted they default to zero / identity. ``base_position`` places the base
        origin instead (e.g. the robot odometry starting with the base at the origin): the IMU then starts at
        ``base_position + R_base p_imu_base``, with the orientation of ``orientation_wxyz``.
        """
        if base_position is not None:
            if position is not None:
                raise ValueError("Pass either position (of the IMU) or base_position, not both")
            count = len(np.arange(self.num_robots) if robot_ids is None else _to_numpy(robot_ids, np.int64, (-1,)))
            quats = (
                np.tile(np.asarray((1.0, 0.0, 0.0, 0.0)), (count, 1))
                if orientation_wxyz is None
                else _to_numpy(orientation_wxyz, np.float64, (count, 4))
            )
            rotation_imu = np.array(jax.vmap(lambda q: iekf_math.quat_wxyz_to_rot(q, jnp.float64))(jnp.asarray(quats)))
            rotation_base = rotation_imu @ self.imu_rotation_base.T
            position = _to_numpy(base_position, np.float64, (count, 3)) + rotation_base @ self.imu_position_base
        ids = (
            np.arange(self.num_robots)
            if robot_ids is None
            else _to_numpy(robot_ids, np.int64, (-1,))
        )
        count = ids.shape[0]
        positions = np.zeros((self.num_robots, 3))
        quats = np.tile(np.asarray((1.0, 0.0, 0.0, 0.0)), (self.num_robots, 1))
        velocities = np.zeros((self.num_robots, 3))
        if position is not None:
            positions[ids] = _to_numpy(position, np.float64, (count, 3))
        if orientation_wxyz is not None:
            quats[ids] = _to_numpy(orientation_wxyz, np.float64, (count, 4))
        if linear_velocity is not None:
            velocities[ids] = _to_numpy(linear_velocity, np.float64, (count, 3))
        selected = np.zeros(self.num_robots, dtype=bool)
        selected[ids] = True
        self.states = self._reset(self.states, selected, positions, quats, velocities)
        if self._contact_step is not None:
            self._contact_history = jax.tree_util.tree_map(
                lambda old, fresh: jnp.where(selected.reshape((-1,) + (1,) * (old.ndim - 1)), fresh, old),
                self._contact_history,
                self._fresh_contact_history,
            )

    def step(
        self,
        imu: Any,
        joint_positions: Any,
        contacts: Any,
        dt: Any,
        *,
        joint_velocities: Any = None,
        joint_torques: Any = None,
        imu_orientation_wxyz: Any = None,
    ) -> None:
        """Run one IEKF update for every robot.

        Shapes (a leading robot dimension may be omitted when ``num_robots == 1``):
        ``imu`` (N, 6) as [gyro, accel]; ``joint_positions`` (N, J);
        ``contacts`` (N, 4) bool, the stance of the momentum observer, ignored in learned_contact; ``dt`` scalar or (N,).
        ``joint_velocities`` (N, J) are needed by the rolling-foot compensation (``foot_radius`` > 0), and
        ``joint_torques`` (N, J) too by learned_contact. ``imu_orientation_wxyz`` (N, 4) is the orientation of the IMU
        from its own estimator (the AHRS of the robot IMU), needed by a learned model with projected gravity among its
        inputs and ignored otherwise.
        """
        n, j = self.num_robots, self.num_joints
        imu = _to_numpy(imu, np.float64, (n, 6))
        joint_positions = _to_numpy(joint_positions, np.float64, (n, j))
        dt = np.maximum(np.broadcast_to(_to_numpy(dt, np.float64, (-1,)), (n,)), 1e-6)
        # np.array copies: arrays coming from JAX are read-only, torch wants writable input.
        p_bf = np.array(self._contact_positions(jnp.asarray(joint_positions, dtype=self.dtype)))

        if self._contact_step is None:
            contact_flags = _to_numpy(contacts, bool, (n, N_CONTACTS))
            contact_velocity_cov = None
        else:
            if joint_velocities is None or joint_torques is None:
                raise ValueError(f"contact_mode={self.contact_mode!r} requires joint_velocities and joint_torques")
            # CoCo keeps every candidate active; the predicted covariance decides
            # how much each contact point may move.
            contact_flags = np.ones((n, self.n_candidates), dtype=bool)
            projected_gravity = None
            if self.contact_uses_projected_gravity:
                if imu_orientation_wxyz is None:
                    raise ValueError("This contact model uses projected gravity: pass imu_orientation_wxyz")
                projected_gravity = _projected_gravity(_to_numpy(imu_orientation_wxyz, np.float64, (n, 4)))
            self._contact_history, contact_velocity_cov = self._contact_step(
                self._contact_history,
                imu,
                joint_positions,
                _to_numpy(joint_velocities, np.float64, (n, j)),
                _to_numpy(joint_torques, np.float64, (n, j)),
                p_bf,
                dt,
                projected_gravity,
            )
            contact_velocity_cov = np.asarray(contact_velocity_cov)

        foot_angular_velocity = None
        if self.foot_radius > 0.0:
            if joint_velocities is None:
                raise ValueError("The rolling-foot compensation requires joint_velocities (foot_radius=0 disables it)")
            foot_angular_velocity = np.array(
                self._foot_angular_velocities(
                    jnp.asarray(joint_positions, dtype=self.dtype),
                    jnp.asarray(_to_numpy(joint_velocities, np.float64, (n, j)), dtype=self.dtype),
                )
            )

        self.last_contact_positions = p_bf
        self.last_contact_velocity_covariance = contact_velocity_cov
        self.states = self._step(
            self.states,
            imu,
            p_bf,
            contact_flags,
            dt,
            self.noise,
            self.contact_noise_scale,
            contact_velocity_cov,
            foot_angular_velocity,
        )

    def state_dict(self) -> dict[str, np.ndarray]:
        """Named estimates as numpy arrays with a leading robot dimension."""
        return {name: np.asarray(value) for name, value in jax.device_get(self._state_dict(self.states)).items()}

    def base_state_dict(self, gyro: Any) -> dict[str, np.ndarray]:
        """``state_dict`` with the pose and velocity of the base body origin in place of those of the IMU.

        The filter does not estimate the angular velocity: it is ``gyro`` (N, 3), the latest gyro reading, minus the
        estimated bias, returned as ``angular_velocity`` in the base frame. The base moves rigidly with the IMU:
        ``p_base = p_imu - R_base p_imu_base`` and ``v_base = v_imu - R_base (w_base x p_imu_base)``, with
        ``p_imu_base`` the IMU position on the base. The biases and the covariance remain those of the IMU state.
        """
        state = self.state_dict()
        imu_angular_velocity = _to_numpy(gyro, np.float64, (self.num_robots, 3)) - state["gyro_bias"]
        rotation = state["R"] @ self.imu_rotation_base.T
        angular_velocity = imu_angular_velocity @ self.imu_rotation_base.T
        lever_velocity = np.cross(angular_velocity, self.imu_position_base)
        state.update(
            R=rotation,
            quat_wxyz=_quat_multiply_wxyz(state["quat_wxyz"], self.imu_quat_base_wxyz * np.array((1.0, -1.0, -1.0, -1.0))),
            position=state["position"] - rotation @ self.imu_position_base,
            linear_velocity=state["linear_velocity"] - np.einsum("nij,nj->ni", rotation, lever_velocity),
            angular_velocity=angular_velocity,
        )
        return state

    def _initial_states(self, positions: Any, quats: Any, velocities: Any) -> IEKFState:
        return jax.vmap(
            lambda p, q, v: iekf_math.init_state(
                self.dtype,
                position=p,
                orientation_wxyz=q,
                linear_velocity=v,
                initial_std=self.initial_std,
                n_candidates=self.n_candidates,
            )
        )(jnp.asarray(positions), jnp.asarray(quats), jnp.asarray(velocities))

    def _reset_selected(
        self,
        states: IEKFState,
        selected: jax.Array,
        positions: jax.Array,
        quats: jax.Array,
        velocities: jax.Array,
    ) -> IEKFState:
        fresh = self._initial_states(positions, quats, velocities)

        def choose(old: jax.Array, new: jax.Array) -> jax.Array:
            mask = selected.reshape((-1,) + (1,) * (old.ndim - 1))
            return jnp.where(mask, new, old)

        return jax.tree_util.tree_map(choose, states, fresh)

    def _step_all(
        self,
        states: IEKFState,
        imu: jax.Array,
        p_bf: jax.Array,
        contact_flags: jax.Array,
        dt: jax.Array,
        noise: IEKFNoise,
        contact_noise_scale: jax.Array,
        contact_velocity_cov: Optional[jax.Array],
        foot_angular_velocity: Optional[jax.Array],
    ) -> IEKFState:
        dtype = states.R.dtype
        kin_cov = jnp.broadcast_to(
            jnp.asarray(noise.default_kinematic, dtype=dtype), (self.n_candidates, 3, 3)
        ) * jnp.asarray(contact_noise_scale, dtype=dtype)
        gravity = self.config.gravity_array()

        def step_one(state, imu_i, p_bf_i, flags_i, dt_i, cov_i, foot_w_i):
            return iekf_math.step(
                state, imu_i, p_bf_i, flags_i, dt_i, noise, gravity, kin_cov, cov_i, foot_w_i, self.foot_radius
            )

        return jax.vmap(step_one)(
            states,
            imu,
            p_bf,
            contact_flags,
            dt,
            contact_velocity_cov,
            foot_angular_velocity,
        )
