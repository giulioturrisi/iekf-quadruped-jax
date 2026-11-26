"""Foot contacts from momentum-based residuals: the generalized momentum observer of De Luca.

The floating-base dynamics with external forces F_i on the feet are

    M(q) v' + h(q, v) = S^T tau + tau_f(v) + sum_i J_i(q)^T F_i,

with h = C(q, v) v + g(q) the bias forces and tau_f the joint damping and Coulomb friction of the model. Since
M' = C + C^T, the generalized momentum p = M v evolves as p' = S^T tau + tau_f + C^T v - g + tau_ext, and the residual

    r(t) = K_O (p(t) - p(0) - integral(S^T tau + tau_f + C^T v - g + r) dt)

follows r' = K_O (tau_ext - r): a first-order low pass of the external generalized force that needs no acceleration
measurement (De Luca and Mattone, "Sensorless robot collision detection and hybrid force/motion control", ICRA 2005).
The three joint rows of a leg only see the force on its own foot, F_i = J_i,leg^-T r_leg, and a leg is in stance when
the ground pushes its foot up by more than a threshold.

Everything is pure JAX on MJX: ``update_residual`` updates one robot and works under ``jax.jit``, ``jax.vmap`` and
``jax.lax.scan``, so the offline evaluation replays it next to the IEKF on recorded datasets, for many envs at once.
``MomentumBasedResiduals`` wraps it for one robot in the deploy (``iekf_contact_mode = "momentum_based_residuals"``
in deploy/config.py), in place of the foot force sensors: the IEKF applies the fixed contact noise to the feet in stance.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple, Sequence

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np

from .mjx_kinematics import foot_sphere_radius, model_id
from .types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES


CONTACT_MODE_MOMENTUM_BASED_RESIDUALS = "momentum_based_residuals"


def _leg_dofs(model: mujoco.MjModel, body_id: int) -> list[int]:
    """Joint dofs between the floating base and a body, from the base outwards."""
    dofs = []
    while body_id > 0:
        for dof in range(model.body_dofadr[body_id], model.body_dofadr[body_id] + model.body_dofnum[body_id]):
            if model.jnt_type[model.dof_jntid[dof]] != mujoco.mjtJoint.mjJNT_FREE:
                dofs.append(dof)
        body_id = model.body_parentid[body_id]
    return sorted(dofs)


@dataclass(frozen=True)
class ObserverConfig:
    """Static indices and settings of the observer (hashable, a static argument under ``jax.jit``)."""

    base_qpos: int
    base_dof: int
    joint_qpos: tuple[int, ...]
    joint_dofs: tuple[int, ...]
    foot_body_ids: tuple[int, ...]
    foot_leg_dofs: tuple[tuple[int, ...], ...]
    foot_radius: float
    # Observer gain K_O [1/s], the bandwidth with which the residual follows the external forces.
    gain: float
    # Vertical foot force above which a leg is in stance [N].
    contact_force_threshold: float
    # Smoothing of the Coulomb friction of the model around zero joint velocity [rad/s].
    friction_velocity_scale: float


class ObserverModel(NamedTuple):
    """MJX model and data template of the rigid-body dynamics, and the joint friction losses."""

    mjx_model: Any
    mjx_data: Any
    frictionloss: jax.Array


class ObserverState(NamedTuple):
    """Observer state of one robot."""

    momentum: jax.Array  # generalized momentum M v of the last step [nv]
    mass_matrix: jax.Array  # mass matrix of the last step [nv, nv]
    residual: jax.Array  # low-passed external generalized force [nv]
    initialized: jax.Array  # false until the first step


def load_observer(
    model_path: str | Path,
    joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
    foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
    *,
    gain: float = 100.0,
    contact_force_threshold: float = 20.0,
    friction_velocity_scale: float = 0.05,
) -> tuple[ObserverModel, ObserverConfig]:
    """Load the MuJoCo model of the robot for ``update_residual``."""
    model = mujoco.MjModel.from_xml_path(str(model_path))
    # Rigid-body dynamics only: no collisions and no constraints (the joint friction losses are modeled in the step).
    model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT) | int(mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
    free_joints = [joint for joint in range(model.njnt) if model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_joints) != 1:
        raise ValueError(f"Expected one floating base (free joint), found {len(free_joints)}")
    joint_ids = [model_id(model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]
    foot_body_ids = tuple(model_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_names)
    foot_leg_dofs = tuple(tuple(_leg_dofs(model, body_id)) for body_id in foot_body_ids)
    for name, dofs in zip(foot_names, foot_leg_dofs):
        if len(dofs) != 3:
            raise ValueError(f"The leg of {name!r} must have 3 joint dofs to invert its foot Jacobian, got {len(dofs)}")
    config = ObserverConfig(
        base_qpos=int(model.jnt_qposadr[free_joints[0]]),
        base_dof=int(model.jnt_dofadr[free_joints[0]]),
        joint_qpos=tuple(int(model.jnt_qposadr[joint]) for joint in joint_ids),
        joint_dofs=tuple(int(model.jnt_dofadr[joint]) for joint in joint_ids),
        foot_body_ids=foot_body_ids,
        foot_leg_dofs=foot_leg_dofs,
        # The ground pushes on the bottom of the foot sphere.
        foot_radius=foot_sphere_radius(model, foot_body_ids),
        gain=float(gain),
        contact_force_threshold=float(contact_force_threshold),
        friction_velocity_scale=float(friction_velocity_scale),
    )
    observer_model = ObserverModel(mjx.put_model(model), mjx.make_data(model), jnp.asarray(model.dof_frictionloss))
    return observer_model, config


def init_observer_state(observer_model: ObserverModel, dtype: Any = jnp.float64) -> ObserverState:
    """An observer that the next step only initializes, with no external force."""
    nv = observer_model.frictionloss.shape[0]
    return ObserverState(
        momentum=jnp.zeros(nv, dtype),
        mass_matrix=jnp.zeros((nv, nv), dtype),
        residual=jnp.zeros(nv, dtype),
        initialized=jnp.zeros((), bool),
    )


def update_residual(
    observer_model: ObserverModel,
    config: ObserverConfig,
    state: ObserverState,
    joint_positions: jax.Array,
    joint_velocities: jax.Array,
    joint_torques: jax.Array,
    base_quat_wxyz: jax.Array,
    base_linear_velocity: jax.Array,
    base_angular_velocity: jax.Array,
    dt: jax.Array,
) -> tuple[ObserverState, jax.Array, jax.Array]:
    """Update the residual of one robot; return the new state, the foot forces [4, 3] and the contact flags [4].

    Pure function: call it inside a jitted function that holds ``observer_model`` as a constant (as
    ``MomentumBasedResiduals`` and the replay of the evaluation do). Passed as an argument of ``jax.jit`` at every
    call, the hundreds of arrays of the MJX model would cost milliseconds of dispatch per step.

    The joint arrays follow the joint names of ``load_observer``, ``joint_torques`` being the motor torques. The base
    state is that of the state estimator: the linear velocity of the base origin in the world frame and the angular
    velocity in the base frame. Its yaw does not matter. The foot forces are in a world frame with the estimated
    orientation.
    """
    m, data = observer_model.mjx_model, observer_model.mjx_data
    dtype = state.momentum.dtype
    base_qpos, base_dof = config.base_qpos, config.base_dof
    quat = jnp.asarray(base_quat_wxyz, dtype)
    qpos = data.qpos.astype(dtype).at[base_qpos + 3 : base_qpos + 7].set(quat / jnp.linalg.norm(quat))
    qpos = qpos.at[jnp.asarray(config.joint_qpos)].set(jnp.asarray(joint_positions, dtype))
    qvel = jnp.zeros(data.qvel.shape, dtype)
    qvel = qvel.at[base_dof : base_dof + 3].set(jnp.asarray(base_linear_velocity, dtype))
    qvel = qvel.at[base_dof + 3 : base_dof + 6].set(jnp.asarray(base_angular_velocity, dtype))
    qvel = qvel.at[jnp.asarray(config.joint_dofs)].set(jnp.asarray(joint_velocities, dtype))
    # Mass matrix (with the armature), bias forces h = C v + g and joint damping.
    d = data.replace(qpos=qpos, qvel=qvel)
    d = mjx.crb(m, mjx.com_pos(m, mjx.kinematics(m, d)))
    d = mjx.fwd_velocity(m, d)
    mass_matrix = mjx.full_m(m, d).astype(dtype)
    momentum = mass_matrix @ qvel

    dt = jnp.maximum(jnp.asarray(dt, dtype), 1e-6)
    generalized_torques = jnp.zeros_like(qvel).at[jnp.asarray(config.joint_dofs)].set(jnp.asarray(joint_torques, dtype))
    friction = -observer_model.frictionloss.astype(dtype) * jnp.tanh(qvel / config.friction_velocity_scale)
    # C^T v - g = M' v - h, with M' from the mass matrices of the last two steps.
    mass_matrix_rate_velocity = (mass_matrix - state.mass_matrix) @ qvel / dt
    model_momentum_rate = generalized_torques + d.qfrc_passive + friction + mass_matrix_rate_velocity - d.qfrc_bias
    # External force that explains the momentum change of the step. The residual low-passes it with
    # r' = K_O (tau_ext - r), discretized exactly so that it stays stable for any dt (K_O dt << 1 gives the Euler
    # integral form of the observer).
    external_force = (momentum - state.momentum) / dt - model_momentum_rate
    updated = state.residual + (1.0 - jnp.exp(-config.gain * dt)) * (external_force - state.residual)
    residual = jnp.where(state.initialized, updated, jnp.zeros_like(updated))

    forces = []
    for body_id, dofs in zip(config.foot_body_ids, config.foot_leg_dofs):
        contact_point = d.xpos[body_id] - jnp.asarray((0.0, 0.0, config.foot_radius), dtype)
        jacp, _ = mjx.jac(m, d, contact_point, jnp.asarray(body_id))
        forces.append(jnp.linalg.solve(jacp[jnp.asarray(dofs), :].astype(dtype), residual[jnp.asarray(dofs)]))
    foot_forces = jnp.stack(forces)
    contacts = foot_forces[:, 2] > config.contact_force_threshold
    state = ObserverState(momentum, mass_matrix, residual, jnp.ones((), bool))
    return state, foot_forces, contacts


class MomentumBasedResiduals:
    """``update_residual`` for one robot with its state, for the deploy (about 0.1 ms per step on the CPU, the model
    compiled in as a constant): estimate the foot forces and contacts from the joint readings and the estimated base
    state. ``foot_forces``, ``contacts`` and ``residual`` hold the results of the last step."""

    def __init__(
        self,
        model_path: str | Path,
        joint_names: Sequence[str] = DEFAULT_JOINT_NAMES,
        foot_names: Sequence[str] = DEFAULT_FOOT_BODY_NAMES,
        *,
        gain: float = 100.0,
        contact_force_threshold: float = 20.0,
        friction_velocity_scale: float = 0.05,
        dtype: Any = jnp.float64,
    ) -> None:
        self.observer_model, self.config = load_observer(
            model_path,
            joint_names,
            foot_names,
            gain=gain,
            contact_force_threshold=contact_force_threshold,
            friction_velocity_scale=friction_velocity_scale,
        )
        self.dtype = dtype
        self._update_residual = jax.jit(partial(update_residual, self.observer_model, self.config))
        self.reset()

    @property
    def contact_force_threshold(self) -> float:
        return self.config.contact_force_threshold

    def reset(self) -> None:
        """Restart the observer: the next step only initializes it, with no external force."""
        self.state = init_observer_state(self.observer_model, self.dtype)
        self.residual = np.zeros(self.state.residual.shape)
        self.foot_forces = np.zeros((len(self.config.foot_body_ids), 3))
        self.contacts = np.zeros(len(self.config.foot_body_ids), dtype=bool)

    def step(
        self,
        joint_positions: np.ndarray,
        joint_velocities: np.ndarray,
        joint_torques: np.ndarray,
        base_quat_wxyz: np.ndarray,
        base_linear_velocity: np.ndarray,
        base_angular_velocity: np.ndarray,
        dt: float,
    ) -> np.ndarray:
        """Update the residual and return the contact flags (4,) in foot order (see ``update_residual``)."""
        self.state, foot_forces, contacts = self._update_residual(
            self.state,
            np.asarray(joint_positions, np.float64),
            np.asarray(joint_velocities, np.float64),
            np.asarray(joint_torques, np.float64),
            np.asarray(base_quat_wxyz, np.float64),
            np.asarray(base_linear_velocity, np.float64),
            np.asarray(base_angular_velocity, np.float64),
            np.float64(dt),
        )
        self.residual = np.asarray(self.state.residual)
        self.foot_forces = np.asarray(foot_forces)
        self.contacts = np.asarray(contacts)
        return self.contacts.copy()
