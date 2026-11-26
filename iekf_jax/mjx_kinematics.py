"""MJX kinematics helpers for fixed-shape foot position measurements.

MJX is used only for deterministic forward kinematics: foot positions relative
to the IMU/body frame. The filter does not step MJX physics and does not depend
on MJX contact buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from .contact_candidates import ContactCandidate, default_extra_candidates
from .types import IEKFConfig, N_CONTACTS


@dataclass(frozen=True)
class MJXKinematics:
    """MuJoCo and MJX objects sharing one derived IEKF kinematics config."""

    mujoco_model: mujoco.MjModel
    mjx_model: object
    mjx_data: object
    config: IEKFConfig


def model_id(model: mujoco.MjModel, obj_type: mujoco.mjtObj, name: str) -> int:
    # mj_name2id returns -1 for unknown names instead of raising, so fail loudly
    # here rather than silently indexing the last body/site/joint later.
    obj_id = mujoco.mj_name2id(model, obj_type, name)
    if obj_id < 0:
        raise ValueError(f"Could not find {obj_type.name} named {name!r} in MuJoCo model")
    return int(obj_id)


def freejoint_qpos_indices(model: mujoco.MjModel) -> tuple[int, ...] | None:
    # A free joint occupies 7 qpos entries: position (x, y, z) + quaternion (w, x, y, z).
    # Return None for fixed-base models that have no floating base.
    for joint_id in range(model.njnt):
        if int(model.jnt_type[joint_id]) == int(mujoco.mjtJoint.mjJNT_FREE):
            qpos_adr = int(model.jnt_qposadr[joint_id])
            return tuple(range(qpos_adr, qpos_adr + 7))
    return None


def foot_sphere_radius(model: mujoco.MjModel, foot_body_ids: Sequence[int]) -> float:
    """Radius of the collision sphere centred on every foot body origin, or 0.0 if the feet have none.

    The IEKF measures the foot body origin. When it is the centre of a spherical foot, the sphere rolls on the ground
    during stance and its centre moves, which ``iekf_math.propagate`` compensates for.
    """
    radii = []
    for body_id in foot_body_ids:
        spheres = [
            geom
            for geom in range(model.ngeom)
            if model.geom_bodyid[geom] == body_id
            and model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_SPHERE
            and (model.geom_contype[geom] or model.geom_conaffinity[geom])
        ]
        if not spheres:
            return 0.0
        if np.linalg.norm(model.geom_pos[spheres[0]]) > 1e-9:
            raise ValueError("The foot collision sphere must be centred on the foot body origin, the measured point")
        radii.append(float(model.geom_size[spheres[0], 0]))
    if max(radii) - min(radii) > 1e-9:
        raise ValueError(f"The feet have different radii: {radii}")
    return radii[0]


def create_mjx_kinematics(
    model: mujoco.MjModel,
    joint_names: Sequence[str],
    foot_names: Sequence[str],
    *,
    extra_candidates: Sequence[ContactCandidate] | None = None,
    imu_site_name: str = "imu",
    base_body_name: str = "base",
    dtype: Any = jnp.float64,
    config_overrides: Mapping[str, Any] | None = None,
    mjx_model: object | None = None,
    mjx_data: object | None = None,
) -> MJXKinematics:
    """Create the single MJX kinematics configuration used by every IEKF adapter.

    ``extra_candidates`` are the contact candidates after the feet (``contact_candidates.py``); by default the four
    calf midpoints."""
    # Normalize inputs to immutable tuples of str for the frozen config.
    joint_names = tuple(str(name) for name in joint_names)
    foot_names = tuple(str(name) for name in foot_names)
    if len(foot_names) != N_CONTACTS:
        raise ValueError(f"Expected {N_CONTACTS} foot names, got {len(foot_names)}")

    if extra_candidates is None:
        extra_candidates = default_extra_candidates(model, foot_names)

    # Fresh MjData only to grab the model's default qpos (qpos0) as a template.
    data = mujoco.MjData(model)

    # User overrides go first; the model-derived ids below always win over them.
    # use_mjx_kinematics is not an IEKFConfig field, so drop it if passed.
    overrides = dict(config_overrides or {})
    overrides.pop("use_mjx_kinematics", None)
    foot_body_ids = tuple(model_id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in foot_names)
    overrides.update(
        foot_names=foot_names,
        # Feet are tracked via body ids; site ids are unused placeholders (-1).
        foot_site_ids=(-1,) * N_CONTACTS,
        foot_body_ids=foot_body_ids,
        foot_radius=foot_sphere_radius(model, foot_body_ids),
        extra_candidate_body_ids=tuple(
            model_id(model, mujoco.mjtObj.mjOBJ_BODY, candidate.body) for candidate in extra_candidates
        ),
        extra_candidate_offsets=tuple(value for candidate in extra_candidates for value in candidate.offset),
        imu_site_id=model_id(model, mujoco.mjtObj.mjOBJ_SITE, imu_site_name),
        base_body_id=model_id(model, mujoco.mjtObj.mjOBJ_BODY, base_body_name),
        # qpos address of each actuated joint, in the order of joint_names,
        # so a measured joint vector can be scattered into the full qpos.
        joint_qpos_indices=tuple(
            int(model.jnt_qposadr[model_id(model, mujoco.mjtObj.mjOBJ_JOINT, name)])
            for name in joint_names
        ),
        qpos_template=np.asarray(data.qpos, dtype=np.float64),
        freejoint_qpos_indices=freejoint_qpos_indices(model),
        dtype=dtype,
    )
    config = IEKFConfig(**overrides)

    # Reuse pre-built MJX model/data when given (e.g. from the cache in
    # load_mjx_kinematics) to avoid re-uploading the model to the device.
    return MJXKinematics(
        mujoco_model=model,
        mjx_model=mjx.put_model(model) if mjx_model is None else mjx_model,
        mjx_data=mjx.make_data(model) if mjx_data is None else mjx_data,
        config=config,
    )


@lru_cache(maxsize=None)
def _load_mjx_assets(model_path: str) -> tuple[mujoco.MjModel, object, object]:
    """Load immutable MJX assets once so single and batched adapters share them."""
    model = mujoco.MjModel.from_xml_path(model_path)
    return model, mjx.put_model(model), mjx.make_data(model)


def load_mjx_kinematics(
    model_path: str | Path,
    joint_names: Sequence[str],
    foot_names: Sequence[str],
    **kwargs: Any,
) -> MJXKinematics:
    """Load a MuJoCo XML and create its shared MJX kinematics objects."""
    # Resolve to an absolute path so the lru_cache key is unique per file.
    resolved_path = str(Path(model_path).expanduser().resolve())
    model, mjx_model, mjx_data = _load_mjx_assets(resolved_path)
    return create_mjx_kinematics(
        model,
        joint_names,
        foot_names,
        mjx_model=mjx_model,
        mjx_data=mjx_data,
        **kwargs,
    )


def build_qpos_from_joints(
    qpos_template: jax.Array,
    joint_qpos_indices: Sequence[int],
    joint_qpos: jax.Array,
    freejoint_qpos_indices: Optional[Sequence[int]] = None,
) -> jax.Array:
    """Build a full MuJoCo ``qpos`` from a fixed joint vector."""
    # Scatter the measured joint angles into the template qpos.
    qpos = jnp.asarray(qpos_template).at[jnp.asarray(tuple(joint_qpos_indices), dtype=jnp.int32)].set(joint_qpos)
    # Pin the floating base at the world origin with identity orientation, so
    # world-frame FK outputs are effectively expressed in the base frame.
    if freejoint_qpos_indices is not None:
        free_idx = jnp.asarray(tuple(freejoint_qpos_indices), dtype=jnp.int32)
        identity_pose = jnp.asarray((0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0), dtype=qpos.dtype)
        qpos = qpos.at[free_idx].set(identity_pose)
    return qpos


def _run_public_mjx_kinematics(mjx_model: object, data: object) -> object:
    # Prefer mjx.kinematics (FK only, cheap); fall back to the full mjx.forward
    # on MuJoCo versions that do not expose kinematics publicly.
    if hasattr(mjx, "kinematics"):
        return mjx.kinematics(mjx_model, data)
    if hasattr(mjx, "forward"):
        return mjx.forward(mjx_model, data)
    raise AttributeError("mujoco.mjx exposes neither kinematics nor forward")


def _forward_kinematics(mjx_model: object, mjx_data_template: object, config: IEKFConfig, joint_qpos: jax.Array) -> object:
    """MJX kinematics of the given joint configuration, with the floating base at the world origin."""
    qpos = build_qpos_from_joints(
        config.qpos_template_array(),
        config.joint_qpos_indices,
        jnp.asarray(joint_qpos, dtype=config.dtype),
        config.freejoint_qpos_indices,
    )
    return _run_public_mjx_kinematics(mjx_model, mjx_data_template.replace(qpos=qpos))


def _measurement_frame(data: object, config: IEKFConfig) -> tuple[jax.Array, jax.Array]:
    """Position and rotation of the measurement frame: the IMU site if available, else the base body, else the
    world frame (identity)."""
    if config.imu_site_id is not None:
        return data.site_xpos[config.imu_site_id], data.site_xmat[config.imu_site_id].reshape(3, 3)
    if config.base_body_id is not None:
        return data.xpos[config.base_body_id], data.xmat[config.base_body_id].reshape(3, 3)
    return jnp.zeros(3, dtype=data.xpos.dtype), jnp.eye(3, dtype=data.xpos.dtype)


def foot_angular_velocities_body_mjx(
    mjx_model: object,
    mjx_data_template: object,
    config: IEKFConfig,
    joint_qpos: jax.Array,
    joint_qvel: jax.Array,
) -> jax.Array:
    """Angular velocity ``[4, 3]`` of the feet relative to the IMU/body frame, expressed in it, due to the joint
    velocities. The foot angular velocity in the world is this plus the base angular velocity (the gyro)."""
    foot_body_ids = jnp.asarray(config.foot_body_ids, dtype=jnp.int32)

    def foot_rotations(q: jax.Array) -> jax.Array:
        data = _forward_kinematics(mjx_model, mjx_data_template, config, q)
        _, frame_rotation = _measurement_frame(data, config)
        return frame_rotation.T @ data.xmat[foot_body_ids].reshape(-1, 3, 3)

    rotations, rates = jax.jvp(
        foot_rotations,
        (jnp.asarray(joint_qpos, dtype=config.dtype),),
        (jnp.asarray(joint_qvel, dtype=config.dtype),),
    )
    # dR/dt R^T = [w]x
    w_skew = rates @ jnp.swapaxes(rotations, -1, -2)
    return 0.5 * jnp.stack(
        (
            w_skew[:, 2, 1] - w_skew[:, 1, 2],
            w_skew[:, 0, 2] - w_skew[:, 2, 0],
            w_skew[:, 1, 0] - w_skew[:, 0, 1],
        ),
        axis=-1,
    )


def contact_candidate_positions_body_mjx(
    mjx_model: object,
    mjx_data_template: object,
    config: IEKFConfig,
    joint_qpos: jax.Array,
) -> jax.Array:
    """Positions ``[n, 3]`` of the contact candidates in the IMU frame: the four feet, then the extra candidates (by
    default the four calf midpoints)."""
    # Run forward kinematics for the current joint configuration.
    data = _forward_kinematics(mjx_model, mjx_data_template, config, joint_qpos)

    # Foot positions in the world frame, from body origins or sites.
    if config.foot_body_ids is not None:
        foot_body_ids = jnp.asarray(config.foot_body_ids, dtype=jnp.int32)
        foot_xpos = data.xpos[foot_body_ids]
    else:
        foot_site_ids = jnp.asarray(config.foot_site_ids, dtype=jnp.int32)
        foot_xpos = data.site_xpos[foot_site_ids]
    # Extra candidates: points fixed on their bodies, x = x_body + R_body offset.
    extra_ids = jnp.asarray(config.extra_candidate_body_ids, dtype=jnp.int32)
    offsets = jnp.asarray(config.extra_candidate_offsets, dtype=data.xpos.dtype).reshape(-1, 3)
    extra_xpos = data.xpos[extra_ids] + jnp.einsum("kij,kj->ki", data.xmat[extra_ids].reshape(-1, 3, 3), offsets)
    # Stack as (n, 3): the four feet first, then the extra candidates.
    candidate_xpos = jnp.concatenate((foot_xpos, extra_xpos), axis=0)
    # Reference frame for the measurement: IMU site if available, else the
    # base body, else the world frame (identity).
    imu_xpos, imu_xmat = _measurement_frame(data, config)

    def to_body(point_world: jax.Array) -> jax.Array:
        # p_body = R_imu^T (p_world - p_imu)
        return imu_xmat.T @ (point_world - imu_xpos)

    return jax.vmap(to_body)(candidate_xpos).reshape(config.n_candidates, 3)


def foot_positions_body_mjx(
    mjx_model: object,
    mjx_data_template: object,
    config: IEKFConfig,
    joint_qpos: jax.Array,
) -> jax.Array:
    """Return only the four legacy foot positions in the body frame."""
    return contact_candidate_positions_body_mjx(
        mjx_model, mjx_data_template, config, joint_qpos
    )[:N_CONTACTS]
