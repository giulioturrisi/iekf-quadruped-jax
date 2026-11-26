from __future__ import annotations

import jax
import mujoco
import numpy as np

from iekf_jax.iekf_estimator import DEFAULT_MODEL_PATH
from iekf_jax.momentum_based_residuals import MomentumBasedResiduals
from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES


jax.config.update("jax_enable_x64", True)

SCENE_PATH = DEFAULT_MODEL_PATH.parent / "scene_flat.xml"


def _ground_forces(model: mujoco.MjModel, data: mujoco.MjData, foot_body_ids: list[int]) -> np.ndarray:
    """Force (4, 3) of the ground on each foot, in the world frame."""
    forces = np.zeros((len(foot_body_ids), 3))
    for contact_id in range(data.ncon):
        contact = data.contact[contact_id]
        bodies = (model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2])
        for foot, body_id in enumerate(foot_body_ids):
            if body_id in bodies and 0 in bodies:
                wrench = np.zeros(6)
                mujoco.mj_contactForce(model, data, contact_id, wrench)
                # The contact force acts on geom2 and its reaction on geom1.
                force = contact.frame.reshape(3, 3).T @ wrench[:3]
                forces[foot] += force if bodies[1] == body_id else -force
    return forces


def _simulate(base_height: float, duration: float, settle_time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hold the home pose with a PD and run the observer on the ground-truth base state. Return the estimated and
    true foot forces and the contacts after settle_time."""
    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    data.qpos[:] = model.key_qpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "home")]
    data.qpos[2] = base_height
    home_joint_positions = data.qpos[7:19].copy()
    foot_body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in DEFAULT_FOOT_BODY_NAMES]
    observer = MomentumBasedResiduals(DEFAULT_MODEL_PATH)

    estimated, true, contacts = [], [], []
    for _ in range(round(duration / model.opt.timestep)):
        data.ctrl[:12] = 50.0 * (home_joint_positions - data.qpos[7:19]) - 5.0 * data.qvel[6:18]
        mujoco.mj_step(model, data)
        flags = observer.step(
            data.qpos[7:19],
            data.qvel[6:18],
            data.qfrc_actuator[6:18],
            data.qpos[3:7],
            data.qvel[0:3],
            data.qvel[3:6],
            model.opt.timestep,
        )
        if data.time > settle_time:
            estimated.append(observer.foot_forces.copy())
            true.append(_ground_forces(model, data, foot_body_ids))
            contacts.append(flags)
    return np.array(estimated), np.array(true), np.array(contacts)


def test_standing_robot_has_its_weight_on_the_feet() -> None:
    estimated, true, contacts = _simulate(base_height=0.27, duration=1.0, settle_time=0.3)
    assert contacts.all()
    # The model Coulomb friction is smoothed around zero joint velocity, the simulated one is not.
    np.testing.assert_allclose(estimated, true, atol=5.0)


def test_flying_robot_has_no_contacts() -> None:
    estimated, true, contacts = _simulate(base_height=2.0, duration=0.4, settle_time=0.05)
    assert not true.any()
    assert not contacts.any()
    np.testing.assert_allclose(estimated, 0.0, atol=1e-3)

