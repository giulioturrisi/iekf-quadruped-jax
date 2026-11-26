from __future__ import annotations

import jax
import mujoco
import numpy as np
import pytest
import torch

from iekf_jax import IEKFEstimator
from iekf_jax.iekf_estimator import DEFAULT_MODEL_PATH
from iekf_jax.learning.contact.contact_tcn import ContactTCNConfig, init_params, save_contact_tcn
from iekf_jax.types import ERROR_DIM, N_CONTACT_CANDIDATES, N_CONTACTS, VEL


jax.config.update("jax_enable_x64", True)

STANCE_QPOS = np.array([0.0, 0.8, -1.6] * 4)


def _inputs(num_robots: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    imu = np.tile([0.01, -0.02, 0.03, 0.1, 0.0, 9.81], (num_robots, 1)) + 0.01 * rng.standard_normal((num_robots, 6))
    joint_positions = STANCE_QPOS + 0.05 * rng.standard_normal((num_robots, 12))
    contacts = rng.random((num_robots, N_CONTACTS)) > 0.3
    joint_velocities = rng.standard_normal((num_robots, 12))
    return imu, joint_positions, contacts, joint_velocities


def _coco_checkpoint(tmp_path) -> str:
    config = ContactTCNConfig(channels=8, kernel_size=2, dilations=(1, 2))
    path = tmp_path / "contact_tcn.npz"
    save_contact_tcn(path, init_params(jax.random.PRNGKey(0), config), config, {"step_dt": 0.01})
    return str(path)


def test_momentum_based_residuals_mode_is_default_and_returns_batched_state() -> None:
    estimator = IEKFEstimator(num_robots=2)
    imu, joint_positions, _, joint_velocities = _inputs(2)
    estimator.step(imu, joint_positions, np.zeros((2, N_CONTACTS), dtype=bool), 0.01, joint_velocities=joint_velocities)

    state = estimator.state_dict()
    assert estimator.contact_mode == "momentum_based_residuals"
    assert estimator.last_contact_velocity_covariance is None
    assert estimator.last_contact_positions.shape == (2, N_CONTACT_CANDIDATES, 3)
    assert state["position"].shape == (2, 3)
    assert state["covariance"].shape == (2, ERROR_DIM, ERROR_DIM)
    assert not state["contact_active"].any()


def test_batched_update_matches_independent_single_robots() -> None:
    imu, joint_positions, contacts, joint_velocities = _inputs(3)
    batch = IEKFEstimator(num_robots=3)
    singles = [IEKFEstimator(num_robots=1) for _ in range(3)]
    for _ in range(4):
        batch.step(imu, joint_positions, contacts, 0.002, joint_velocities=joint_velocities)
        for index, single in enumerate(singles):
            single.step(imu[index], joint_positions[index], contacts[index], 0.002, joint_velocities=joint_velocities[index])

    batch_state = batch.state_dict()
    for index, single in enumerate(singles):
        single_state = single.state_dict()
        for name, value in batch_state.items():
            np.testing.assert_allclose(value[index], single_state[name][0], atol=1e-10)


def test_reset_only_changes_selected_robots() -> None:
    estimator = IEKFEstimator(num_robots=3)
    imu, joint_positions, contacts, joint_velocities = _inputs(3)
    for _ in range(3):
        estimator.step(imu, joint_positions, contacts, 0.01, joint_velocities=joint_velocities)
    before = estimator.state_dict()

    estimator.reset([1], position=[[1.0, 2.0, 3.0]], linear_velocity=[[0.5, 0.0, 0.0]])

    after = estimator.state_dict()
    np.testing.assert_allclose(after["position"][1], (1.0, 2.0, 3.0))
    np.testing.assert_allclose(after["linear_velocity"][1], (0.5, 0.0, 0.0))
    assert not after["contact_active"][1].any()
    for robot in (0, 2):
        for name, value in before.items():
            np.testing.assert_array_equal(after[name][robot], value[robot])


def test_accepts_torch_inputs() -> None:
    imu, joint_positions, contacts, joint_velocities = _inputs(2)
    from_numpy = IEKFEstimator(num_robots=2)
    from_torch = IEKFEstimator(num_robots=2)
    from_numpy.step(imu, joint_positions, contacts, 0.01, joint_velocities=joint_velocities)
    from_torch.step(
        torch.as_tensor(imu),
        torch.as_tensor(joint_positions),
        torch.as_tensor(contacts),
        torch.tensor(0.01),
        joint_velocities=torch.as_tensor(joint_velocities),
    )
    np.testing.assert_allclose(from_torch.state_dict()["position"], from_numpy.state_dict()["position"])


def test_learned_contact_mode_uses_all_candidates(tmp_path) -> None:
    estimator = IEKFEstimator(
        num_robots=2,
        contact_mode="learned_contact",
        contact_covariance_model_path=_coco_checkpoint(tmp_path),
    )
    imu, joint_positions, _, _ = _inputs(2)
    for _ in range(2):
        estimator.step(
            imu,
            joint_positions,
            None,
            0.01,
            joint_velocities=np.zeros((2, 12)),
            joint_torques=np.zeros((2, 12)),
        )

    covariance = estimator.last_contact_velocity_covariance
    assert covariance.shape == (2, N_CONTACT_CANDIDATES, 3, 3)
    assert np.all(np.linalg.eigvalsh(covariance) > 0.0)
    state = estimator.state_dict()
    assert state["contact_candidate_active"].all()
    assert np.isfinite(state["covariance"]).all()


def test_learned_contact_mode_requires_checkpoint() -> None:
    with pytest.raises(ValueError, match="contact_covariance_model_path"):
        IEKFEstimator(num_robots=1, contact_mode="learned_contact")


def test_learned_contact_mode_requires_joint_velocities_and_torques(tmp_path) -> None:
    estimator = IEKFEstimator(
        num_robots=1,
        contact_mode="learned_contact",
        contact_covariance_model_path=_coco_checkpoint(tmp_path),
    )
    imu, joint_positions, _, _ = _inputs(1)
    with pytest.raises(ValueError, match="joint_velocities and joint_torques"):
        estimator.step(imu, joint_positions, None, 0.01)


def test_noise_and_initial_std_are_applied_and_survive_reset() -> None:
    estimator = IEKFEstimator(num_robots=2, noise_std={"gyro": 0.02}, initial_std={"velocity": 0.3})
    np.testing.assert_allclose(np.asarray(estimator.noise.gyro), np.eye(3) * 0.02**2)
    imu, joint_positions, contacts, joint_velocities = _inputs(2)
    estimator.step(imu, joint_positions, contacts, 0.01, joint_velocities=joint_velocities)
    estimator.reset([0])
    variance = np.diagonal(estimator.state_dict()["covariance"][0])
    np.testing.assert_allclose(variance[VEL], 0.3**2)


def test_deploy_config_iekf_settings_are_valid() -> None:
    # deploy/config.py is the single place where deploy and IsaacLab read the IEKF settings.
    from deploy import config

    assert config.iekf_contact_mode in ("learned_contact", "momentum_based_residuals")
    assert config.iekf_contact_covariance_model
    estimator = IEKFEstimator(num_robots=1, noise_std=config.iekf_noise_std, initial_std=config.iekf_initial_std)
    assert estimator.state_dict()["covariance"].shape == (1, ERROR_DIM, ERROR_DIM)


def test_unknown_contact_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="contact_mode"):
        IEKFEstimator(num_robots=1, contact_mode="binary")


def test_foot_radius_comes_from_the_model_and_needs_joint_velocities() -> None:
    # The Go2 feet are collision spheres of radius 2.2 cm centred on the foot bodies.
    estimator = IEKFEstimator(num_robots=1)
    assert estimator.foot_radius == pytest.approx(0.022)
    imu, joint_positions, contacts, _ = _inputs(1)
    with pytest.raises(ValueError, match="joint_velocities"):
        estimator.step(imu, joint_positions, contacts, 0.01)
    # foot_radius=0 disables the rolling compensation, and with it the need for joint velocities.
    IEKFEstimator(num_robots=1, foot_radius=0.0).step(imu, joint_positions, contacts, 0.01)


def test_foot_angular_velocities_match_mujoco() -> None:
    import mujoco

    estimator = IEKFEstimator(num_robots=1)
    model = mujoco.MjModel.from_xml_path(str(estimator.model_path))
    data = mujoco.MjData(model)
    _, joint_positions, _, joint_velocities = _inputs(1, seed=3)
    # Base fixed at the origin: the foot angular velocities are those due to the joints, in the base (= IMU) frame.
    data.qpos[3] = 1.0
    data.qpos[7:19] = joint_positions[0]
    data.qvel[6:18] = joint_velocities[0]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    mujoco.mj_comVel(model, data)
    expected = []
    for name in estimator.config.foot_names:
        velocity = np.zeros(6)
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
        expected.append(velocity[0:3])
    angular_velocities = estimator._foot_angular_velocities(joint_positions, joint_velocities)
    np.testing.assert_allclose(np.asarray(angular_velocities)[0], np.array(expected), atol=1e-9)


def _rotated_imu_model(tmp_path) -> str:
    # The Go2 model with the IMU site also rotated on the base, to cover a general mounting.
    site = '<site name="imu" pos="-0.02557 0 0.04232"/>'
    xml = DEFAULT_MODEL_PATH.read_text()
    assert site in xml
    (tmp_path / "go2.xml").write_text(xml.replace(site, site.replace("/>", ' quat="0.9 0.1 -0.2 0.3"/>')))
    (tmp_path / "assets").symlink_to(DEFAULT_MODEL_PATH.parent / "assets")
    return str(tmp_path / "go2.xml")


@pytest.mark.parametrize("rotated_imu", [False, True])
def test_base_state_matches_the_mujoco_base(tmp_path, rotated_imu) -> None:
    # A moving robot in MuJoCo; the filter holds the exact IMU state and reads the exact gyro.
    model_path = _rotated_imu_model(tmp_path) if rotated_imu else str(DEFAULT_MODEL_PATH)
    model = mujoco.MjModel.from_xml_path(model_path)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)
    data.qpos[0:3] = (1.0, -2.0, 0.3)
    data.qpos[3:7] = rng.standard_normal(4)
    mujoco.mju_normalize4(data.qpos[3:7])
    data.qpos[7:19] = STANCE_QPOS
    data.qvel[0:6] = rng.standard_normal(6)  # base linear velocity (world frame) and angular velocity (base frame)
    mujoco.mj_forward(model, data)
    site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    imu_velocity = np.zeros(6)  # [angular, linear], world frame
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_SITE, site, imu_velocity, 0)
    imu_quat = np.zeros(4)
    mujoco.mju_mat2Quat(imu_quat, data.site_xmat[site])
    gyro = data.site_xmat[site].reshape(3, 3).T @ imu_velocity[0:3]

    estimator = IEKFEstimator(num_robots=1, model_path=model_path)
    estimator.reset(position=[data.site_xpos[site]], orientation_wxyz=[imu_quat], linear_velocity=[imu_velocity[3:6]])
    state = {name: value[0] for name, value in estimator.base_state_dict(gyro).items()}

    np.testing.assert_allclose(state["position"], data.qpos[0:3], atol=1e-10)
    np.testing.assert_allclose(state["R"], data.xmat[base].reshape(3, 3), atol=1e-10)
    np.testing.assert_allclose(abs(np.dot(state["quat_wxyz"], data.qpos[3:7])), 1.0, atol=1e-10)
    np.testing.assert_allclose(state["linear_velocity"], data.qvel[0:3], atol=1e-10)
    np.testing.assert_allclose(state["angular_velocity"], data.qvel[3:6], atol=1e-10)


@pytest.mark.parametrize("rotated_imu", [False, True])
def test_reset_can_place_the_base_origin(tmp_path, rotated_imu) -> None:
    model_path = _rotated_imu_model(tmp_path) if rotated_imu else str(DEFAULT_MODEL_PATH)
    estimator = IEKFEstimator(num_robots=2, model_path=model_path)
    quats = np.array([[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, -0.2, 0.3]]) / np.linalg.norm([[1.0, 0, 0, 0], [0.9, 0.1, -0.2, 0.3]], axis=1, keepdims=True)
    base = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 0.3]])
    estimator.reset(orientation_wxyz=quats, base_position=base)
    np.testing.assert_allclose(estimator.base_state_dict(np.zeros((2, 3)))["position"], base, atol=1e-12)
    with pytest.raises(ValueError, match="base_position"):
        estimator.reset(position=base, base_position=base)
