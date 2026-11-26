from __future__ import annotations

import json
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from iekf_jax import IEKFEstimator
from iekf_jax.iekf_estimator import DEFAULT_MODEL_PATH
from iekf_jax.learning.contact import train_contact_tcn
from iekf_jax.learning.contact.contact_tcn import (
    STEP_FEATURE_DIM,
    ContactTCNConfig,
    contact_covariance,
    contact_module_step,
    init_contact_history,
    init_params,
    load_contact_tcn,
    save_contact_tcn,
)
from iekf_jax.types import N_CONTACT_CANDIDATES, N_CONTACTS


jax.config.update("jax_enable_x64", True)

STEP_DT = 0.02
CONFIG = ContactTCNConfig(channels=8, kernel_size=2, dilations=(1, 2))
# Contact candidates of a standing Go2 in the IMU frame: four feet, then four calf midpoints.
STANDING_CANDIDATES = np.array(
    [[0.19, 0.13, -0.30], [0.19, -0.13, -0.30], [-0.19, 0.13, -0.30], [-0.19, -0.13, -0.30]]
    + [[0.12, 0.14, -0.22], [0.12, -0.14, -0.22], [-0.25, 0.14, -0.22], [-0.25, -0.14, -0.22]]
)


def _params(seed: int = 0) -> dict:
    """Random weights with a random input normalization, so every part of the network is exercised."""
    params = init_params(jax.random.PRNGKey(seed), CONFIG)
    keys = jax.random.split(jax.random.PRNGKey(seed + 1))
    params["normalization"] = {
        "mean": jax.random.normal(keys[0], (STEP_FEATURE_DIM,)),
        "std": jax.random.uniform(keys[1], (STEP_FEATURE_DIM,), minval=0.5, maxval=2.0),
    }
    return params


def _readings(seed: int) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {
        "imu": rng.normal(size=6),
        "joint_positions": rng.normal(size=12),
        "joint_velocities": rng.normal(size=12),
        "joint_torques": rng.normal(size=12),
        "candidate_positions": rng.normal(size=(N_CONTACT_CANDIDATES, 3)),
    }


def _standing_dataset(path, num_steps: int = 24, num_envs: int = 4) -> None:
    """A collect_dataset.py --collect_contact dataset of a robot standing still, with noisy sensors."""
    rng = np.random.default_rng(0)
    rows = num_steps * num_envs

    def tensor(value: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(value, dtype=torch.float32)

    dones = np.zeros((num_steps, num_envs), dtype=bool)
    dones[num_steps // 2, 0] = True
    candidates = STANDING_CANDIDATES + 1e-3 * rng.normal(size=(rows, N_CONTACT_CANDIDATES, 3))
    torch.save(
        {
            "env_ids": torch.arange(num_envs).repeat(num_steps),
            "timesteps": torch.arange(num_steps).repeat_interleave(num_envs),
            "dones": torch.as_tensor(dones.reshape(-1)),
            "imu": {
                # Gyro readings exactly zero half of the time: zero rotations must keep the gradients finite.
                "gyro": tensor(0.01 * rng.normal(size=(rows, 3)) * (rng.random((rows, 1)) > 0.5)),
                "accel": tensor(np.array([0.0, 0.0, 9.81]) + 0.05 * rng.normal(size=(rows, 3))),
                "projected_gravity": tensor(np.tile([0.0, 0.0, -1.0], (rows, 1))),
            },
            "joint_state": {"position": tensor(rng.normal(size=(rows, 12))), "velocity": tensor(rng.normal(size=(rows, 12)))},
            "contact": {
                "flags_raw": torch.ones(rows, N_CONTACTS, dtype=torch.bool),
                "flags": torch.ones(rows, N_CONTACTS, dtype=torch.bool),
                "candidate_positions": tensor(candidates),
                "joint_torque": tensor(rng.normal(size=(rows, 12))),
            },
            "gt_contacts": torch.ones(rows, N_CONTACT_CANDIDATES, dtype=torch.bool),
            "gt_state": {
                "position": torch.zeros(rows, 3),
                "quat_wxyz": tensor(np.tile([1.0, 0.0, 0.0, 0.0], (rows, 1))),
                "linear_velocity": torch.zeros(rows, 3),
            },
            "metadata": {"num_envs": num_envs, "step_dt": STEP_DT},
        },
        path,
    )


def test_covariance_is_symmetric_positive_definite_and_depends_only_on_the_receptive_field() -> None:
    params = _params()
    window = jax.random.normal(jax.random.PRNGKey(2), (CONFIG.receptive_field + 5, STEP_FEATURE_DIM))
    covariance = contact_covariance(params, CONFIG, window)
    assert covariance.shape == (N_CONTACT_CANDIDATES, 3, 3)
    assert jnp.allclose(covariance, jnp.swapaxes(covariance, -1, -2))
    assert jnp.all(jnp.linalg.eigvalsh(covariance) > 0.0)

    # Only the last receptive_field steps matter: older ones can change, newer ones cannot.
    assert jnp.allclose(contact_covariance(params, CONFIG, window[-CONFIG.receptive_field :]), covariance)
    assert jnp.allclose(contact_covariance(params, CONFIG, window.at[0].add(1.0)), covariance)
    assert not jnp.allclose(contact_covariance(params, CONFIG, window.at[-1].add(1.0)), covariance)


def test_untrained_network_predicts_the_initial_std() -> None:
    params = init_params(jax.random.PRNGKey(0), CONFIG)
    window = jnp.zeros((CONFIG.receptive_field, STEP_FEATURE_DIM))
    variances = jnp.diagonal(contact_covariance(params, CONFIG, window), axis1=-2, axis2=-1)
    assert jnp.allclose(jnp.sqrt(variances), CONFIG.initial_std, rtol=0.05)


def _history_steps(dts: list[float]) -> list[bool]:
    """Whether each call of contact_module_step with the given time steps advanced the history."""
    params = _params()
    step = jax.jit(lambda history, readings, dt: contact_module_step(params, CONFIG, STEP_DT, history, **readings, dt=dt))
    history = init_contact_history(CONFIG)
    advanced = []
    for seed, dt in enumerate(dts):
        new_history, _ = step(history, _readings(seed), dt)
        advanced.append(not bool(jnp.allclose(new_history.window, history.window)))
        history = new_history
    return advanced


def test_history_advances_at_every_call_at_the_training_rate_despite_jitter() -> None:
    jitter = [1.0, 0.8, 1.2, 0.7, 1.3, 0.9, 1.1, 0.75]
    assert all(_history_steps([STEP_DT * factor for factor in jitter]))


def test_history_advances_once_per_training_step_when_called_faster() -> None:
    # Four calls per training step: after the first half step, one history step every four calls.
    advanced = _history_steps([STEP_DT / 4] * 20)
    assert [index for index, value in enumerate(advanced) if value] == [0, 2, 6, 10, 14, 18]


def test_gradient_flows_through_the_iekf_to_the_network(tmp_path) -> None:
    _standing_dataset(tmp_path / "data.pt")
    model_path = str(DEFAULT_MODEL_PATH)
    train, _, step_dt = train_contact_tcn._load_dataset(
        str(tmp_path / "data.pt"), 0.25, np.random.default_rng(0), model_path
    )
    replay = train_contact_tcn.Replay(CONFIG, step_dt, model_path)
    params = init_params(jax.random.PRNGKey(0), CONFIG)
    sequences = jax.tree_util.tree_map(jnp.asarray, train)
    carry = jax.vmap(lambda _: replay.initial_carry())(jnp.arange(sequences.imu.shape[1]))

    def loss(network):
        errors = replay.rollout({"network": network, "normalization": params["normalization"]}, carry, sequences)[1]
        return jnp.mean(errors)

    grads = jax.grad(loss)(params["network"])
    leaves = jax.tree_util.tree_leaves(grads)
    assert all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in leaves)
    assert any(bool(jnp.any(leaf != 0.0)) for leaf in leaves)


def test_checkpoint_round_trip_and_type_check(tmp_path) -> None:
    params = _params()
    save_contact_tcn(tmp_path / "tcn.npz", params, CONFIG, {"step_dt": STEP_DT})
    loaded, config, metadata = load_contact_tcn(tmp_path / "tcn.npz")
    assert config == CONFIG and metadata["step_dt"] == STEP_DT
    window = jax.random.normal(jax.random.PRNGKey(3), (CONFIG.receptive_field, STEP_FEATURE_DIM))
    assert jnp.allclose(contact_covariance(loaded, config, window), contact_covariance(params, CONFIG, window))

    np.savez(tmp_path / "other.npz", __metadata__=np.asarray('{"model_type": "ContactVelocityCovarianceNet"}'))
    with pytest.raises(ValueError, match="ContactTCN"):
        load_contact_tcn(tmp_path / "other.npz")


def test_trainer_writes_a_checkpoint_the_iekf_runs(tmp_path, monkeypatch) -> None:
    _standing_dataset(tmp_path / "data.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_contact_tcn",
            "--dataset", str(tmp_path / "data.pt"),
            "--epochs", "2",
            "--window", "8",
            "--channels", "8",
            "--kernel_size", "2",
            "--dilations", "1,2",
            "--val_fraction", "0.25",
        ],
    )
    train_contact_tcn.main()

    _, _, metadata = load_contact_tcn(tmp_path / "contact_tcn.npz")
    assert metadata["step_dt"] == STEP_DT
    assert np.isfinite(metadata["val_velocity_rmse"])

    estimator = IEKFEstimator(
        num_robots=2, contact_mode="learned_contact", contact_covariance_model_path=tmp_path / "contact_tcn.npz"
    )
    for _ in range(3):
        estimator.step(
            np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], (2, 1)),
            np.tile([0.0, 0.8, -1.6], (2, 4)),
            None,
            STEP_DT,
            joint_velocities=np.zeros((2, 12)),
            joint_torques=np.zeros((2, 12)),
        )
    assert np.all(np.linalg.eigvalsh(estimator.last_contact_velocity_covariance) > 0.0)
    assert np.isfinite(estimator.state_dict()["linear_velocity"]).all()


GRAVITY_CONFIG = ContactTCNConfig(channels=8, kernel_size=2, dilations=(1, 2), imu_inputs=("gyro", "projected_gravity"))


def test_imu_inputs_select_the_features() -> None:
    # gyro + projected gravity: the accel does not reach the network, the gravity direction does.
    params = init_params(jax.random.PRNGKey(0), GRAVITY_CONFIG)
    params["network"]["output"]["w"] = params["network"]["output"]["w"] * 100.0
    readings = {**_readings(0), "projected_gravity": np.array([0.0, 0.0, -1.0])}

    def covariance(**changes):
        history = init_contact_history(GRAVITY_CONFIG)
        return contact_module_step(params, GRAVITY_CONFIG, STEP_DT, history, **{**readings, **changes}, dt=STEP_DT)[1]

    reference = covariance()
    accel_changed = readings["imu"].copy()
    accel_changed[3:6] += 5.0
    assert jnp.allclose(covariance(imu=accel_changed), reference)
    assert not jnp.allclose(covariance(projected_gravity=np.array([0.0, 0.6, -0.8])), reference)
    with pytest.raises(ValueError, match="projected gravity"):
        contact_module_step(params, GRAVITY_CONFIG, STEP_DT, init_contact_history(GRAVITY_CONFIG), **_readings(0), dt=STEP_DT)
    with pytest.raises(ValueError, match="imu_inputs"):
        ContactTCNConfig(imu_inputs=("gyro", "magnetometer"))


def test_checkpoints_keep_their_imu_inputs_and_old_ones_default_to_gyro_accel(tmp_path) -> None:
    save_contact_tcn(tmp_path / "gravity.npz", init_params(jax.random.PRNGKey(0), GRAVITY_CONFIG), GRAVITY_CONFIG, {})
    assert load_contact_tcn(tmp_path / "gravity.npz")[1] == GRAVITY_CONFIG
    # A checkpoint written before imu_inputs existed.
    save_contact_tcn(tmp_path / "old.npz", _params(), CONFIG, {})
    with np.load(tmp_path / "old.npz") as file:
        arrays = dict(file)
    header = json.loads(str(arrays["__metadata__"]))
    del header["config"]["imu_inputs"]
    arrays["__metadata__"] = np.asarray(json.dumps(header))
    np.savez(tmp_path / "old.npz", **arrays)
    assert load_contact_tcn(tmp_path / "old.npz")[1].imu_inputs == ("gyro", "accel")


def test_trainer_with_projected_gravity_and_the_iekf_needs_the_imu_orientation(tmp_path, monkeypatch) -> None:
    _standing_dataset(tmp_path / "data.pt")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_contact_tcn",
            "--dataset", str(tmp_path / "data.pt"),
            "--epochs", "1",
            "--window", "8",
            "--channels", "8",
            "--kernel_size", "2",
            "--dilations", "1,2",
            "--val_fraction", "0.25",
            "--imu_inputs", "gyro,projected_gravity",
        ],
    )
    train_contact_tcn.main()
    assert load_contact_tcn(tmp_path / "contact_tcn.npz")[1].imu_inputs == ("gyro", "projected_gravity")

    estimator = IEKFEstimator(
        num_robots=2, contact_mode="learned_contact", contact_covariance_model_path=tmp_path / "contact_tcn.npz"
    )
    inputs = (np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], (2, 1)), np.tile([0.0, 0.8, -1.6], (2, 4)), None, STEP_DT)
    joints = {"joint_velocities": np.zeros((2, 12)), "joint_torques": np.zeros((2, 12))}
    with pytest.raises(ValueError, match="imu_orientation_wxyz"):
        estimator.step(*inputs, **joints)
    estimator.step(*inputs, **joints, imu_orientation_wxyz=np.tile([1.0, 0.0, 0.0, 0.0], (2, 1)))
    assert np.all(np.linalg.eigvalsh(estimator.last_contact_velocity_covariance) > 0.0)


def test_old_checkpoints_load_without_contact_velocities_only(tmp_path) -> None:
    # Checkpoints written before the contact velocities were removed carry predict_velocity in their config.
    save_contact_tcn(tmp_path / "old.npz", _params(), CONFIG, {})
    with np.load(tmp_path / "old.npz") as file:
        arrays = dict(file)
    header = json.loads(str(arrays["__metadata__"]))
    for value, name in ((False, "coco.npz"), (True, "velocity.npz")):
        header["config"]["predict_velocity"] = value
        arrays["__metadata__"] = np.asarray(json.dumps(header))
        np.savez(tmp_path / name, **arrays)
    assert load_contact_tcn(tmp_path / "coco.npz")[1] == CONFIG
    with pytest.raises(ValueError, match="predict_velocity"):
        load_contact_tcn(tmp_path / "velocity.npz")


def test_trainer_fine_tunes_a_checkpoint(tmp_path, monkeypatch) -> None:
    _standing_dataset(tmp_path / "data.pt")
    architecture = ["--window", "8", "--channels", "8", "--kernel_size", "2", "--dilations", "1,2", "--val_fraction", "0.25"]
    monkeypatch.setattr(sys, "argv", ["train_contact_tcn", "--dataset", str(tmp_path / "data.pt"), "--epochs", "1", *architecture])
    train_contact_tcn.main()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_contact_tcn", "--dataset", str(tmp_path / "data.pt"), "--epochs", "2", "--window", "8",
            "--val_fraction", "0.25", "--save_last", "--init_from", str(tmp_path / "contact_tcn.npz"),
            "--output", str(tmp_path / "fine_tuned.npz"),
        ],
    )
    train_contact_tcn.main()

    _, config, metadata = load_contact_tcn(tmp_path / "fine_tuned.npz")
    assert config == CONFIG
    assert metadata["epoch"] == 2 and metadata["init_from"] == str(tmp_path / "contact_tcn.npz")
    assert np.isfinite(metadata["val_velocity_rmse"]) and np.isfinite(metadata["init_val_velocity_rmse"])


def test_mask_before_reset_zeroes_the_last_steps_of_every_episode_only() -> None:
    dones = np.zeros((10, 2), dtype=bool)
    dones[[2, 7], 0] = True  # env 0: episodes of 3 and 5 steps, then an open one
    dones[5, 1] = True
    weight = train_contact_tcn._weights_before_reset(dones, window=4)
    # The first episode (3 steps) is all masked; the second only its last 4 steps; the open one not at all.
    np.testing.assert_array_equal(weight[:, 0], [0, 0, 0, 1, 0, 0, 0, 0, 1, 1])
    np.testing.assert_array_equal(weight[:, 1], [1, 1, 0, 0, 0, 0, 1, 1, 1, 1])
