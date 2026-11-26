"""Contact candidates chosen from simulated contacts, and an IEKF with any number of candidates."""

from __future__ import annotations

import sys

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest

from iekf_jax import IEKFEstimator, IEKFNoise, iekf_math
from iekf_jax.contact_candidates import (
    ContactCandidate,
    ContactObservations,
    default_extra_candidates,
    load_candidates,
    save_candidates,
    select_candidates,
)
from iekf_jax.iekf_estimator import DEFAULT_MODEL_PATH
from iekf_jax.learning.contact import train_contact_tcn
from iekf_jax.learning.contact.contact_tcn import ContactTCNConfig, init_params, load_contact_tcn, save_contact_tcn
from iekf_jax.learning.contact.select_contact_candidates import (
    foot_centres_on_parents,
    load_observations,
    save_observations,
    select_and_save,
)
from iekf_jax.mjx_kinematics import contact_candidate_positions_body_mjx, load_mjx_kinematics
from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES, IEKFConfig, N_CONTACTS, error_dim

from test_contact_tcn import STEP_DT, _standing_dataset  # rootdir-less pytest: the tests folder is on sys.path

jax.config.update("jax_enable_x64", True)

STANCE = np.array([0.1, 0.9, -1.7] * 4)
# Two extra candidates: the front-left knee and a point under the trunk.
EXTRA = (
    ContactCandidate(body="FL_calf", offset=(0.0, 0.0, -0.02), name="FL_knee"),
    ContactCandidate(body="base", offset=(0.0, 0.0, -0.05), name="belly"),
)


# Candidates and kinematics ------------------------------------------------------------------------------------------
def test_default_candidates_are_the_calf_midpoints() -> None:
    kinematics = load_mjx_kinematics(DEFAULT_MODEL_PATH, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES)
    candidates = np.asarray(
        contact_candidate_positions_body_mjx(kinematics.mjx_model, kinematics.mjx_data, kinematics.config, jnp.asarray(STANCE))
    )
    # The same joints in MuJoCo: the midpoint between each calf origin and its foot, in the IMU frame.
    model = kinematics.mujoco_model
    data = mujoco.MjData(model)
    data.qpos[7:19] = STANCE
    mujoco.mj_kinematics(model, data)
    imu = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "imu")
    to_imu = lambda x: data.site_xmat[imu].reshape(3, 3).T @ (x - data.site_xpos[imu])  # noqa: E731
    body = lambda name: data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)]  # noqa: E731
    for index, foot in enumerate(DEFAULT_FOOT_BODY_NAMES):
        calf = foot.replace("_foot", "_calf")
        np.testing.assert_allclose(candidates[index], to_imu(body(foot)), atol=1e-9)
        np.testing.assert_allclose(candidates[N_CONTACTS + index], to_imu(0.5 * (body(calf) + body(foot))), atol=1e-9)
    assert [c.body for c in default_extra_candidates(model, DEFAULT_FOOT_BODY_NAMES)] == [
        "FL_calf", "FR_calf", "RL_calf", "RR_calf"
    ]


def test_extra_candidates_are_points_fixed_on_their_bodies(tmp_path) -> None:
    kinematics = load_mjx_kinematics(DEFAULT_MODEL_PATH, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, extra_candidates=EXTRA)
    assert kinematics.config.n_candidates == 6
    function = jax.jit(partial_positions(kinematics))
    candidates = np.asarray(function(jnp.asarray(STANCE)))
    assert candidates.shape == (6, 3)
    # The belly point does not move with the joints; the knee point moves with the front-left leg only.
    moved = np.asarray(function(jnp.asarray(STANCE + np.r_[0.3, 0.2, 0.1, np.zeros(9)])))
    np.testing.assert_allclose(moved[5], candidates[5])
    assert not np.allclose(moved[4], candidates[4])
    np.testing.assert_allclose(moved[1:4], candidates[1:4])

    save_candidates(tmp_path / "c.json", EXTRA, {"note": "test"})
    assert load_candidates(tmp_path / "c.json") == EXTRA


def partial_positions(kinematics):
    return lambda q: contact_candidate_positions_body_mjx(kinematics.mjx_model, kinematics.mjx_data, kinematics.config, q)


# Selection ----------------------------------------------------------------------------------------------------------
def _observations(seed: int = 0) -> ContactObservations:
    """Contacts of 100 env-seconds: the feet often, the knee of FL 20% of the time around one point, the belly 5% of
    the time, a rare touch of the RR thigh, and FL calf contacts right at the foot."""
    rng = np.random.default_rng(seed)
    dt = 0.02
    groups = [
        ("FL_foot", (0.0, 0.0, 0.0), 0.6),
        ("FL_calf", (0.0, 0.0, -0.02), 0.2),
        ("base", (0.05, 0.0, -0.06), 0.05),
        ("RR_thigh", (0.0, 0.0, -0.1), 0.0005),
        ("FL_calf", (-0.002, 0.0, -0.21), 0.3),
    ]
    bodies, points = [], []
    for body, centre, probability in groups:
        count = int(round(probability * 100.0 / dt))
        bodies += [body] * count
        points.append(np.asarray(centre) + 0.005 * rng.normal(size=(count, 3)))
    return ContactObservations(np.asarray(bodies), np.concatenate(points), np.full(len(bodies), dt), total_time=100.0)


def test_selection_keeps_the_most_frequent_points_away_from_the_feet() -> None:
    feet_on_calves = {"FL_calf": [(-0.002, 0.0, -0.213)]}
    candidates = select_candidates(
        _observations(), max_candidates=8, excluded_bodies=DEFAULT_FOOT_BODY_NAMES, excluded_points=feet_on_calves
    )
    # The feet and the calf contacts at the foot are left out, the rare thigh touch is below min_probability.
    assert [c.body for c in candidates] == ["FL_calf", "base"]
    knee, belly = candidates
    np.testing.assert_allclose(knee.offset, (0.0, 0.0, -0.02), atol=2e-3)
    np.testing.assert_allclose(belly.offset, (0.05, 0.0, -0.06), atol=3e-3)
    assert knee.info["contact_probability"] == pytest.approx(0.2, rel=0.02)
    assert belly.info["contact_probability"] == pytest.approx(0.05, rel=0.05)

    # At most one candidate: the most frequent.
    (only,) = select_candidates(_observations(), 1, excluded_bodies=DEFAULT_FOOT_BODY_NAMES, excluded_points=feet_on_calves)
    assert only.body == "FL_calf" and only.offset == knee.offset
    # A lower threshold keeps the thigh too.
    assert len(select_candidates(_observations(), 8, min_probability=1e-4, excluded_bodies=DEFAULT_FOOT_BODY_NAMES,
                                 excluded_points=feet_on_calves)) == 3


def test_selection_spreads_the_candidates_of_a_body() -> None:
    # Contacts uniformly along a 30 cm line under the trunk: candidates at least min_distance apart.
    rng = np.random.default_rng(0)
    points = np.stack((rng.uniform(-0.15, 0.15, 20000), np.zeros(20000), np.full(20000, -0.06)), axis=1)
    observations = ContactObservations(np.full(20000, "base"), points, np.full(20000, 0.01), total_time=200.0)
    candidates = select_candidates(observations, 10, min_distance=0.05)
    xs = np.sort([c.offset[0] for c in candidates])
    assert 5 <= len(candidates) <= 7
    assert np.all(np.diff(xs) >= 0.05 - 1e-9)


def test_select_and_save_round_trip(tmp_path) -> None:
    observations = _observations()
    save_observations(tmp_path / "points.npz", observations, {"task": "test"})
    loaded, metadata = load_observations(tmp_path / "points.npz")
    assert metadata["task"] == "test" and loaded.total_time == observations.total_time
    # The foot centres of the Go2 are on the calves, 21 cm below the knee.
    assert set(foot_centres_on_parents(DEFAULT_MODEL_PATH)) == {"FL_calf", "FR_calf", "RL_calf", "RR_calf"}
    candidates = select_and_save(loaded, tmp_path / "candidates.json", DEFAULT_MODEL_PATH, max_candidates=4)
    assert load_candidates(tmp_path / "candidates.json") == candidates
    assert [c.body for c in candidates] == ["FL_calf", "base"]

    unknown = ContactObservations(np.asarray(["wing"]), np.zeros((1, 3)), np.ones(1), 1.0)
    with pytest.raises(ValueError, match="wing"):
        select_and_save(unknown, tmp_path / "x.json", DEFAULT_MODEL_PATH)


# IEKF with n candidates ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("n_candidates", [4, 6, 11])
def test_iekf_runs_with_any_number_of_candidates(n_candidates) -> None:
    noise = IEKFNoise.default(jnp.float64)
    gravity = IEKFConfig(dtype=jnp.float64).gravity_array()
    rng = np.random.default_rng(0)
    p_bf = jnp.asarray(rng.normal(size=(n_candidates, 3)) * 0.2)
    covariance = jnp.broadcast_to(jnp.eye(3) * 1e-3, (n_candidates, 3, 3))
    state = iekf_math.init_state(n_candidates=n_candidates, initial_std={"gyro_bias": 0.01})
    size = error_dim(n_candidates)
    assert state.P.shape == (size, size) and state.contacts.shape == (n_candidates, 3)
    step = jax.jit(lambda s: iekf_math.step(
        s, jnp.asarray((0.0, 0.0, 0.0, 0.0, 0.0, 9.81)), p_bf, jnp.ones(n_candidates, bool), 0.0025, noise, gravity,
        None, covariance))
    for _ in range(5):
        state = step(state)
    assert state.P.shape == (size, size)
    assert np.isfinite(np.asarray(state.P)).all() and np.all(np.linalg.eigvalsh(np.asarray(state.P)) > -1e-9)
    # The bias block is where the layout puts it for n candidates.
    assert np.asarray(state.P)[size - 6, size - 6] < 0.01**2 + 1e-6
    # The feet alone with binary contacts (momentum_based_residuals): four flags, n slots.
    state = iekf_math.step(iekf_math.init_state(n_candidates=n_candidates), jnp.zeros(6), p_bf[:4], jnp.ones(4, bool),
                           0.0025, noise, gravity)
    assert bool(state.contact_active[:4].all()) and not bool(state.contact_active[4:].any())


def _checkpoint(tmp_path, extra, n_candidates) -> str:
    config = ContactTCNConfig(channels=8, kernel_size=2, dilations=(1, 2), n_candidates=n_candidates)
    path = tmp_path / f"coco_{n_candidates}.npz"
    save_contact_tcn(path, init_params(jax.random.PRNGKey(0), config), config, {"step_dt": STEP_DT}, contact_candidates=extra)
    return str(path)


def test_estimator_uses_the_candidates_of_the_checkpoint(tmp_path) -> None:
    estimator = IEKFEstimator(
        num_robots=2, contact_mode="learned_contact", contact_covariance_model_path=_checkpoint(tmp_path, EXTRA, 6)
    )
    assert estimator.n_candidates == 6
    for _ in range(3):
        estimator.step(np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], (2, 1)), np.tile(STANCE, (2, 1)), None, STEP_DT,
                       joint_velocities=np.zeros((2, 12)), joint_torques=np.zeros((2, 12)))
    state = estimator.state_dict()
    assert state["contact_candidates"].shape == (2, 6, 3) and state["covariance"].shape == (2, error_dim(6), error_dim(6))
    assert estimator.last_contact_velocity_covariance.shape == (2, 6, 3, 3)
    # The positions are those of the candidates of the checkpoint.
    kinematics = load_mjx_kinematics(DEFAULT_MODEL_PATH, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, extra_candidates=EXTRA)
    np.testing.assert_allclose(estimator.last_contact_positions[0], partial_positions(kinematics)(jnp.asarray(STANCE)))
    # The momentum_based_residuals IEKF keeps its feet (and the inactive default slots).
    assert IEKFEstimator(num_robots=1).n_candidates == 8

    with pytest.raises(ValueError, match="extra contact candidates"):
        _checkpoint(tmp_path, EXTRA, 8)
    with pytest.raises(ValueError, match="needs its contact_candidates"):
        _checkpoint(tmp_path, None, 6)


def test_trainer_with_contact_candidates_saves_them_for_the_estimator(tmp_path, monkeypatch) -> None:
    _standing_dataset(tmp_path / "data.pt")
    save_candidates(tmp_path / "candidates.json", EXTRA)
    architecture = ["--window", "8", "--channels", "8", "--kernel_size", "2", "--dilations", "1,2", "--val_fraction", "0.25"]
    monkeypatch.setattr(sys, "argv", [
        "train_contact_tcn", "--dataset", str(tmp_path / "data.pt"), "--epochs", "1", *architecture, "--noise",
        "--contact_candidates", str(tmp_path / "candidates.json"), "--output", str(tmp_path / "coco.npz"),
    ])
    train_contact_tcn.main()
    _, config, metadata = load_contact_tcn(tmp_path / "coco.npz")
    assert config.n_candidates == 6 and len(metadata["contact_candidates"]) == 2

    # Fine-tuning keeps the candidates of the checkpoint; other candidates are refused.
    monkeypatch.setattr(sys, "argv", [
        "train_contact_tcn", "--dataset", str(tmp_path / "data.pt"), "--epochs", "1", *architecture,
        "--init_from", str(tmp_path / "coco.npz"), "--output", str(tmp_path / "fine_tuned.npz"),
    ])
    train_contact_tcn.main()
    assert load_contact_tcn(tmp_path / "fine_tuned.npz")[1].n_candidates == 6
    save_candidates(tmp_path / "other.json", EXTRA[:1])
    monkeypatch.setattr(sys, "argv", [
        "train_contact_tcn", "--dataset", str(tmp_path / "data.pt"), "--epochs", "1", *architecture,
        "--init_from", str(tmp_path / "coco.npz"), "--contact_candidates", str(tmp_path / "other.json"),
    ])
    with pytest.raises(ValueError, match="differ"):
        train_contact_tcn.main()

    estimator = IEKFEstimator(
        num_robots=1, contact_mode="learned_contact", contact_covariance_model_path=tmp_path / "fine_tuned.npz"
    )
    estimator.step([0.0, 0.0, 0.0, 0.0, 0.0, 9.81], STANCE, None, STEP_DT, joint_velocities=np.zeros(12), joint_torques=np.zeros(12))
    assert estimator.last_contact_velocity_covariance.shape == (1, 6, 3, 3)
    assert np.isfinite(estimator.state_dict()["linear_velocity"]).all()
