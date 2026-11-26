from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from iekf_jax import IEKFConfig, IEKFNoise, iekf_math
import iekf_jax.mjx_kinematics as mjx_kinematics
from iekf_jax.types import BA, ERROR_DIM, N_CONTACTS, N_CONTACT_CANDIDATES, POS, ROT, VEL


jax.config.update("jax_enable_x64", True)


class _FakeMJXData:
    def __init__(self, *, qpos, xpos, xmat, site_xpos, site_xmat) -> None:
        self.qpos = qpos
        self.xpos = xpos
        self.xmat = xmat
        self.site_xpos = site_xpos
        self.site_xmat = site_xmat

    def replace(self, **kwargs):
        return _FakeMJXData(
            qpos=kwargs.get("qpos", self.qpos),
            xpos=self.xpos,
            xmat=self.xmat,
            site_xpos=self.site_xpos,
            site_xmat=self.site_xmat,
        )


NOISE = IEKFNoise.default(jnp.float64)
GRAVITY = IEKFConfig(dtype=jnp.float64).gravity_array()


def _inputs() -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    imu = jnp.asarray((0.0, 0.0, 0.0, 0.0, 0.0, 9.81), dtype=jnp.float64)
    p_bf = jnp.asarray(
        (
            (0.2, 0.1, -0.3),
            (0.2, -0.1, -0.3),
            (-0.2, 0.1, -0.3),
            (-0.2, -0.1, -0.3),
        ),
        dtype=jnp.float64,
    )
    kin_cov = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64) * 1e-4, (N_CONTACTS, 3, 3))
    return imu, p_bf, kin_cov


def _assert_state_shapes(state) -> None:
    assert state.R.shape == (3, 3)
    assert state.v.shape == (3,)
    assert state.p.shape == (3,)
    assert state.contacts.shape == (N_CONTACT_CANDIDATES, 3)
    assert state.bg.shape == (3,)
    assert state.ba.shape == (3,)
    assert state.P.shape == (ERROR_DIM, ERROR_DIM)
    assert state.contact_active.shape == (N_CONTACT_CANDIDATES,)


def test_init_state_shapes() -> None:
    state = iekf_math.init_state()
    _assert_state_shapes(state)


def test_mjx_contact_candidates_are_feet_then_calf_midpoints(monkeypatch) -> None:
    feet = np.asarray(((1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0), (4.0, 0.0, 0.0)))
    knees = np.asarray(((1.0, 0.0, 2.0), (2.0, 0.0, 2.0), (3.0, 0.0, 2.0), (4.0, 0.0, 2.0)))
    data = _FakeMJXData(
        qpos=jnp.zeros(0),
        xpos=jnp.asarray(np.concatenate((feet, knees), axis=0)),
        # The calves are rotated by 90 deg about x (their y axis points up), so the offsets must be rotated.
        xmat=jnp.concatenate(
            (jnp.broadcast_to(jnp.eye(3), (4, 3, 3)), jnp.broadcast_to(jnp.asarray([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]]), (4, 3, 3)))
        ),
        site_xpos=jnp.zeros((1, 3)),
        site_xmat=jnp.eye(3).reshape(1, 3, 3),
    )
    # Each midpoint is a point fixed on its calf: half of the knee-foot segment, (0, 0, -1) in the world, is
    # (0, -1, 0) in the calf frame.
    config = IEKFConfig(
        foot_body_ids=(0, 1, 2, 3),
        extra_candidate_body_ids=(4, 5, 6, 7),
        extra_candidate_offsets=(0.0, -1.0, 0.0) * 4,
        imu_site_id=0,
        qpos_template=(),
        joint_qpos_indices=(),
        dtype=jnp.float64,
    )
    monkeypatch.setattr(mjx_kinematics, "_run_public_mjx_kinematics", lambda *_args: data)

    candidates = mjx_kinematics.contact_candidate_positions_body_mjx(None, data, config, jnp.zeros(0))

    assert candidates.shape == (N_CONTACT_CANDIDATES, 3)
    assert jnp.allclose(candidates[:N_CONTACTS], feet)
    assert jnp.allclose(candidates[N_CONTACTS:], 0.5 * (feet + knees))


def test_init_state_arguments() -> None:
    position = jnp.asarray((1.0, 2.0, 3.0), dtype=jnp.float64)
    linear_velocity = jnp.asarray((0.1, 0.2, 0.3), dtype=jnp.float64)
    state = iekf_math.init_state(
        position=position,
        orientation_wxyz=jnp.asarray((1.0, 0.0, 0.0, 0.0), dtype=jnp.float64),
        linear_velocity=linear_velocity,
        gyro_bias=jnp.ones(3, dtype=jnp.float64) * 0.01,
        accel_bias=jnp.ones(3, dtype=jnp.float64) * 0.02,
        contacts_world=jnp.ones((N_CONTACTS, 3), dtype=jnp.float64),
        contact_active=jnp.asarray((True, False, True, False)),
    )
    _assert_state_shapes(state)
    assert jnp.allclose(state.p, position)
    assert jnp.allclose(state.v, linear_velocity)
    assert jnp.allclose(state.R, jnp.eye(3, dtype=jnp.float64))
    assert state.contact_active.dtype == jnp.bool_


def test_init_state_initial_std_sets_covariance_blocks() -> None:
    state = iekf_math.init_state(initial_std={"orientation": 0.1, "position": [0.01, 0.02, 0.03], "accel_bias": 0.2})
    variance = jnp.diagonal(state.P)
    assert jnp.allclose(variance[ROT], 0.1**2)
    assert jnp.allclose(variance[POS], jnp.asarray((0.01, 0.02, 0.03)) ** 2)
    assert jnp.allclose(variance[BA], 0.2**2)
    assert jnp.allclose(variance[VEL], 1.0)
    assert jnp.allclose(state.P, jnp.diag(variance))
    with pytest.raises(ValueError, match="initial_std"):
        iekf_math.init_state(initial_std={"heading": 0.1})


def test_noise_from_std_builds_diagonal_covariances() -> None:
    noise = IEKFNoise.from_std({"gyro": 0.02, "accel": (0.1, 0.2, 0.3)})
    assert jnp.allclose(noise.gyro, jnp.eye(3) * 0.02**2)
    assert jnp.allclose(noise.accel, jnp.diag(jnp.asarray((0.1, 0.2, 0.3)) ** 2))
    assert jnp.allclose(noise.contact, NOISE.contact)
    with pytest.raises(ValueError, match="noise field"):
        IEKFNoise.from_std({"innovation_jitter": 1.0})


def test_step_is_fixed_shape() -> None:
    imu, p_bf, kin_cov = _inputs()
    state = iekf_math.step(
        iekf_math.init_state(), imu, p_bf, jnp.ones(N_CONTACTS, dtype=bool), jnp.asarray(0.01), NOISE, GRAVITY, kin_cov
    )
    _assert_state_shapes(state)


def test_initialize_contacts_shapes() -> None:
    _, p_bf, kin_cov = _inputs()
    state = iekf_math.initialize_contacts(
        iekf_math.init_state(),
        p_bf,
        jnp.asarray((True, False, False, True)),
        kin_cov,
        NOISE,
    )
    _assert_state_shapes(state)


def test_state_dict_keys_and_shapes() -> None:
    state = iekf_math.init_state()
    state_dict = iekf_math.state_dict(state)
    assert set(state_dict) == {
        "R",
        "quat_wxyz",
        "position",
        "linear_velocity",
        "gyro_bias",
        "accel_bias",
        "contacts",
        "contact_anchors",
        "contact_active",
        "contact_candidates",
        "contact_candidate_active",
        "covariance",
    }
    assert state_dict["R"].shape == (3, 3)
    assert state_dict["quat_wxyz"].shape == (4,)
    assert state_dict["position"].shape == (3,)
    assert state_dict["linear_velocity"].shape == (3,)
    assert state_dict["gyro_bias"].shape == (3,)
    assert state_dict["accel_bias"].shape == (3,)
    assert state_dict["contacts"].shape == (N_CONTACTS, 3)
    assert state_dict["contact_anchors"].shape == (N_CONTACTS, 3)
    assert state_dict["contact_active"].shape == (N_CONTACTS,)
    assert state_dict["contact_candidates"].shape == (N_CONTACT_CANDIDATES, 3)
    assert state_dict["contact_candidate_active"].shape == (N_CONTACT_CANDIDATES,)
    assert state_dict["covariance"].shape == (ERROR_DIM, ERROR_DIM)


def test_propagate_shapes() -> None:
    state = iekf_math.init_state()
    imu, _, _ = _inputs()
    next_state = iekf_math.propagate(state, imu, jnp.asarray(0.01, dtype=jnp.float64), NOISE, GRAVITY)
    _assert_state_shapes(next_state)


def test_correct_contact_shapes_for_patterns() -> None:
    imu, p_bf, kin_cov = _inputs()
    base_state = iekf_math.propagate(
        iekf_math.init_state(),
        imu,
        jnp.asarray(0.01, dtype=jnp.float64),
        NOISE,
        GRAVITY,
    )
    patterns = (
        (False, False, False, False),
        (True, False, False, False),
        (True, True, True, True),
        (True, False, True, False),
    )
    for pattern in patterns:
        flags = jnp.asarray(pattern)
        touched = iekf_math.initialize_contacts(base_state, p_bf, flags, kin_cov, NOISE)
        active_state = touched._replace(contact_active=flags)
        corrected = iekf_math.correct_contacts(active_state, p_bf, flags, kin_cov, NOISE)
        _assert_state_shapes(corrected)


def test_rolling_feet_move_only_the_active_foot_anchors() -> None:
    contacts = jnp.asarray(np.arange(N_CONTACT_CANDIDATES * 3, dtype=np.float64).reshape(N_CONTACT_CANDIDATES, 3))
    active = jnp.asarray((True, False, True, False) + (True,) * N_CONTACTS)
    state = iekf_math.init_state(contacts_world=contacts, contact_active=active)
    imu, _, _ = _inputs()
    dt, radius = 0.01, 0.02
    # Feet pitching forward (about +y) at 2 rad/s roll forward: the sphere centres move along +x at r * 2 m/s.
    foot_w = jnp.tile(jnp.asarray((0.0, 2.0, 0.0)), (N_CONTACTS, 1))
    rolled = iekf_math.propagate(state, imu, dt, NOISE, GRAVITY, foot_angular_velocity=foot_w, foot_radius=radius)
    expected = np.asarray(contacts).copy()
    expected[[0, 2], 0] += radius * 2.0 * dt
    np.testing.assert_allclose(rolled.contacts, expected, atol=1e-15)
    # Without foot angular velocities the anchors do not move.
    still = iekf_math.propagate(state, imu, dt, NOISE, GRAVITY)
    np.testing.assert_array_equal(still.contacts, contacts)
