from __future__ import annotations

import jax
import jax.numpy as jnp

from iekf_jax import IEKFConfig, IEKFNoise, iekf_math
from iekf_jax.types import ERROR_DIM, N_CONTACTS, N_CONTACT_CANDIDATES


jax.config.update("jax_enable_x64", True)


NOISE = IEKFNoise.default(jnp.float64)
GRAVITY = IEKFConfig(dtype=jnp.float64).gravity_array()


def _p_bf() -> jnp.ndarray:
    return jnp.asarray(
        (
            (0.2, 0.1, -0.3),
            (0.2, -0.1, -0.3),
            (-0.2, 0.1, -0.3),
            (-0.2, -0.1, -0.3),
        ),
        dtype=jnp.float64,
    )


def _kin_cov() -> jnp.ndarray:
    return jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64) * 1e-4, (N_CONTACTS, 3, 3))


def _imu() -> jnp.ndarray:
    return jnp.asarray((0.0, 0.0, 0.0, 0.0, 0.0, 9.81), dtype=jnp.float64)


def test_jit_propagate() -> None:
    state = iekf_math.init_state()
    out = jax.jit(iekf_math.propagate)(state, _imu(), jnp.asarray(0.01, dtype=jnp.float64), NOISE, GRAVITY)
    assert out.P.shape == (ERROR_DIM, ERROR_DIM)
    assert jnp.allclose(out.R, jnp.eye(3, dtype=jnp.float64), atol=1e-12)


def test_learned_contact_covariance_enters_process_noise() -> None:
    state = iekf_math.init_state(contact_active=jnp.ones(N_CONTACTS, dtype=bool))
    low = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64) * 1e-6, (N_CONTACT_CANDIDATES, 3, 3))
    high = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64) * 1e-1, (N_CONTACT_CANDIDATES, 3, 3))
    low_state = iekf_math.propagate(
        state,
        _imu(),
        jnp.asarray(0.01),
        NOISE,
        GRAVITY,
        low,
    )
    high_state = iekf_math.propagate(
        state,
        _imu(),
        jnp.asarray(0.01),
        NOISE,
        GRAVITY,
        high,
    )
    assert jnp.trace(high_state.P) > jnp.trace(low_state.P)


def test_jit_correct_contacts_repeated_masks() -> None:
    p_bf = _p_bf()
    kin_cov = _kin_cov()
    flags = jnp.asarray((True, False, True, False))
    state = iekf_math.initialize_contacts(iekf_math.init_state(), p_bf, flags, kin_cov, NOISE)
    state = state._replace(contact_active=flags)
    correct_jit = jax.jit(iekf_math.correct_contacts)
    out_a = correct_jit(state, p_bf, flags, kin_cov, NOISE)
    out_b = correct_jit(out_a, p_bf, jnp.asarray((False, True, False, True)), kin_cov, NOISE)
    assert out_a.P.shape == (ERROR_DIM, ERROR_DIM)
    assert out_b.P.shape == (ERROR_DIM, ERROR_DIM)


def test_jit_step_repeated_masks() -> None:
    step_jit = jax.jit(iekf_math.step)
    state = iekf_math.init_state()
    out_a = step_jit(
        state,
        _imu(),
        _p_bf(),
        jnp.asarray((True, False, False, False)),
        jnp.asarray(0.01, dtype=jnp.float64),
        NOISE,
        GRAVITY,
        _kin_cov(),
    )
    out_b = step_jit(
        out_a,
        _imu(),
        _p_bf(),
        jnp.asarray((True, True, True, True)),
        jnp.asarray(0.01, dtype=jnp.float64),
        NOISE,
        GRAVITY,
        _kin_cov(),
    )
    assert out_b.P.shape == (ERROR_DIM, ERROR_DIM)
    assert out_b.contact_active.shape == (N_CONTACT_CANDIDATES,)


def test_lax_scan_fixed_shapes() -> None:
    T = 5
    state0 = iekf_math.init_state()
    inputs = (
        jnp.broadcast_to(_imu(), (T, 6)),
        jnp.broadcast_to(_p_bf(), (T, 4, 3)),
        jnp.asarray(
            (
                (False, False, False, False),
                (True, False, False, False),
                (True, False, False, False),
                (True, True, False, False),
                (False, True, False, False),
            )
        ),
        jnp.ones(T, dtype=jnp.float64) * 0.01,
        jnp.broadcast_to(_kin_cov(), (T, N_CONTACTS, 3, 3)),
    )

    def body(state, values):
        imu, p_bf, contacts, dt, kin_cov = values
        next_state = iekf_math.step(
            state, imu, p_bf, contacts, dt, NOISE, GRAVITY, kin_cov
        )
        return next_state, next_state

    final_state, states = jax.lax.scan(body, state0, inputs)
    assert final_state.P.shape == (ERROR_DIM, ERROR_DIM)
    assert states.P.shape == (T, ERROR_DIM, ERROR_DIM)
    assert states.contacts.shape == (T, N_CONTACT_CANDIDATES, 3)


def test_zero_innovation_correction_and_touchdown_initialization() -> None:
    p_bf = _p_bf()
    flags = jnp.asarray((True, False, False, False))
    touched = iekf_math.initialize_contacts(iekf_math.init_state(), p_bf, flags, _kin_cov(), NOISE)
    assert jnp.allclose(touched.contacts[0], touched.p + touched.R @ p_bf[0])

    active = touched._replace(contact_active=flags)
    corrected = iekf_math.correct_contacts(active, p_bf, flags, _kin_cov(), NOISE)
    delta_norm = jnp.linalg.norm(corrected.p - active.p) + jnp.linalg.norm(corrected.contacts[0] - active.contacts[0])
    assert delta_norm < 1e-8
