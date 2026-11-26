from __future__ import annotations

import jax
import jax.numpy as jnp

from iekf_jax.lie import adjoint_sek3, exp_so3, left_jacobian_so3, skew
from iekf_jax.types import N_CONTACT_CANDIDATES, X_ERROR_DIM


jax.config.update("jax_enable_x64", True)


def test_exp_so3_zero_is_identity() -> None:
    R = exp_so3(jnp.zeros(3, dtype=jnp.float64))
    assert jnp.allclose(R, jnp.eye(3, dtype=jnp.float64))


def test_exp_so3_small_angle_finite_under_jit() -> None:
    jit_exp = jax.jit(exp_so3)
    R = jit_exp(jnp.asarray((1e-9, -2e-9, 3e-9), dtype=jnp.float64))
    assert jnp.all(jnp.isfinite(R))
    assert jnp.allclose(R @ R.T, jnp.eye(3, dtype=jnp.float64), atol=1e-10)


def test_exp_maps_have_finite_gradients_at_zero() -> None:
    # The contact module is trained by differentiating through the IEKF, where zero rotations do occur.
    zero = jnp.zeros(3, dtype=jnp.float64)
    for exp_map in (exp_so3, left_jacobian_so3):
        jacobian = jax.jacobian(exp_map)(zero)
        assert jnp.all(jnp.isfinite(jacobian))
    # d exp(phi) / d phi at zero is the skew generator: d(exp(phi))[1, 0] / d phi_z = 1.
    assert jnp.allclose(jax.jacobian(exp_so3)(zero)[1, 0, 2], 1.0)


def test_skew_is_antisymmetric() -> None:
    K = skew(jnp.asarray((1.0, -2.0, 3.0), dtype=jnp.float64))
    assert jnp.allclose(K + K.T, jnp.zeros((3, 3), dtype=jnp.float64))


def test_adjoint_sek3_shape() -> None:
    adj = adjoint_sek3(
        jnp.eye(3, dtype=jnp.float64),
        jnp.zeros(3, dtype=jnp.float64),
        jnp.zeros(3, dtype=jnp.float64),
        jnp.zeros((N_CONTACT_CANDIDATES, 3), dtype=jnp.float64),
    )
    assert adj.shape == (X_ERROR_DIM, X_ERROR_DIM)
