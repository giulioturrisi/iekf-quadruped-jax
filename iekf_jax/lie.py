"""JAX Lie group utilities for the fixed-slot contact-aided InEKF."""

from __future__ import annotations

from typing import Tuple

import jax
import jax.numpy as jnp

from .types import N_CONTACT_CANDIDATES as N_CONTACTS, x_error_dim


def skew(v: jax.Array) -> jax.Array:
    """Return the skew matrix such that ``skew(v) @ w == v x w``."""
    v = jnp.asarray(v)
    zero = jnp.zeros((), dtype=v.dtype)
    x, y, z = v[0], v[1], v[2]
    return jnp.array(
        (
            (zero, -z, y),
            (z, zero, -x),
            (-y, x, zero),
        ),
        dtype=v.dtype,
    )


def _safe_theta_terms(phi: jax.Array) -> Tuple[jax.Array, jax.Array, jax.Array]:
    theta2 = jnp.dot(phi, phi)
    small = theta2 < jnp.asarray(1e-12, dtype=phi.dtype)
    # sqrt has an infinite derivative at zero, which jnp.where would turn into a NaN gradient: the small-angle
    # branches use the Taylor expansions instead, so take the root of a safe value there.
    theta = jnp.sqrt(jnp.where(small, jnp.ones_like(theta2), theta2))
    return theta, theta2, small


def exp_so3(phi: jax.Array) -> jax.Array:
    """SO(3) exponential map with Taylor-safe coefficients."""
    phi = jnp.asarray(phi)
    K = skew(phi)
    K2 = K @ K
    theta, theta2, small = _safe_theta_terms(phi)
    theta4 = theta2 * theta2
    safe_theta = jnp.where(small, jnp.ones_like(theta), theta)
    safe_theta2 = jnp.where(small, jnp.ones_like(theta2), theta2)
    A = jnp.where(small, 1.0 - theta2 / 6.0 + theta4 / 120.0, jnp.sin(theta) / safe_theta)
    B = jnp.where(small, 0.5 - theta2 / 24.0 + theta4 / 720.0, (1.0 - jnp.cos(theta)) / safe_theta2)
    return jnp.eye(3, dtype=phi.dtype) + A * K + B * K2


def left_jacobian_so3(phi: jax.Array) -> jax.Array:
    """SO(3) left Jacobian used by Hartley's ``Exp_SEK3``."""
    phi = jnp.asarray(phi)
    K = skew(phi)
    K2 = K @ K
    theta, theta2, small = _safe_theta_terms(phi)
    theta3 = theta2 * theta
    theta4 = theta2 * theta2
    safe_theta2 = jnp.where(small, jnp.ones_like(theta2), theta2)
    safe_theta3 = jnp.where(small, jnp.ones_like(theta3), theta3)
    A = jnp.where(small, 0.5 - theta2 / 24.0 + theta4 / 720.0, (1.0 - jnp.cos(theta)) / safe_theta2)
    B = jnp.where(small, 1.0 / 6.0 - theta2 / 120.0 + theta4 / 5040.0, (theta - jnp.sin(theta)) / safe_theta3)
    return jnp.eye(3, dtype=phi.dtype) + A * K + B * K2


def exp_sek3(delta_x: jax.Array, n_contacts: int = N_CONTACTS) -> Tuple[jax.Array, jax.Array]:
    """Fixed-contact SEK(3) exponential.

    ``delta_x`` is ordered as ``phi, rho_v, rho_p, rho_c_1, ..., rho_c_n``. The
    returned rows are ``[v, p, the n contact candidates]`` (the four feet first).
    """
    delta_x = jnp.asarray(delta_x)
    if delta_x.shape[0] < x_error_dim(n_contacts):
        raise ValueError(f"delta_x has {delta_x.shape[0]} entries, {x_error_dim(n_contacts)} needed for {n_contacts} candidates")
    phi = delta_x[0:3]
    dR = exp_so3(phi)
    Jl = left_jacobian_so3(phi)
    cols = []
    for index in range(2 + n_contacts):
        start = 3 + 3 * index
        cols.append(Jl @ delta_x[start : start + 3])
    return dR, jnp.stack(cols, axis=0)


def adjoint_sek3(R: jax.Array, v: jax.Array, p: jax.Array, contacts: jax.Array) -> jax.Array:
    """SEK(3) adjoint matching Hartley's block layout, for the candidates ``contacts`` [n, 3]."""
    dtype = jnp.asarray(R).dtype
    contacts = jnp.asarray(contacts, dtype=dtype).reshape(-1, 3)
    n_contacts = contacts.shape[0]
    dim = x_error_dim(n_contacts)
    adj = jnp.zeros((dim, dim), dtype=dtype)
    adj = adj.at[0:3, 0:3].set(R)
    columns = jnp.concatenate((v[None, :], p[None, :], contacts), axis=0)
    for index in range(2 + n_contacts):
        row = 3 + 3 * index
        x_j = columns[index]
        adj = adj.at[row : row + 3, row : row + 3].set(R)
        adj = adj.at[row : row + 3, 0:3].set(skew(x_j) @ R)
    return adj
