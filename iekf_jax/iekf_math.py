"""Pure JAX equations of the fixed-slot contact-aided invariant EKF.

This is not a literal dynamic-state port of Hartley's Eigen implementation.
There are n fixed contact-candidate slots: the four feet first, then the extra
candidates (by default the four calf midpoints, n = 8). n is the static shape of
``IEKFState.contacts``, set by ``init_state(n_candidates=...)``.
Contact addition/removal is represented by touchdown initialization and boolean
masks. Every function is pure and returns an immutable ``IEKFState`` for one
robot, so it can be used with ``jax.jit``, ``jax.vmap`` and ``jax.lax.scan``.
``IEKFEstimator`` (iekf_estimator.py) holds the states and calls these functions.
"""

from __future__ import annotations

from typing import Mapping, Optional

import jax
import jax.numpy as jnp
from jax.scipy.spatial.transform import Rotation

from .lie import adjoint_sek3, exp_sek3, exp_so3, skew
from .types import (
    N_CONTACT_CANDIDATES,
    N_CONTACTS as N_FEET,
    POS,
    ROT,
    VEL,
    IEKFNoise,
    IEKFState,
    bias_slices,
    contact_slice,
    error_dim,
    x_error_dim,
)


def initial_std_blocks(n_candidates: int = N_CONTACT_CANDIDATES) -> dict[str, slice]:
    """Error-state blocks whose initial standard deviation can be set in init_state. Contact slots are not listed:
    their covariance is set when a contact touches down."""
    BG, BA = bias_slices(n_candidates)
    return {"orientation": ROT, "velocity": VEL, "position": POS, "gyro_bias": BG, "accel_bias": BA}


INITIAL_STD_BLOCKS = initial_std_blocks()


def quat_wxyz_to_rot(quat_wxyz: jax.Array, dtype: jnp.dtype) -> jax.Array:
    """Convert a [w, x, y, z] quaternion to a rotation matrix."""
    # Rotation expects scalar-last [x, y, z, w] and normalizes the input.
    q = jnp.asarray(quat_wxyz, dtype=dtype).reshape(4)
    return Rotation.from_quat(jnp.roll(q, -1)).as_matrix().astype(dtype)


def rot_to_quat_wxyz(R: jax.Array) -> jax.Array:
    """Convert a rotation matrix to a normalized [w, x, y, z] quaternion."""
    R = jnp.asarray(R).reshape(3, 3)
    return jnp.roll(Rotation.from_matrix(R).as_quat(), 1).astype(R.dtype)


def _symmetrize(P: jax.Array) -> jax.Array:
    return 0.5 * (P + P.T)


def _n_candidates(state: IEKFState) -> int:
    """Number of contact candidates of the state (a static shape)."""
    return state.contacts.shape[-2]


def _default_kin_cov(noise: IEKFNoise, n: int, dtype: jnp.dtype) -> jax.Array:
    kin = jnp.asarray(noise.default_kinematic, dtype=dtype)
    return jnp.broadcast_to(kin, (n, 3, 3))


def _pad_feet(value: jax.Array, n: int, fill: jax.Array) -> jax.Array:
    """``value`` [4, ...] of the feet padded to the n candidates with ``fill`` [n, ...], or [n, ...] unchanged."""
    if value.shape[0] == N_FEET and n != N_FEET:
        return jnp.concatenate((value, fill[N_FEET:]), axis=0)
    if value.shape[0] != n:
        raise ValueError(f"Expected {N_FEET} feet or {n} contact candidates, got {value.shape[0]}")
    return value


def _candidate_positions(p_bf: jax.Array, n: int, dtype: jnp.dtype) -> jax.Array:
    """Accept legacy four-foot positions or all n candidate positions."""
    value = jnp.asarray(p_bf, dtype=dtype).reshape(-1, 3)
    return _pad_feet(value, n, jnp.zeros((n, 3), dtype=dtype))


def _candidate_flags(contact_flags: jax.Array, n: int) -> jax.Array:
    """Pad four binary foot flags with inactive extra candidates."""
    value = jnp.asarray(contact_flags, dtype=bool).reshape(-1)
    return _pad_feet(value, n, jnp.zeros(n, dtype=bool))


def _kin_cov_or_default(kin_cov: Optional[jax.Array], noise: IEKFNoise, n: int, dtype: jnp.dtype) -> jax.Array:
    if kin_cov is None:
        return _default_kin_cov(noise, n, dtype)
    value = jnp.asarray(kin_cov, dtype=dtype).reshape(-1, 3, 3)
    return _pad_feet(value, n, _default_kin_cov(noise, n, dtype))


def _with_contact_active(state: IEKFState, contact_active: jax.Array) -> IEKFState:
    return state._replace(contact_active=contact_active)


def propagate(
    state: IEKFState,
    imu: jax.Array,
    dt: jax.Array,
    noise: IEKFNoise,
    gravity: jax.Array,
    contact_velocity_cov: Optional[jax.Array] = None,
    foot_angular_velocity: Optional[jax.Array] = None,
    foot_radius: float = 0.0,
) -> IEKFState:
    """Propagate with fixed contact noise or learned body-frame velocity covariances.

    ``foot_angular_velocity`` ``[4, 3]`` is the angular velocity of the feet relative to the body (from the joint
    velocities, in the body frame). With it, the anchors of the active feet move as the centre of a sphere of radius
    ``foot_radius`` rolling on horizontal ground, instead of staying fixed.
    """
    # Convert all runtime inputs to the state's precision before entering the
    # filter equations. This keeps float32 and float64 configurations coherent.
    dtype = state.R.dtype
    imu = jnp.asarray(imu, dtype=dtype)
    dt = jnp.asarray(dt, dtype=dtype)
    gravity = jnp.asarray(gravity, dtype=dtype)
    n_candidates = _n_candidates(state)
    BG, BA = bias_slices(n_candidates)
    state_contact_active = _candidate_flags(state.contact_active, n_candidates)

    # Remove the estimated IMU biases, rotate acceleration into the world
    # frame, and integrate the deterministic navigation state.
    w = imu[0:3] - state.bg
    a = imu[3:6] - state.ba
    acc_world = state.R @ a + gravity
    R_pred = state.R @ exp_so3(w * dt)
    v_pred = state.v + acc_world * dt
    p_pred = state.p + state.v * dt + 0.5 * acc_world * dt * dt

    # A spherical foot rolls during stance: its centre, the measured point, moves at w_foot x (r n), with n the
    # ground normal (taken vertical). Without this the anchors stay behind (about 1 cm per stance on the Go2), which
    # reads as a slower base and, in turns, as a gyro bias. The motion is a known body-frame input, so the invariant
    # error dynamics below do not change.
    contacts_pred = state.contacts
    if foot_angular_velocity is not None:
        up = -gravity / jnp.linalg.norm(gravity)
        foot_w_world = (w[None, :] + jnp.asarray(foot_angular_velocity, dtype=dtype).reshape(N_FEET, 3)) @ state.R.T
        rolling = jnp.asarray(foot_radius, dtype=dtype) * jnp.cross(foot_w_world, up) * dt
        contacts_pred = contacts_pred.at[:N_FEET].add(jnp.where(state_contact_active[:N_FEET, None], rolling, 0.0))

    # Build the continuous-time invariant-error dynamics matrix. Besides the
    # navigation state, it includes the fixed contact-position slots and
    # the two IMU biases.
    n = state.P.shape[-1]
    A = jnp.zeros((n, n), dtype=dtype)
    I3 = jnp.eye(3, dtype=dtype)
    A = A.at[VEL, ROT].set(skew(gravity))
    A = A.at[POS, VEL].set(I3)
    A = A.at[ROT, BG].set(-state.R)
    A = A.at[VEL, BA].set(-state.R)
    columns = jnp.concatenate((state.v[None, :], state.p[None, :], state.contacts), axis=0)
    for index in range(2 + n_candidates):
        row = slice(3 + 3 * index, 3 + 3 * (index + 1))
        A = A.at[row, BG].add(-skew(columns[index]) @ state.R)

    # Assemble process noise in local/body coordinates. With binary contacts (momentum_based_residuals) it applies
    # the configured contact noise only to active feet. CoCo-style mode supplies
    # a full 3x3 covariance for every continuously maintained foot candidate.
    Qk = jnp.zeros((n, n), dtype=dtype)
    Qk = Qk.at[ROT, ROT].set(jnp.asarray(noise.gyro, dtype=dtype))
    Qk = Qk.at[VEL, VEL].set(jnp.asarray(noise.accel, dtype=dtype))
    zero3 = jnp.zeros((3, 3), dtype=dtype)
    contact_noise = jnp.asarray(noise.contact, dtype=dtype)
    learned_contact_noise = None
    if contact_velocity_cov is not None:
        learned_contact_noise = _pad_feet(
            jnp.asarray(contact_velocity_cov, dtype=dtype).reshape(-1, 3, 3),
            n_candidates,
            jnp.zeros((n_candidates, 3, 3), dtype=dtype),
        )
    for index in range(n_candidates):
        ci = contact_slice(index)
        block = (
            learned_contact_noise[index]
            if learned_contact_noise is not None
            else jnp.where(state_contact_active[index], contact_noise, zero3)
        )
        Qk = Qk.at[ci, ci].set(block)
    Qk = Qk.at[BG, BG].set(jnp.asarray(noise.gyro_bias, dtype=dtype))
    Qk = Qk.at[BA, BA].set(jnp.asarray(noise.accel_bias, dtype=dtype))

    # First-order discretization of the error dynamics. The SE_k(3) adjoint
    # maps local process noise into the invariant error coordinates used by P.
    I = jnp.eye(n, dtype=dtype)
    Phi = I + A * dt
    Adj_big = I.at[0 : x_error_dim(n_candidates), 0 : x_error_dim(n_candidates)].set(
        adjoint_sek3(state.R, state.v, state.p, state.contacts)
    )
    PhiAdj = Phi @ Adj_big
    Qk_hat = PhiAdj @ Qk @ PhiAdj.T * dt
    P_pred = _symmetrize(Phi @ state.P @ Phi.T + Qk_hat)

    return state._replace(
        R=R_pred, v=v_pred, p=p_pred, contacts=contacts_pred, P=P_pred, contact_active=state_contact_active
    )


def initialize_contacts(
    state: IEKFState,
    p_bf: jax.Array,
    contact_flags: jax.Array,
    kin_cov: Optional[jax.Array],
    noise: IEKFNoise,
) -> IEKFState:
    """Initialize fixed contact slots on touchdown without changing state size."""
    dtype = state.R.dtype
    n_candidates = _n_candidates(state)
    p_bf = _candidate_positions(p_bf, n_candidates, dtype)
    contact_flags = _candidate_flags(contact_flags, n_candidates)
    kin_cov = _kin_cov_or_default(kin_cov, noise, n_candidates, dtype)
    # A rising contact edge initializes a foot's world-frame anchor. Slots are
    # never added or removed, which keeps all JAX array shapes static.
    state_contact_active = _candidate_flags(state.contact_active, n_candidates)
    touchdown = jnp.logical_and(contact_flags, jnp.logical_not(state_contact_active))
    contacts = state.contacts
    P = state.P

    for index in range(n_candidates):
        ci = contact_slice(index)

        # Transform the measured body-frame foot position into the world frame.
        c_new = state.p + state.R @ p_bf[index]
        contacts = contacts.at[index].set(jnp.where(touchdown[index], c_new, contacts[index]))

        # Augment the contact slot covariance from the base-position uncertainty
        # plus the rotated kinematic measurement uncertainty.
        P_update = P.at[:, ci].set(P[:, POS])
        P_update = P_update.at[ci, :].set(P_update[POS, :])
        P_update = P_update.at[ci, ci].set(P[POS, POS] + state.R @ kin_cov[index] @ state.R.T)
        P = jnp.where(touchdown[index], P_update, P)

    return state._replace(contacts=contacts, P=_symmetrize(P), contact_active=state_contact_active)


def correct_contacts(
    state: IEKFState,
    p_bf: jax.Array,
    contact_flags: jax.Array,
    kin_cov: Optional[jax.Array],
    noise: IEKFNoise,
) -> IEKFState:
    """Apply a fixed 3n-dimensional masked contact-candidate correction."""
    dtype = state.R.dtype
    n_candidates = _n_candidates(state)
    p_bf = _candidate_positions(p_bf, n_candidates, dtype)
    contact_flags = _candidate_flags(contact_flags, n_candidates)
    kin_cov = _kin_cov_or_default(kin_cov, noise, n_candidates, dtype)
    state_contact_active = _candidate_flags(state.contact_active, n_candidates)
    stance = jnp.logical_and(contact_flags, state_contact_active)

    # Allocate one three-axis residual block per candidate. Inactive candidates keep zero
    # Jacobians and a large variance instead of changing the matrix dimensions.
    n = state.P.shape[-1]
    z = jnp.zeros((3 * n_candidates,), dtype=dtype)
    H = jnp.zeros((3 * n_candidates, n), dtype=dtype)
    N = jnp.zeros((3 * n_candidates, 3 * n_candidates), dtype=dtype)
    I3 = jnp.eye(3, dtype=dtype)

    for index in range(n_candidates):
        ri = slice(3 * index, 3 * (index + 1))
        ci = contact_slice(index)
        # A stationary contact should agree with its stored world-frame anchor.
        residual = state.R @ p_bf[index] + state.p - state.contacts[index]
        H_i = jnp.zeros((3, n), dtype=dtype)
        H_i = H_i.at[:, POS].set(-I3)
        H_i = H_i.at[:, ci].set(I3)
        N_active = state.R @ kin_cov[index] @ state.R.T
        N_inactive = jnp.asarray(noise.inactive_contact_var, dtype=dtype) * I3
        active = stance[index]
        z = z.at[ri].set(jnp.where(active, residual, jnp.zeros(3, dtype=dtype)))
        H = H.at[ri, :].set(jnp.where(active, H_i, jnp.zeros((3, n), dtype=dtype)))
        N = N.at[ri, ri].set(jnp.where(active, N_active, N_inactive))

    return _kalman_update(state, z, H, N, noise)._replace(contact_active=state_contact_active)


def _retract(state: IEKFState, delta: jax.Array) -> IEKFState:
    """Apply an error-state correction: X <- exp(delta) X on SE_k(3), biases additively."""
    n_candidates = _n_candidates(state)
    delta_x = delta[0 : x_error_dim(n_candidates)]
    delta_theta = delta[x_error_dim(n_candidates) : error_dim(n_candidates)]
    dR, dcols = exp_sek3(delta_x, n_contacts=n_candidates)

    # Retract the correction through SE_k(3), updating orientation, navigation
    # columns, and all fixed contact anchors consistently.
    contacts_new = state.contacts
    for index in range(n_candidates):
        contacts_new = contacts_new.at[index].set(dR @ state.contacts[index] + dcols[2 + index])

    return state._replace(
        R=dR @ state.R,
        v=dR @ state.v + dcols[0],
        p=dR @ state.p + dcols[1],
        contacts=contacts_new,
        bg=state.bg + delta_theta[0:3],
        ba=state.ba + delta_theta[3:6],
    )


def _kalman_update(state: IEKFState, z: jax.Array, H: jax.Array, N: jax.Array, noise: IEKFNoise) -> IEKFState:
    """Correct with the innovation ``z = H xi + noise`` (covariance ``N``), ``xi`` being the invariant error with
    true state ``X = exp(xi) X_hat``. A zero row of ``H`` with a large variance in ``N`` leaves the state unchanged."""
    dtype = state.R.dtype
    # Standard Kalman innovation and gain, evaluated on the invariant error.
    PHT = state.P @ H.T
    S = H @ PHT + N + jnp.asarray(noise.innovation_jitter, dtype=dtype) * jnp.eye(z.shape[0], dtype=dtype)
    # K = P H^T S^-1 with S^-1 from its Cholesky factor (S is positive definite). Solving S K^T = H P with the n
    # columns of H P as right-hand side is compiled by XLA (CPU) 10-20x slower for some sizes of P.
    S_inverse = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(S), jnp.eye(S.shape[0], dtype=dtype))
    K = jax.lax.optimization_barrier(PHT @ S_inverse)

    # Joseph form is slightly more expensive but better preserves a symmetric,
    # positive-semidefinite covariance under finite precision. The barriers keep XLA (CPU) from fusing these
    # products into one loop, which for some sizes of P (seen at 45) is 10-25x slower.
    IKH = jax.lax.optimization_barrier(jnp.eye(state.P.shape[-1], dtype=dtype) - K @ H)
    P_new = jax.lax.optimization_barrier(IKH @ state.P) @ IKH.T + K @ N @ K.T
    return _retract(state, K @ z)._replace(P=_symmetrize(P_new))


def step(
    state: IEKFState,
    imu: jax.Array,
    p_bf: jax.Array,
    contact_flags: jax.Array,
    dt: jax.Array,
    noise: IEKFNoise,
    gravity: jax.Array,
    kin_cov: Optional[jax.Array] = None,
    contact_velocity_cov: Optional[jax.Array] = None,
    foot_angular_velocity: Optional[jax.Array] = None,
    foot_radius: float = 0.0,
) -> IEKFState:
    """Run one IEKF update from body-frame contact-candidate positions (rolling feet: see ``propagate``)."""
    # One estimator cycle always follows the same shared sequence: inertial
    # propagation, touchdown initialization, then contact correction.
    propagated = propagate(
        state, imu, dt, noise, gravity, contact_velocity_cov, foot_angular_velocity, foot_radius
    )
    p_bf = _candidate_positions(p_bf, _n_candidates(state), propagated.R.dtype)
    contact_flags = _candidate_flags(contact_flags, _n_candidates(state))
    initialized = initialize_contacts(propagated, p_bf, contact_flags, kin_cov, noise)
    corrected = correct_contacts(initialized, p_bf, contact_flags, kin_cov, noise)
    return _with_contact_active(corrected, contact_flags)


def init_state(
    dtype: jnp.dtype = jnp.float64,
    *,
    position: Optional[jax.Array] = None,
    orientation_wxyz: Optional[jax.Array] = None,
    linear_velocity: Optional[jax.Array] = None,
    gyro_bias: Optional[jax.Array] = None,
    accel_bias: Optional[jax.Array] = None,
    contacts_world: Optional[jax.Array] = None,
    contact_active: Optional[jax.Array] = None,
    initial_std: Optional[Mapping[str, object]] = None,
    n_candidates: int = N_CONTACT_CANDIDATES,
) -> IEKFState:
    """Return an initial state; omitted fields are zero, identity, or inactive.

    ``initial_std`` maps names of ``INITIAL_STD_BLOCKS`` to a standard deviation
    (one value or x, y, z); blocks that are not listed keep unit variance.
    ``n_candidates`` is the number of contact candidates, the four feet first.
    """

    def vector(value: Optional[jax.Array]) -> jax.Array:
        return jnp.zeros(3, dtype=dtype) if value is None else jnp.asarray(value, dtype=dtype).reshape(3)

    if n_candidates < N_FEET:
        raise ValueError(f"n_candidates must be at least the {N_FEET} feet, got {n_candidates}")
    blocks = initial_std_blocks(n_candidates)
    variance = jnp.ones(error_dim(n_candidates), dtype=dtype)
    for name, std in (initial_std or {}).items():
        if name not in blocks:
            raise ValueError(f"Unknown initial_std block {name!r}; expected one of {sorted(blocks)}")
        variance = variance.at[blocks[name]].set(jnp.asarray(std, dtype=dtype) ** 2)

    R = jnp.eye(3, dtype=dtype) if orientation_wxyz is None else quat_wxyz_to_rot(orientation_wxyz, dtype)
    p = vector(position)
    # All candidate slots exist from initialization, although their
    # contact_active mask starts false unless explicitly supplied.
    return IEKFState(
        R=R,
        v=vector(linear_velocity),
        p=p,
        contacts=jnp.zeros((n_candidates, 3), dtype=dtype)
        if contacts_world is None
        else _candidate_positions(contacts_world, n_candidates, dtype),
        bg=vector(gyro_bias),
        ba=vector(accel_bias),
        P=jnp.diag(variance),
        contact_active=jnp.zeros(n_candidates, dtype=bool)
        if contact_active is None
        else _candidate_flags(contact_active, n_candidates),
    )


def state_dict(state: IEKFState, quat_reference_wxyz: Optional[jax.Array] = None) -> dict[str, jax.Array]:
    """Return named JAX arrays for logging, training losses, or publishing."""
    quat = rot_to_quat_wxyz(state.R)
    if quat_reference_wxyz is not None:
        ref = jnp.asarray(quat_reference_wxyz, dtype=state.R.dtype).reshape(4)
        quat = jnp.where(jnp.dot(quat, ref) < 0.0, -quat, quat)
    return {
        "R": state.R,
        "quat_wxyz": quat,
        "position": state.p,
        "linear_velocity": state.v,
        "gyro_bias": state.bg,
        "accel_bias": state.ba,
        "contacts": state.contacts[:N_FEET],
        "contact_anchors": state.contacts[:N_FEET],
        "contact_active": state.contact_active[:N_FEET],
        "contact_candidates": state.contacts,
        "contact_candidate_active": state.contact_active,
        "covariance": state.P,
    }
