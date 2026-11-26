"""Fixed-shape types for the JAX contact-aided InEKF.

This module defines the constants and containers used by the fixed-slot JAX
rewrite. A fixed number of contact-candidate positions always exist in the state
(the four feet first, then the extra candidates); inactive contacts are masked
instead of dynamically adding or removing state columns.

The number of candidates is a static shape: eight by default (four feet and four
calf midpoints), any ``n >= 4`` with a candidate set of
``contact_candidates.py``. The constants below are those of the default; the
functions (``error_dim``, ``bias_slices``, ...) give the layout for any ``n``,
and the IEKF equations read ``n`` from the shape of ``IEKFState.contacts``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np


# Four binary foot contacts remain the public/legacy interface. Learned contact
# covariance additionally maintains one calf-midpoint candidate per leg.
N_CONTACTS = 4
N_CONTACT_CANDIDATES = 2 * N_CONTACTS
X_GROUP_DIM = 5 + N_CONTACT_CANDIDATES
X_ERROR_DIM = 3 + 3 * (X_GROUP_DIM - 3)
THETA_DIM = 6
ERROR_DIM = X_ERROR_DIM + THETA_DIM

ROT = slice(0, 3)
VEL = slice(3, 6)
POS = slice(6, 9)
CONTACT_START = 9
BG = slice(CONTACT_START + 3 * N_CONTACT_CANDIDATES, CONTACT_START + 3 * N_CONTACT_CANDIDATES + 3)
BA = slice(BG.stop, BG.stop + 3)


def x_error_dim(n_candidates: int = N_CONTACT_CANDIDATES) -> int:
    """Error dimension of the SE_k(3) part: orientation, velocity, position and the candidates."""
    return 9 + 3 * int(n_candidates)


def error_dim(n_candidates: int = N_CONTACT_CANDIDATES) -> int:
    """Error dimension: the SE_k(3) part and the two IMU biases."""
    return x_error_dim(n_candidates) + THETA_DIM


def bias_slices(n_candidates: int = N_CONTACT_CANDIDATES) -> tuple[slice, slice]:
    """Gyro and accelerometer bias blocks of the error state."""
    start = x_error_dim(n_candidates)
    return slice(start, start + 3), slice(start + 3, start + 6)


DEFAULT_FOOT_NAMES = ("FL", "FR", "RL", "RR")
DEFAULT_JOINT_NAMES = tuple(
    f"{leg}_{joint}_joint"
    for leg in DEFAULT_FOOT_NAMES
    for joint in ("hip", "thigh", "calf")
)
DEFAULT_FOOT_BODY_NAMES = tuple(f"{leg}_foot" for leg in DEFAULT_FOOT_NAMES)
DEFAULT_CALF_BODY_NAMES = tuple(f"{leg}_calf" for leg in DEFAULT_FOOT_NAMES)
DEFAULT_CONTACT_CANDIDATE_NAMES = DEFAULT_FOOT_BODY_NAMES + tuple(
    f"{leg}_calf_midpoint" for leg in DEFAULT_FOOT_NAMES
)


def contact_slice(index: int) -> slice:
    """Return the fixed covariance slice for a contact slot."""
    return slice(CONTACT_START + 3 * index, CONTACT_START + 3 * (index + 1))


class IEKFNoise(NamedTuple):
    """Noise covariance configuration for the fixed-slot filter."""

    gyro: jax.Array
    accel: jax.Array
    gyro_bias: jax.Array
    accel_bias: jax.Array
    contact: jax.Array
    default_kinematic: jax.Array
    inactive_contact_var: float = 1e8
    innovation_jitter: float = 1e-9

    @classmethod
    def default(cls, dtype: Any = jnp.float64) -> "IEKFNoise":
        """Create conservative diagonal default covariances."""
        dtype = jnp.dtype(dtype)
        return cls(
            gyro=jnp.eye(3, dtype=dtype) * dtype.type(0.015**2),
            accel=jnp.eye(3, dtype=dtype) * dtype.type(0.15**2),
            gyro_bias=jnp.eye(3, dtype=dtype) * dtype.type(0.0005**2),
            accel_bias=jnp.eye(3, dtype=dtype) * dtype.type(0.005**2),
            contact=jnp.eye(3, dtype=dtype) * dtype.type(0.05**2),
            default_kinematic=jnp.eye(3, dtype=dtype) * dtype.type(0.015**2),
        )

    @classmethod
    def from_std(cls, std: Mapping[str, Any], dtype: Any = jnp.float64) -> "IEKFNoise":
        """Build diagonal covariances from standard deviations (one value or x, y, z).

        Fields missing from ``std`` keep the ``default()`` value.
        """
        dtype = jnp.dtype(dtype)
        values = cls.default(dtype)._asdict()
        for name, value in std.items():
            if name not in values or not isinstance(values[name], jax.Array):
                raise ValueError(f"Unknown IEKF noise field: {name!r}")
            sigma = jnp.broadcast_to(jnp.asarray(value, dtype=dtype), (3,))
            values[name] = jnp.diag(sigma**2)
        return cls(**values)


class IEKFState(NamedTuple):
    """Immutable filter state with n fixed contact-candidate slots (``contacts`` [n, 3]); ``P`` is ``error_dim(n)``
    wide."""

    R: jax.Array
    v: jax.Array
    p: jax.Array
    contacts: jax.Array
    bg: jax.Array
    ba: jax.Array
    P: jax.Array
    contact_active: jax.Array


def _tuple_or_none(value: Optional[Tuple[int, ...] | list[int]]) -> Optional[Tuple[int, ...]]:
    if value is None:
        return None
    return tuple(int(v) for v in value)


def _qpos_tuple(value: Any) -> Tuple[float, ...]:
    if value is None:
        return ()
    return tuple(float(v) for v in np.asarray(value).reshape(-1).tolist())


@dataclass(frozen=True)
class IEKFConfig:
    """Static configuration for MJX kinematics and filter conventions.

    The config is registered as static for JAX tracing. Array-like
    ``qpos_template`` input is stored as a hashable tuple to avoid using mutable
    arrays as static JIT arguments.
    """

    gravity: Tuple[float, float, float] = (0.0, 0.0, -9.81)
    foot_names: Tuple[str, str, str, str] = DEFAULT_FOOT_NAMES
    foot_site_ids: Tuple[int, int, int, int] = (0, 1, 2, 3)
    foot_body_ids: Optional[Tuple[int, int, int, int]] = None
    # Extra contact candidates after the feet: the body of each, and its position in the body frame (flattened
    # x, y, z per candidate, hashable). See contact_candidates.py.
    extra_candidate_body_ids: Tuple[int, ...] = ()
    extra_candidate_offsets: Tuple[float, ...] = ()
    imu_site_id: Optional[int] = None
    base_body_id: Optional[int] = None
    joint_qpos_indices: Tuple[int, ...] = ()
    qpos_template: Tuple[float, ...] = ()
    freejoint_qpos_indices: Optional[Tuple[int, ...]] = None
    # Radius of the sphere centred on each foot body origin (the measured foot point); 0 if the feet are points.
    foot_radius: float = 0.0
    dtype: Any = jnp.float64

    def __post_init__(self) -> None:
        object.__setattr__(self, "gravity", tuple(float(v) for v in self.gravity))
        object.__setattr__(self, "foot_radius", float(self.foot_radius))
        object.__setattr__(self, "foot_names", tuple(str(v) for v in self.foot_names))
        object.__setattr__(self, "foot_site_ids", tuple(int(v) for v in self.foot_site_ids))
        if self.foot_body_ids is not None:
            object.__setattr__(self, "foot_body_ids", tuple(int(v) for v in self.foot_body_ids))
        object.__setattr__(self, "extra_candidate_body_ids", tuple(int(v) for v in self.extra_candidate_body_ids))
        object.__setattr__(
            self, "extra_candidate_offsets", tuple(float(v) for v in np.asarray(self.extra_candidate_offsets).reshape(-1))
        )
        if len(self.extra_candidate_offsets) != 3 * len(self.extra_candidate_body_ids):
            raise ValueError("extra_candidate_offsets must hold one (x, y, z) per extra candidate body")
        object.__setattr__(self, "joint_qpos_indices", tuple(int(v) for v in self.joint_qpos_indices))
        object.__setattr__(self, "qpos_template", _qpos_tuple(self.qpos_template))
        object.__setattr__(self, "freejoint_qpos_indices", _tuple_or_none(self.freejoint_qpos_indices))

    @property
    def n_candidates(self) -> int:
        """Contact candidates: the feet, then the extra ones."""
        return len(self.foot_names) + len(self.extra_candidate_body_ids)

    def gravity_array(self) -> jax.Array:
        return jnp.asarray(self.gravity, dtype=self.dtype)

    def qpos_template_array(self) -> jax.Array:
        return jnp.asarray(self.qpos_template, dtype=self.dtype)


if hasattr(jax.tree_util, "register_static"):
    IEKFConfig = jax.tree_util.register_static(IEKFConfig)
else:
    jax.tree_util.register_pytree_node(
        IEKFConfig,
        lambda config: ((), config),
        lambda config, _: config,
    )
