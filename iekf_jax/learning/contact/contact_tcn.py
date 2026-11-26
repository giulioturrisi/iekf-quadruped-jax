"""Contact module of the CoCo-InEKF (Baumgartner et al., arXiv:2605.15122), with a TCN.

For every contact candidate (the four feet, then the extra candidates: by default the four calf midpoints, or a set
chosen from simulated contacts, see ``iekf_jax/contact_candidates.py``) the network predicts the covariance of the
contact-point velocity in the IMU frame, Sigma = L L^T from the six entries of a lower-triangular L, using only the
recent history of proprioception. The IEKF uses it as the process noise of that contact point: a small covariance
pins the point to the ground, a large one lets it move.

Everything is pure JAX, so the network is trained end to end through the IEKF (``train_contact_tcn.py``) and runs
inside the jitted IEKF step. The same ``contact_module_step`` builds the network input in training and at runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from ...contact_candidates import ContactCandidate, candidates_from_json, candidates_to_json
from ...types import N_CONTACT_CANDIDATES, N_CONTACTS


MODEL_TYPE = "ContactTCN"
CHOLESKY_DIM = 6

# IMU inputs a network can use, all in the IMU frame: gyro, accel (specific force) and projected gravity (the unit
# gravity direction from the orientation of the IMU's own estimator, the AHRS of the robot IMU).
IMU_INPUTS = ("gyro", "accel", "projected_gravity")


@dataclass(frozen=True)
class ContactTCNConfig:
    """Architecture of the TCN: dilated causal convolutions over the feature history."""

    channels: int = 64
    kernel_size: int = 3
    dilations: tuple[int, ...] = (1, 2, 4, 8)
    # Standard deviation of every axis predicted by the untrained network [m/s].
    initial_std: float = 0.1
    # Floor of the Cholesky diagonal, which keeps the covariance positive definite.
    cholesky_eps: float = 1e-4
    # IMU inputs (of IMU_INPUTS), in this order at the start of the features.
    imu_inputs: tuple[str, ...] = ("gyro", "accel")
    # Contact candidates: the four feet, then the extra ones (contact_candidates in the checkpoint metadata).
    n_candidates: int = N_CONTACT_CANDIDATES

    def __post_init__(self) -> None:
        object.__setattr__(self, "dilations", tuple(int(value) for value in self.dilations))
        object.__setattr__(self, "imu_inputs", tuple(str(value) for value in self.imu_inputs))
        object.__setattr__(self, "n_candidates", int(self.n_candidates))
        if self.n_candidates < N_CONTACTS:
            raise ValueError(f"n_candidates must include the {N_CONTACTS} feet, got {self.n_candidates}")
        unknown = set(self.imu_inputs) - set(IMU_INPUTS)
        if unknown or len(set(self.imu_inputs)) != len(self.imu_inputs):
            raise ValueError(f"imu_inputs must be distinct names of {IMU_INPUTS}, got {self.imu_inputs}")

    @property
    def receptive_field(self) -> int:
        """Number of history steps that one prediction depends on."""
        return 1 + (self.kernel_size - 1) * sum(self.dilations)

    @property
    def feature_dim(self) -> int:
        """Size of the per-step features (see ``step_features``)."""
        return 3 * len(self.imu_inputs) + 3 * 12 + 2 * 3 * self.n_candidates

    @property
    def output_dim(self) -> int:
        """Network outputs: the Cholesky entries of every candidate."""
        return self.n_candidates * CHOLESKY_DIM


# Size of the per-step features with the default inputs.
STEP_FEATURE_DIM = ContactTCNConfig().feature_dim


def step_features(
    config: ContactTCNConfig,
    imu: Any,
    projected_gravity: Any,
    joint_positions: Any,
    joint_velocities: Any,
    joint_torques: Any,
    candidate_positions: Any,
    candidate_velocities: Any,
    xp: Any = jnp,
) -> Any:
    """Per-step network input ``[..., feature_dim]``, the same in training and at runtime: the IMU inputs of the
    config, joint positions, velocities and torques in the MJX joint order, and the positions and finite-difference
    velocities of the eight candidates in the IMU frame. ``imu`` is [gyro, accel]; ``projected_gravity`` is only read
    when the config uses it. ``xp`` is ``jnp`` or ``np``."""
    sources = {"gyro": lambda: imu[..., 0:3], "accel": lambda: imu[..., 3:6], "projected_gravity": lambda: projected_gravity}
    if "projected_gravity" in config.imu_inputs and projected_gravity is None:
        raise ValueError("This contact model uses projected gravity: pass the orientation of the IMU")
    flat = lambda array: array.reshape(*array.shape[:-2], -1)  # noqa: E731
    return xp.concatenate(
        [xp.asarray(sources[name]()) for name in config.imu_inputs]
        + [joint_positions, joint_velocities, joint_torques, flat(candidate_positions), flat(candidate_velocities)],
        axis=-1,
    )


def init_params(key: jax.Array, config: ContactTCNConfig, dtype: Any = jnp.float64) -> dict[str, Any]:
    """Random network weights and an identity input normalization (set from the data by the trainer)."""
    keys = jax.random.split(key, len(config.dilations) + 2)

    def dense(key: jax.Array, shape: tuple[int, ...], fan_in: int) -> jax.Array:
        return jax.random.normal(key, shape, dtype) * jnp.sqrt(2.0 / fan_in).astype(dtype)

    # Start from the same small covariance for every candidate and axis: softplus(bias) = initial_std.
    output_bias = jnp.zeros((config.n_candidates, CHOLESKY_DIM), dtype)
    diagonal_bias = jnp.log(jnp.expm1(jnp.asarray(config.initial_std - config.cholesky_eps, dtype)))
    output_bias = output_bias.at[:, (0, 2, 5)].set(diagonal_bias).reshape(-1)
    output_w = 0.01 * dense(keys[-1], (config.channels, config.n_candidates * CHOLESKY_DIM), config.channels)
    return {
        "normalization": {"mean": jnp.zeros(config.feature_dim, dtype), "std": jnp.ones(config.feature_dim, dtype)},
        "network": {
            "input": {
                "w": dense(keys[0], (config.feature_dim, config.channels), config.feature_dim),
                "b": jnp.zeros(config.channels, dtype),
            },
            "blocks": [
                {
                    "w": dense(key, (config.kernel_size, config.channels, config.channels), config.kernel_size * config.channels),
                    "b": jnp.zeros(config.channels, dtype),
                }
                for key in keys[1:-1]
            ],
            # Small output weights: the first predictions stay close to the initial covariance.
            "output": {"w": output_w, "b": output_bias},
        },
    }


def cholesky_covariance(raw: jax.Array, eps: float) -> jax.Array:
    """Covariances ``[..., 3, 3]`` = L L^T from six raw entries ``[..., 6]`` of the lower-triangular L; a softplus
    keeps the diagonal of L positive."""
    diagonal = jax.nn.softplus(raw[..., (0, 2, 5)]) + eps
    zero = jnp.zeros_like(raw[..., 0])
    lower = jnp.stack(
        (
            jnp.stack((diagonal[..., 0], zero, zero), axis=-1),
            jnp.stack((raw[..., 1], diagonal[..., 1], zero), axis=-1),
            jnp.stack((raw[..., 3], raw[..., 4], diagonal[..., 2]), axis=-1),
        ),
        axis=-2,
    )
    return lower @ jnp.swapaxes(lower, -1, -2)


def contact_covariance(params: dict[str, Any], config: ContactTCNConfig, window: jax.Array) -> jax.Array:
    """Velocity covariance ``[n, 3, 3]`` (IMU frame) of the candidates from the feature window
    ``[receptive_field, F]``.

    Each block is a dilated convolution without padding plus a residual connection, so the window shrinks to the
    single, most recent output.
    """
    network = params["network"]
    x = (window - params["normalization"]["mean"]) / params["normalization"]["std"]
    x = jax.nn.relu(x @ network["input"]["w"] + network["input"]["b"])
    for block, dilation in zip(network["blocks"], config.dilations):
        span = (config.kernel_size - 1) * dilation
        length = x.shape[0] - span
        convolution = sum(x[tap * dilation : tap * dilation + length] @ block["w"][tap] for tap in range(config.kernel_size))
        x = x[span:] + jax.nn.relu(convolution + block["b"])
    raw = x[-1] @ network["output"]["w"] + network["output"]["b"]
    return cholesky_covariance(raw.reshape(config.n_candidates, CHOLESKY_DIM), config.cholesky_eps)


class ContactHistory(NamedTuple):
    """Network input history of one robot."""

    window: jax.Array  # features of the last receptive_field history steps [R, F], oldest first
    candidate_positions: jax.Array  # candidate positions at the last history step [n, 3]
    time_since_step: jax.Array  # time since the last history step [s], for the candidate velocities
    clock: jax.Array  # time accumulated towards the next history step [s]
    started: jax.Array  # whether the window holds data of the current episode
    covariance: jax.Array  # last predicted covariance [n, 3, 3]


def init_contact_history(config: ContactTCNConfig, dtype: Any = jnp.float64) -> ContactHistory:
    """An empty history: the next call to ``contact_module_step`` starts a new one."""
    return ContactHistory(
        window=jnp.zeros((config.receptive_field, config.feature_dim), dtype),
        candidate_positions=jnp.zeros((config.n_candidates, 3), dtype),
        time_since_step=jnp.zeros((), dtype),
        clock=jnp.zeros((), dtype),
        started=jnp.zeros((), bool),
        covariance=jnp.zeros((config.n_candidates, 3, 3), dtype),
    )


def contact_module_step(
    params: dict[str, Any],
    config: ContactTCNConfig,
    step_dt: float,
    history: ContactHistory,
    imu: jax.Array,
    joint_positions: jax.Array,
    joint_velocities: jax.Array,
    joint_torques: jax.Array,
    candidate_positions: jax.Array,
    dt: jax.Array,
    projected_gravity: jax.Array | None = None,
) -> tuple[ContactHistory, jax.Array]:
    """Add the current readings of one robot to its history and return the candidate covariances ``[n, 3, 3]``.

    ``projected_gravity`` (unit gravity direction in the IMU frame, from the IMU's own orientation estimate) is needed
    when the config has it among its ``imu_inputs``.

    The history advances once per ``step_dt``, the step of the training data: called at that rate (the robot runs the
    IEKF at the rate of the dataset) every call advances it, despite the jitter of the timer; called k times faster,
    every k-th call does, and the calls in between return the last covariance. A new history starts filled with its
    first step, and the candidate velocities are finite differences over the time since the last history step (zero
    at the first step).
    """
    dtype = history.window.dtype
    dt = jnp.asarray(dt, dtype)
    time_since_step = history.time_since_step + dt
    # Advance once half a step has accumulated, then count one full step: at the training rate a call that comes a
    # little early still advances, and the history keeps the training step on average.
    clock = history.clock + dt
    advance = jnp.logical_or(~history.started, clock >= (0.5 - 1e-6) * step_dt)

    candidate_positions = jnp.asarray(candidate_positions, dtype)
    candidate_velocities = jnp.where(
        history.started,
        (candidate_positions - history.candidate_positions) / jnp.maximum(time_since_step, 1e-6),
        jnp.zeros_like(candidate_positions),
    )
    features = step_features(
        config,
        jnp.asarray(imu, dtype),
        None if projected_gravity is None else jnp.asarray(projected_gravity, dtype),
        jnp.asarray(joint_positions, dtype),
        jnp.asarray(joint_velocities, dtype),
        jnp.asarray(joint_torques, dtype),
        candidate_positions,
        candidate_velocities,
    )
    shifted = jnp.where(
        history.started,
        jnp.concatenate((history.window[1:], features[None]), axis=0),
        jnp.broadcast_to(features, history.window.shape),
    )
    window = jnp.where(advance, shifted, history.window)
    covariance = jnp.where(advance, contact_covariance(params, config, window), history.covariance)
    history = ContactHistory(
        window=window,
        candidate_positions=jnp.where(advance, candidate_positions, history.candidate_positions),
        time_since_step=jnp.where(advance, jnp.zeros_like(time_since_step), time_since_step),
        clock=jnp.where(~history.started, jnp.zeros_like(clock), jnp.where(advance, clock - step_dt, clock)),
        started=jnp.ones((), bool),
        covariance=covariance,
    )
    return history, covariance


def checkpoint_candidates(metadata: dict[str, Any]) -> tuple[ContactCandidate, ...] | None:
    """The extra contact candidates of a checkpoint (after the feet), None for the default ones (calf midpoints)."""
    values = metadata.get("contact_candidates")
    return None if values is None else candidates_from_json(values)


def save_contact_tcn(
    path: str | Path,
    params: dict[str, Any],
    config: ContactTCNConfig,
    metadata: dict[str, Any],
    contact_candidates: tuple[ContactCandidate, ...] | None = None,
) -> None:
    """Save weights, normalization and architecture to an ``.npz`` file (``metadata`` must be JSON-serializable).

    ``contact_candidates`` are the extra candidates the model was trained with (None: the default calf midpoints, or
    those of ``metadata`` when it is the header of a loaded checkpoint); there must be ``config.n_candidates - 4``."""
    if contact_candidates is None:
        contact_candidates = checkpoint_candidates(metadata)
    n_extra = config.n_candidates - N_CONTACTS
    if contact_candidates is None and config.n_candidates != N_CONTACT_CANDIDATES:
        raise ValueError(f"A model with {config.n_candidates} candidates needs its contact_candidates")
    if contact_candidates is not None and len(contact_candidates) != n_extra:
        raise ValueError(f"{len(contact_candidates)} extra contact candidates for n_candidates={config.n_candidates}")
    leaves, _ = jax.tree_util.tree_flatten_with_path(params)
    arrays = {jax.tree_util.keystr(key): np.asarray(value) for key, value in leaves}
    # The architecture is always that of ``config``, also when ``metadata`` is the header of a loaded checkpoint.
    header = {**metadata, "model_type": MODEL_TYPE, "config": asdict(config)}
    header["contact_candidates"] = None if contact_candidates is None else candidates_to_json(contact_candidates)
    with open(path, "wb") as file:
        np.savez(file, __metadata__=np.asarray(json.dumps(header)), **arrays)


def load_contact_tcn(path: str | Path, dtype: Any = jnp.float64) -> tuple[dict[str, Any], ContactTCNConfig, dict[str, Any]]:
    """Load a checkpoint written by ``save_contact_tcn``: parameters, architecture and metadata."""
    with np.load(path, allow_pickle=False) as file:
        metadata = json.loads(str(file["__metadata__"]))
        if metadata.get("model_type") != MODEL_TYPE:
            raise ValueError(f"{path}: expected model_type={MODEL_TYPE!r}, got {metadata.get('model_type')!r}")
        # Checkpoints without imu_inputs use the default ones (gyro, accel), without n_candidates the eight default
        # candidates. Older checkpoints carry predict_velocity: only those without contact velocities load.
        config_values = dict(metadata["config"])
        if config_values.pop("predict_velocity", False):
            raise ValueError(f"{path}: a contact velocity model (predict_velocity), no longer supported")
        config = ContactTCNConfig(**config_values)
        template = init_params(jax.random.PRNGKey(0), config, dtype)
        leaves, treedef = jax.tree_util.tree_flatten_with_path(template)
        params = jax.tree_util.tree_unflatten(
            treedef, [jnp.asarray(file[jax.tree_util.keystr(key)], dtype) for key, _ in leaves]
        )
    return params, config, metadata
