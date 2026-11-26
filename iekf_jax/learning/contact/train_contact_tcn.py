"""Train the CoCo-InEKF contact module end to end through the differentiable IEKF (arXiv:2605.15122, Fig. 2).

The datasets of ``collect_dataset.py --collect_contact`` are replayed: in every env the IEKF runs on the recorded
sensors, with the contact covariances predicted by the TCN, and the loss is the error of the estimated body-frame
velocity, ||R^T v - R_gt^T v_gt||^2, averaged over time and envs (Eq. 9). The IEKF estimates the IMU frame, so the
target is the velocity of the IMU (``gt_state.imu_linear_velocity_b``; datasets without it fall back to the base
centre of mass). As on the robot, the IEKF compensates the rolling of the spherical feet. The gradient flows back through the IEKF to
the network over windows of ``--window`` steps (truncated backpropagation through time). As in the paper, the IEKF
state is carried from one window to the next, and every filter starts from the ground truth at the start of an episode.

The IEKF uses the noise and initial standard deviations of ``deploy/config.py``, the same as on the robot, and they
are saved in the checkpoint. ``--noise`` adds the sensor noise of training_noise_std of deploy/config.py to every input (IMU, joints, joint
torques; the contact points follow the noisy joints), drawn anew at every epoch. The validation envs are held out;
their velocity error is reported at every epoch, next to the one of the initial model with ``--init_from`` (a trained
CoCo checkpoint to fine-tune: its weights and input normalization).

``--mask_before_reset S`` leaves out of the loss and of the validation error the last S seconds before every episode
end (a fall: base or hip contact, or a timeout). During a fall the robot touches the ground with bodies that are not
contact candidates, so no contact model can follow it; the filter still runs through these steps.

The contact candidates are the four feet and the four calf midpoints recorded in the dataset, or with
``--contact_candidates`` the extra candidates of a file of ``find_contact_candidates.py`` (points chosen from the
contacts observed in simulation): their positions are then computed from the recorded joint positions, so the same
datasets serve any candidate set. The candidates are saved in the checkpoint, and the estimator uses them.

Example:
    python -m iekf_jax.learning.contact.train_contact_tcn \
        --dataset logs/rsl_rl/<experiment>/<run>/state_estimation_model_<iteration>.pt
"""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from typing import Any, NamedTuple

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from deploy import config as deploy_config
from iekf_jax import IEKFNoise, iekf_math
from iekf_jax.contact_candidates import ContactCandidate, load_candidates
from iekf_jax.learning.contact.contact_tcn import (
    IMU_INPUTS,
    ContactHistory,
    ContactTCNConfig,
    contact_module_step,
    init_contact_history,
    checkpoint_candidates,
    init_params,
    load_contact_tcn,
    save_contact_tcn,
    step_features,
)
from iekf_jax.mjx_kinematics import (
    contact_candidate_positions_body_mjx,
    foot_angular_velocities_body_mjx,
    load_mjx_kinematics,
)
from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES, N_CONTACTS


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the CoCo-InEKF contact TCN through the differentiable IEKF.")
    parser.add_argument("--dataset", nargs="+", required=True, help="Datasets of collect_dataset.py --collect_contact.")
    parser.add_argument("--output", default=None, help="Checkpoint path. Defaults to contact_tcn.npz next to the first dataset.")
    parser.add_argument("--epochs", type=int, default=10, help="Passes over the datasets.")
    parser.add_argument("--window", type=int, default=128, help="Steps of backpropagation through the IEKF (L in the paper).")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0, help="Gradient clipping, for stable BPTT.")
    parser.add_argument("--channels", type=int, default=64)
    parser.add_argument("--kernel_size", type=int, default=3)
    parser.add_argument("--dilations", default="1,2,4,8", help="One dilated convolution per value.")
    parser.add_argument("--val_fraction", type=float, default=0.1, help="Fraction of the envs held out for validation.")
    parser.add_argument(
        "--imu_inputs",
        default="gyro,accel",
        help=f"IMU inputs of the network, comma separated, of {IMU_INPUTS}. projected_gravity is the gravity direction "
        "from the orientation of the IMU (imu.projected_gravity of the dataset; the IMU's own estimate on the robot).",
    )
    parser.add_argument(
        "--noise",
        action="store_true",
        help="Sensor noise of training_noise_std of deploy/config.py on every input, drawn anew at every epoch (a fixed draw for validation).",
    )
    parser.add_argument(
        "--save_last",
        action="store_true",
        help="Save the checkpoint of every epoch (the last one stays), not the one of the lowest validation velocity "
        "error.",
    )
    parser.add_argument(
        "--mask_before_reset",
        type=float,
        default=0.0,
        help="Leave out of the loss and of the validation error the last seconds before every episode end (falls). "
        "0: every step counts.",
    )
    parser.add_argument(
        "--init_from",
        default=None,
        help="Start from this checkpoint (weights, input normalization and architecture; the architecture arguments "
        "are ignored).",
    )
    parser.add_argument(
        "--contact_candidates",
        default=None,
        help="Extra contact candidates after the feet, a JSON file of find_contact_candidates.py (default: the four "
        "calf midpoints of the dataset, or the candidates of --init_from).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mjx_model_path",
        default=None,
        help="MuJoCo XML of the robot (rolling-foot compensation). Defaults to the robot selected in deploy/config.py.",
    )
    return parser.parse_args()


class Sequences(NamedTuple):
    """Recorded rollouts of a set of envs, time-major ``[T, E, ...]``."""

    imu: np.ndarray  # [gyro, accel] in the IMU frame
    joint_positions: np.ndarray  # MJX joint order
    joint_velocities: np.ndarray
    joint_torques: np.ndarray
    projected_gravity: np.ndarray  # unit gravity direction in the IMU frame
    candidate_positions: np.ndarray  # [T, E, n, 3] in the IMU frame: the feet, then the extra candidates
    foot_angular_velocities: np.ndarray  # [T, E, 4, 3] relative to the IMU frame, for the rolling compensation
    contact_flags: np.ndarray  # debounced foot contacts of the simulator contact sensor [T, E, 4]
    episode_start: np.ndarray  # the row is the first of an episode (or of the dataset)
    gt_position: np.ndarray  # relative to the episode start, like the IEKF odometry
    gt_quat_wxyz: np.ndarray
    gt_velocity_body: np.ndarray  # velocity of the IMU in the IMU frame, the target of the loss
    # --mask_before_reset: 1 where the step counts in the loss and the validation error, 0 in the last seconds before
    # an episode end [T, E]. None: every step counts.
    loss_weight: np.ndarray | None = None


def _foot_angular_velocities(model_path: str, joint_positions: np.ndarray, joint_velocities: np.ndarray) -> np.ndarray:
    """Foot angular velocities relative to the IMU frame ``[..., 4, 3]``, with the kinematics of the IEKF."""
    kinematics = load_mjx_kinematics(model_path, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, dtype=jnp.float64)
    function = jax.jit(
        jax.vmap(partial(foot_angular_velocities_body_mjx, kinematics.mjx_model, kinematics.mjx_data, kinematics.config))
    )
    positions = joint_positions.reshape(-1, joint_positions.shape[-1])
    velocities = joint_velocities.reshape(-1, joint_velocities.shape[-1])
    chunk = 65536
    result = np.concatenate(
        [np.asarray(function(positions[i : i + chunk], velocities[i : i + chunk])) for i in range(0, len(positions), chunk)]
    )
    return result.reshape(*joint_positions.shape[:-1], 4, 3)


def candidate_positions(
    model_path: str, joint_positions: np.ndarray, extra_candidates: tuple[ContactCandidate, ...] | None = None
) -> np.ndarray:
    """Positions ``[..., n, 3]`` of the contact candidates in the IMU frame from the joint positions ``[..., 12]``: the
    feet, then ``extra_candidates`` (default: the calf midpoints)."""
    kinematics = load_mjx_kinematics(
        model_path, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, extra_candidates=extra_candidates, dtype=jnp.float64
    )
    positions = jax.jit(
        jax.vmap(partial(contact_candidate_positions_body_mjx, kinematics.mjx_model, kinematics.mjx_data, kinematics.config))
    )
    flat = joint_positions.reshape(-1, joint_positions.shape[-1])
    candidates = np.concatenate([np.asarray(positions(flat[i : i + 65536])) for i in range(0, len(flat), 65536)])
    return candidates.reshape(*joint_positions.shape[:-1], kinematics.config.n_candidates, 3)


# Sensor noise -----------------------------------------------------------------------------------------------------
def _noisy(values: np.ndarray, episode: np.ndarray, std: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """``values [T, E, ...]`` with white noise on every reading and one bias per (env, episode)."""
    white, bias = std
    biases = rng.normal(0.0, bias, size=(episode.max() + 1, values.shape[1]) + values.shape[2:])
    env = np.broadcast_to(np.arange(values.shape[1]), episode.shape)
    return values + rng.normal(0.0, white, size=values.shape) + biases[episode, env]


def add_sensor_noise(
    seq: Sequences, model_path: str, seed: int, extra_candidates: tuple[ContactCandidate, ...] | None = None
) -> Sequences:
    """The sequences with the proprioceptive noise of training_noise_std of deploy/config.py, and the contact points (the feet and
    ``extra_candidates``, default the calf midpoints) and foot angular velocities recomputed from the noisy joints."""
    rng = np.random.default_rng(seed)
    episode = np.cumsum(seq.episode_start, axis=0) - 1
    std = deploy_config.training_noise_std
    imu = np.concatenate(
        (_noisy(seq.imu[..., 0:3], episode, std["gyro"], rng), _noisy(seq.imu[..., 3:6], episode, std["accel"], rng)), axis=-1
    )
    joint_positions = _noisy(seq.joint_positions, episode, std["joint_positions"], rng)
    joint_velocities = _noisy(seq.joint_velocities, episode, std["joint_velocities"], rng)
    return seq._replace(
        imu=imu,
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        joint_torques=_noisy(seq.joint_torques, episode, std["tau_est"], rng),
        projected_gravity=_noisy(seq.projected_gravity, episode, std["projected_gravity"], rng),
        candidate_positions=candidate_positions(model_path, joint_positions, extra_candidates),
        foot_angular_velocities=_foot_angular_velocities(model_path, joint_positions, joint_velocities),
    )


def _weights_before_reset(dones: np.ndarray, window: int) -> np.ndarray:
    """``[T, E]`` float weights: 0 in the last ``window`` steps of every episode that ends (``dones``), not across the
    previous episode end; 1 elsewhere."""
    weight = np.ones(dones.shape, dtype=np.float64)
    for t, env in zip(*np.nonzero(dones)):
        start = max(0, t + 1 - window)
        previous = np.flatnonzero(dones[start:t, env])
        if previous.size:
            start += previous[-1] + 1
        weight[start : t + 1, env] = 0.0
    return weight


def _load_dataset(
    path: str,
    val_fraction: float,
    rng: np.random.Generator,
    model_path: str,
    extra_candidates: tuple[ContactCandidate, ...] | None = None,
    mask_before_reset: float = 0.0,
) -> tuple[Sequences, Sequences, float]:
    """Training and validation envs of one dataset, and its step. The rows are one block of num_envs per step.

    The candidate positions are those recorded (feet and calf midpoints), or with ``extra_candidates`` computed from
    the recorded joint positions. With ``mask_before_reset`` > 0 the sequences hold a ``loss_weight`` that is 0 in the
    last ``mask_before_reset`` seconds before every episode end."""
    payload = torch.load(path, map_location="cpu")
    metadata = payload["metadata"]
    if "contact" not in payload:
        raise ValueError(f"{path}: collected without --collect_contact, it has no contact-candidate inputs")
    num_envs = int(metadata["num_envs"])
    num_steps = payload["env_ids"].shape[0] // num_envs

    def steps(value: torch.Tensor) -> np.ndarray:
        return value[: num_steps * num_envs].reshape(num_steps, num_envs, *value.shape[1:]).numpy()

    if not np.array_equal(steps(payload["env_ids"]), np.broadcast_to(np.arange(num_envs), (num_steps, num_envs))):
        raise ValueError(f"{path}: rows are not one block of num_envs rows per step")
    # A row starts an episode when the previous row of the same env ended one.
    dones = steps(payload["dones"]).astype(bool)
    episode_start = np.ones_like(dones)
    episode_start[1:] = dones[:-1]

    gt_quat_wxyz = steps(payload["gt_state"]["quat_wxyz"])
    if "imu_linear_velocity_b" in payload["gt_state"]:
        gt_velocity_body = steps(payload["gt_state"]["imu_linear_velocity_b"])
    else:
        print(f"[WARNING] {path}: no IMU velocity, the loss uses the velocity of the base centre of mass")
        rotation = Rotation.from_quat(np.roll(gt_quat_wxyz.reshape(-1, 4), -1, axis=-1)).as_matrix()
        world = steps(payload["gt_state"]["linear_velocity"]).reshape(-1, 3)
        gt_velocity_body = np.einsum("nji,nj->ni", rotation, world).reshape(gt_quat_wxyz.shape[:-1] + (3,))
    joint_positions = steps(payload["joint_state"]["position"])
    joint_velocities = steps(payload["joint_state"]["velocity"])
    sequences = Sequences(
        imu=np.concatenate((steps(payload["imu"]["gyro"]), steps(payload["imu"]["accel"])), axis=-1),
        joint_positions=joint_positions,
        joint_velocities=joint_velocities,
        joint_torques=steps(payload["contact"]["joint_torque"]),
        projected_gravity=steps(payload["imu"]["projected_gravity"]),
        candidate_positions=steps(payload["contact"]["candidate_positions"])
        if extra_candidates is None
        else candidate_positions(model_path, joint_positions, extra_candidates),
        foot_angular_velocities=_foot_angular_velocities(model_path, joint_positions, joint_velocities),
        contact_flags=steps(payload["contact"]["flags"]).astype(bool),
        episode_start=episode_start,
        gt_position=steps(payload["gt_state"]["position"]),
        gt_quat_wxyz=gt_quat_wxyz,
        gt_velocity_body=gt_velocity_body,
    )
    if mask_before_reset > 0.0:
        sequences = sequences._replace(loss_weight=_weights_before_reset(dones, round(mask_before_reset / float(metadata["step_dt"]))))
    # val_fraction 0 keeps every env for training (an evaluation replays them all).
    val_envs = np.zeros(num_envs, dtype=bool)
    val_envs[rng.permutation(num_envs)[: max(1, round(val_fraction * num_envs)) if val_fraction > 0 else 0]] = True
    split = lambda envs: Sequences(*(None if array is None else array[:, envs] for array in sequences))  # noqa: E731
    return split(~val_envs), split(val_envs), float(metadata["step_dt"])


def _feature_statistics(
    sequences: list[Sequences], step_dt: float, config: ContactTCNConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the network input features over the training data."""
    features = []
    for seq in sequences:
        velocities = np.zeros_like(seq.candidate_positions)
        velocities[1:] = (seq.candidate_positions[1:] - seq.candidate_positions[:-1]) / step_dt
        velocities[seq.episode_start] = 0.0
        features.append(
            step_features(
                config,
                seq.imu,
                seq.projected_gravity,
                seq.joint_positions,
                seq.joint_velocities,
                seq.joint_torques,
                seq.candidate_positions,
                velocities,
                xp=np,
            ).reshape(-1, config.feature_dim)
        )
    features = np.concatenate(features)
    return features.mean(axis=0), np.maximum(features.std(axis=0), 1e-6)


class Replay:
    """The IEKF of one env replayed on recorded data, with the contact covariances of CoCo."""

    def __init__(self, config: ContactTCNConfig, step_dt: float, model_path: str):
        self.config = config
        self.step_dt = step_dt
        self.noise = IEKFNoise.from_std(deploy_config.iekf_noise_std, jnp.float64)
        self.initial_std = deploy_config.iekf_initial_std
        kinematics = load_mjx_kinematics(model_path, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, dtype=jnp.float64)
        self.gravity = kinematics.config.gravity_array()
        self.foot_radius = kinematics.config.foot_radius
        self.kin_cov = jnp.broadcast_to(self.noise.default_kinematic, (config.n_candidates, 3, 3))

    def initial_carry(self) -> tuple[iekf_math.IEKFState, ContactHistory]:
        return iekf_math.init_state(jnp.float64, n_candidates=self.config.n_candidates), init_contact_history(self.config)

    def step(self, params: dict[str, Any], carry, inputs) -> tuple[Any, jax.Array]:
        """One step: reset at an episode start, predict the covariances (CoCo) and run the IEKF.

        Returns the new carry and the squared error of the body-frame velocity.
        """
        state, history = carry
        gt_rotation = iekf_math.quat_wxyz_to_rot(inputs.gt_quat_wxyz, jnp.float64)
        # Every filter starts from the ground truth at the start of an episode.
        fresh = iekf_math.init_state(
            jnp.float64,
            position=inputs.gt_position,
            orientation_wxyz=inputs.gt_quat_wxyz,
            linear_velocity=gt_rotation @ inputs.gt_velocity_body,
            initial_std=self.initial_std,
            n_candidates=self.config.n_candidates,
        )
        reset = lambda old, new: jnp.where(inputs.episode_start, new, old)  # noqa: E731
        state = jax.tree_util.tree_map(reset, state, fresh)
        history = jax.tree_util.tree_map(reset, history, init_contact_history(self.config))

        # CoCo keeps every candidate active; the covariance decides how much each one may move.
        history, covariance = contact_module_step(
            params,
            self.config,
            self.step_dt,
            history,
            inputs.imu,
            inputs.joint_positions,
            inputs.joint_velocities,
            inputs.joint_torques,
            inputs.candidate_positions,
            self.step_dt,
            inputs.projected_gravity,
        )
        flags = jnp.ones(self.config.n_candidates, bool)
        state = iekf_math.step(
            state,
            inputs.imu,
            inputs.candidate_positions,
            flags,
            self.step_dt,
            self.noise,
            self.gravity,
            self.kin_cov,
            covariance,
            inputs.foot_angular_velocities,
            self.foot_radius,
        )
        velocity_error = state.R.T @ state.v - inputs.gt_velocity_body
        return (state, history), jnp.sum(velocity_error**2)

    def rollout(self, params, carry, sequences: Sequences) -> tuple[Any, jax.Array]:
        """Run all the envs of ``sequences`` (``[T, E, ...]``); returns the final carry and the errors ``[T, E]``."""

        # Rematerialize each step in the backward pass: only the carry of every step is kept in memory.
        step = jax.checkpoint(self.step)

        def env_rollout(carry, env_inputs):
            return jax.lax.scan(lambda carry, inputs: step(params, carry, inputs), carry, env_inputs)

        return jax.vmap(env_rollout, in_axes=(0, 1), out_axes=(0, 1))(carry, sequences)


def _clip_and_adam(params, grads, moments, step: int, lr: float, max_grad_norm: float):
    """Gradient clipping by global norm followed by an Adam update."""
    norm = jnp.sqrt(sum(jnp.sum(g**2) for g in jax.tree_util.tree_leaves(grads)))
    grads = jax.tree_util.tree_map(lambda g: g * jnp.minimum(1.0, max_grad_norm / (norm + 1e-12)), grads)
    first, second = moments
    first = jax.tree_util.tree_map(lambda m, g: 0.9 * m + 0.1 * g, first, grads)
    second = jax.tree_util.tree_map(lambda v, g: 0.999 * v + 0.001 * g**2, second, grads)
    scale = lr * jnp.sqrt(1.0 - 0.999**step) / (1.0 - 0.9**step)
    params = jax.tree_util.tree_map(lambda p, m, v: p - scale * m / (jnp.sqrt(v) + 1e-8), params, first, second)
    return params, (first, second), norm


def main() -> None:
    args = _parse_args()
    rng = np.random.default_rng(args.seed)
    initial = None
    extra_candidates = None if args.contact_candidates is None else load_candidates(args.contact_candidates)
    if args.init_from is not None:
        initial_params, config, initial_metadata = load_contact_tcn(args.init_from)
        # The network has outputs per candidate: a checkpoint is fine-tuned with its own candidates.
        initial_candidates = checkpoint_candidates(initial_metadata)
        if args.contact_candidates is not None and initial_candidates != extra_candidates:
            raise ValueError(f"--contact_candidates differ from the candidates of {args.init_from}")
        extra_candidates = initial_candidates
        initial = (initial_params, initial_metadata)
    else:
        config = ContactTCNConfig(
            channels=args.channels,
            kernel_size=args.kernel_size,
            dilations=tuple(int(value) for value in args.dilations.split(",")),
            imu_inputs=tuple(name.strip() for name in args.imu_inputs.split(",")),
            n_candidates=N_CONTACTS + (4 if extra_candidates is None else len(extra_candidates)),
        )

    train, val, step_dts = [], [], []
    model_path = args.mjx_model_path or str(
        deploy_config.PROJECT_ROOT / "robot_model" / deploy_config.robot / f"{deploy_config.robot}.xml"
    )
    for path in args.dataset:
        train_seq, val_seq, step_dt = _load_dataset(
            path,
            args.val_fraction,
            rng,
            model_path,
            extra_candidates,
            mask_before_reset=args.mask_before_reset,
        )
        train.append(train_seq)
        val.append(val_seq)
        step_dts.append(step_dt)
    if max(step_dts) - min(step_dts) > 1e-9:
        raise ValueError(f"The datasets have different steps: {step_dts}")
    step_dt = step_dts[0]
    if initial is not None and abs(float(initial[1]["step_dt"]) - step_dt) > 1e-9:
        raise ValueError(f"{args.init_from} was trained with step {initial[1]['step_dt']}, the datasets have {step_dt}")
    print(
        f"[INFO] {sum(seq.imu.shape[0] * seq.imu.shape[1] for seq in train)} training and "
        f"{sum(seq.imu.shape[0] * seq.imu.shape[1] for seq in val)} validation env-steps; receptive field "
        f"{config.receptive_field} steps ({config.receptive_field * step_dt:.2f} s); window {args.window} steps; "
        f"IMU inputs {', '.join(config.imu_inputs)}; sensor noise {'training_noise_std of deploy/config.py' if args.noise else 'off'}"
        + (f"; from {args.init_from}" if initial is not None else "")
        + (f"; last {args.mask_before_reset:g} s before every reset out of the loss" if args.mask_before_reset > 0 else "")
        + f"; {config.n_candidates} contact candidates ("
        + ("feet and calf midpoints" if extra_candidates is None else "feet, " + ", ".join(c.name for c in extra_candidates))
        + ")"
    )
    # With noise, the training sequences get a new draw at every epoch and the validation ones a fixed draw.
    noisy_train = lambda epoch: [  # noqa: E731
        add_sensor_noise(seq, model_path, args.seed + 1000 * epoch + index, extra_candidates) if args.noise else seq
        for index, seq in enumerate(train)
    ]
    if args.noise:
        val = [add_sensor_noise(seq, model_path, args.seed + 999 + index, extra_candidates) for index, seq in enumerate(val)]

    epoch_train = noisy_train(1)
    if initial is None:
        params = init_params(jax.random.PRNGKey(args.seed), config)
        mean, std = _feature_statistics(epoch_train, step_dt, config)
        params["normalization"] = {"mean": jnp.asarray(mean), "std": jnp.asarray(std)}
    else:
        # The input normalization of the checkpoint, so the training starts from exactly its filter.
        params = initial[0]
    replay = Replay(config, step_dt, model_path)

    def loss_fn(network, normalization, carry, chunk):
        carry, errors = replay.rollout({"network": network, "normalization": normalization}, carry, chunk)
        if chunk.loss_weight is not None:
            # Weighted mean: the steps before a reset do not count (normalized by the steps that count).
            count = jnp.maximum(jnp.sum(chunk.loss_weight), 1.0) / chunk.loss_weight.size
            errors = errors * chunk.loss_weight / count
        return jnp.mean(errors), carry

    @jax.jit
    def train_step(network, normalization, moments, step, carry, chunk):
        (loss, carry), grads = jax.value_and_grad(loss_fn, has_aux=True)(network, normalization, carry, chunk)
        network, moments, grad_norm = _clip_and_adam(network, grads, moments, step, args.lr, args.max_grad_norm)
        # Truncated BPTT: the next window starts from this state without differentiating through it.
        return network, moments, jax.lax.stop_gradient(carry), loss, grad_norm

    @jax.jit
    def evaluate(params, sequences):
        num_envs = sequences.imu.shape[1]
        carry = jax.vmap(lambda _: replay.initial_carry())(jnp.arange(num_envs))
        return replay.rollout(params, carry, sequences)[1]

    def rmse(errors: list[jax.Array]) -> float:
        """RMS over the validation steps that count (``loss_weight``, all without --mask_before_reset)."""
        values = np.concatenate([np.asarray(e).reshape(-1) for e in errors])
        weights = np.concatenate(
            [np.ones(np.size(e)) if seq.loss_weight is None else seq.loss_weight.reshape(-1) for e, seq in zip(errors, val)]
        )
        return float(np.sqrt(np.sum(values * weights) / max(np.sum(weights), 1.0)))

    val_jax = [jax.tree_util.tree_map(jnp.asarray, seq) for seq in val]
    initial_rmse = None
    if initial is not None:
        initial_rmse = rmse([evaluate(params, seq) for seq in val_jax])
        print(f"[INFO] Initial model ({args.init_from}) body-velocity RMSE on validation: {initial_rmse:.4f} m/s")

    output = Path(args.output) if args.output else Path(args.dataset[0]).with_name("contact_tcn.npz")
    network = params["network"]
    moments = (jax.tree_util.tree_map(jnp.zeros_like, network), jax.tree_util.tree_map(jnp.zeros_like, network))
    best_rmse = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        losses = []
        if epoch > 1:
            epoch_train = noisy_train(epoch)
        for seq in epoch_train:
            num_envs = seq.imu.shape[1]
            carry = jax.vmap(lambda _: replay.initial_carry())(jnp.arange(num_envs))
            # Windows in time order, so the IEKF state carries over from one window to the next.
            for start in range(0, seq.imu.shape[0] - args.window + 1, args.window):
                chunk = jax.tree_util.tree_map(lambda array: jnp.asarray(array[start : start + args.window]), seq)
                step += 1
                network, moments, carry, loss, grad_norm = train_step(
                    network, params["normalization"], moments, step, carry, chunk
                )
                losses.append(float(loss))
        params = {"network": network, "normalization": params["normalization"]}

        val_rmse = rmse([evaluate(params, seq) for seq in val_jax])
        print(
            f"[epoch {epoch}] train_loss={np.mean(losses):.5f} val_velocity_rmse={val_rmse:.4f} m/s"
            + (f" (initial {initial_rmse:.4f})" if initial_rmse is not None else "")
        )
        # Keep the checkpoint with the lowest validation error (--save_last: the last one).
        if val_rmse < best_rmse or args.save_last:
            best_rmse = val_rmse
            save_contact_tcn(
                output,
                params,
                config,
                {
                    "step_dt": step_dt,
                    "datasets": list(args.dataset),
                    "epoch": epoch,
                    "window": args.window,
                    "val_velocity_rmse": val_rmse,
                    "iekf_noise_std": deploy_config.iekf_noise_std,
                    "iekf_initial_std": deploy_config.iekf_initial_std,
                    "foot_radius": replay.foot_radius,
                    # The sensor noise of the training (training_noise_std of deploy/config.py), None without.
                    "noise": {"training_noise_std": deploy_config.training_noise_std} if args.noise else None,
                    "init_from": args.init_from,
                    "mask_before_reset": args.mask_before_reset,
                    "init_val_velocity_rmse": initial_rmse,
                    "contact_candidates_file": args.contact_candidates,
                },
                contact_candidates=extra_candidates,
            )
            print(f"[INFO] Saved {output}")


if __name__ == "__main__":
    main()
