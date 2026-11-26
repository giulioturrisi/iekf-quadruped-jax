"""Evaluate the state estimators on a held-out dataset, all on the same noisy sensor readings.

Every IEKF variant replays the dataset of ``collect_dataset.py --collect_contact`` as on the robot, from the ground
truth at the start of every episode, with the noise and initial std of deploy/config.py:

    momentum_based_residuals   foot contacts of the momentum observer on the noisy joint torques (realistic)
    learned_contact            CoCo, the contact TCN (--contact_model, default iekf_contact_covariance_model of
                               deploy/config.py)

learned_contact is skipped when its checkpoint does not exist. With ``--noise`` all the inputs get the sensor noise of
training_noise_std of deploy/config.py, with a fixed seed: white noise on every reading and a bias per episode on the IMU, joints and joint
torques. The noisy joint positions also move the contact points.

Metrics, over all the envs and episodes:
    velocity       RMSE of the body-frame velocity of the IMU [m/s] (the CoCo training loss)
    rpe            relative pose error over --rpe_horizons seconds: translation [cm] and yaw [deg]
    contacts       (momentum_based_residuals) agreement of the foot contacts with the simulator ones

Example:
    python -m iekf_jax.learning.evaluate_estimators --dataset logs/coco/coco_test.pt --noise
"""

from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path
import time
from typing import Any

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np

from deploy import config as deploy_config
from iekf_jax import IEKFEstimator, IEKFNoise, iekf_math
from iekf_jax.learning.contact import train_contact_tcn
from iekf_jax.learning.contact.contact_tcn import (
    ContactTCNConfig,
    checkpoint_candidates,
    contact_module_step,
    init_contact_history,
    load_contact_tcn,
)
from iekf_jax.mjx_kinematics import load_mjx_kinematics
from iekf_jax.momentum_based_residuals import init_observer_state, load_observer, update_residual
from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_JOINT_NAMES, N_CONTACT_CANDIDATES

METHODS = ("momentum_based_residuals", "learned_contact")
LEARNED_METHODS = ("learned_contact",)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the state estimators on a held-out dataset.")
    parser.add_argument("--dataset", required=True, help="Dataset of collect_dataset.py --collect_contact.")
    parser.add_argument(
        "--contact_model",
        default=None,
        help="CoCo checkpoint (train_contact_tcn.py). Defaults to iekf_contact_covariance_model of deploy/config.py.",
    )
    parser.add_argument("--methods", default=",".join(METHODS), help=f"Comma-separated IEKF variants of {METHODS}.")
    parser.add_argument("--rpe_horizons", default="1,5", help="Relative pose error horizons [s], comma separated.")
    parser.add_argument("--noise", action="store_true", help="Sensor noise of training_noise_std of deploy/config.py on every input.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the sensor noise.")
    parser.add_argument("--output", default=None, help="JSON results. Defaults to eval_<dataset>.json next to it.")
    return parser.parse_args()


# Replay -----------------------------------------------------------------------------------------------------------
class Replayer:
    """IEKF variants replayed on recorded sequences ``[T, E, ...]``, all envs at once.

    ``contact_models`` maps the learned methods to their checkpoints (only those that are evaluated)."""

    def __init__(self, model_path: str, step_dt: float, contact_models: dict[str, str | Path]):
        self.step_dt = step_dt
        self.model_path = model_path
        self.noise = IEKFNoise.from_std(deploy_config.iekf_noise_std, jnp.float64)
        kinematics = load_mjx_kinematics(model_path, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, dtype=jnp.float64)
        self.gravity = kinematics.config.gravity_array()
        self.foot_radius = kinematics.config.foot_radius
        estimator = IEKFEstimator(num_robots=1, model_path=model_path)
        self.imu_rotation_base = jnp.asarray(estimator.imu_rotation_base)
        self.imu_position_base = jnp.asarray(estimator.imu_position_base)
        self.observer_model, self.observer_config = load_observer(
            model_path,
            gain=deploy_config.momentum_based_residuals_gain,
            contact_force_threshold=deploy_config.momentum_based_residuals_force_threshold,
        )
        self.contact_models = {method: load_contact_tcn(path) for method, path in contact_models.items()}

    def contact_model(self, method: str):
        """(params, config, metadata) of the contact module of a learned ``method``, else None."""
        if method not in LEARNED_METHODS:
            return None
        if method not in self.contact_models:
            raise ValueError(f"{method} needs its contact model")
        return self.contact_models[method]

    def n_candidates(self, method: str) -> int:
        """Contact candidates of the filter of ``method``: those of its contact module, the default ones (feet and
        calf midpoints, the calves inactive) for momentum_based_residuals."""
        model = self.contact_model(method)
        return N_CONTACT_CANDIDATES if model is None else model[1].n_candidates

    def sequences_for(self, method: str, seq):
        """``seq`` with the candidate positions of the contact module of ``method``: recomputed from the joint
        positions when it was trained with its own candidates (``find_contact_candidates.py``), else unchanged."""
        model = self.contact_model(method)
        extra = None if model is None else checkpoint_candidates(model[2])
        if extra is None:
            return seq
        return seq._replace(
            candidate_positions=train_contact_tcn.candidate_positions(self.model_path, np.asarray(seq.joint_positions), extra)
        )

    def _fresh_history(self, method: str):
        model = self.contact_model(method)
        # momentum_based_residuals carries an unused history of the default size, so every carry has the same structure.
        return init_contact_history(ContactTCNConfig() if model is None else model[1])

    def initial_carry(self, method: str, num_envs: int):
        """Filter state, CoCo history and momentum observer of ``num_envs`` envs (reset at the first episode start)."""
        return jax.vmap(
            lambda _: (
                iekf_math.init_state(jnp.float64, n_candidates=self.n_candidates(method)),
                self._fresh_history(method),
                init_observer_state(self.observer_model),
            )
        )(jnp.arange(num_envs))

    def env_step(self, method: str, carry, x):
        """One IEKF step of one env; returns the carry and the foot contacts the filter used."""
        state, history, observer = carry
        n_candidates = self.n_candidates(method)
        # Every filter starts from the true pose of the IMU at the start of an episode (the ground truth is the base
        # pose and the IMU velocity in the IMU frame).
        gt_rotation = iekf_math.quat_wxyz_to_rot(x.gt_quat_wxyz, jnp.float64) @ self.imu_rotation_base
        fresh = iekf_math.init_state(
            jnp.float64,
            position=x.gt_position + iekf_math.quat_wxyz_to_rot(x.gt_quat_wxyz, jnp.float64) @ self.imu_position_base,
            orientation_wxyz=iekf_math.rot_to_quat_wxyz(gt_rotation),
            linear_velocity=gt_rotation @ x.gt_velocity_body,
            initial_std=deploy_config.iekf_initial_std,
            n_candidates=n_candidates,
        )
        reset = lambda old, new: jnp.where(x.episode_start, new, old)  # noqa: E731
        state = jax.tree_util.tree_map(reset, state, fresh)
        history = jax.tree_util.tree_map(reset, history, self._fresh_history(method))
        observer = jax.tree_util.tree_map(reset, observer, init_observer_state(self.observer_model))

        covariance = None
        if method == "momentum_based_residuals":
            # The observer reads the base state of the last filter step, as on the robot.
            rotation = state.R @ self.imu_rotation_base.T
            angular_velocity = self.imu_rotation_base @ (x.imu[0:3] - state.bg)
            velocity = state.v - rotation @ jnp.cross(angular_velocity, self.imu_position_base)
            observer, _, flags = update_residual(
                self.observer_model,
                self.observer_config,
                observer,
                x.joint_positions,
                x.joint_velocities,
                x.joint_torques,
                iekf_math.rot_to_quat_wxyz(rotation),
                velocity,
                angular_velocity,
                self.step_dt,
            )
        else:
            params, config, metadata = self.contact_model(method)
            # CoCo keeps every candidate active; the covariance decides how much each one may move.
            history, covariance = contact_module_step(
                params,
                config,
                float(metadata["step_dt"]),
                history,
                x.imu,
                x.joint_positions,
                x.joint_velocities,
                x.joint_torques,
                x.candidate_positions,
                self.step_dt,
                x.projected_gravity,
            )
            flags = jnp.ones(n_candidates, bool)
        state = iekf_math.step(
            state,
            x.imu,
            x.candidate_positions,
            flags,
            self.step_dt,
            self.noise,
            self.gravity,
            jnp.broadcast_to(self.noise.default_kinematic, (n_candidates, 3, 3)),
            covariance,
            x.foot_angular_velocities,
            self.foot_radius,
        )
        used_contacts = jnp.zeros(4, bool) if method in LEARNED_METHODS else jnp.asarray(flags)[:4]
        return (state, history, observer), used_contacts

    def rollout(self, method: str, seq) -> tuple[np.ndarray, ...]:
        """Estimated IMU rotation [T, E, 3, 3], position, velocity [T, E, 3] and the foot contacts the filter used."""
        seq = self.sequences_for(method, seq)

        def time_step(carry, x):
            carry, used_contacts = jax.vmap(partial(self.env_step, method))(carry, x)
            state = carry[0]
            return carry, (state.R, state.p, state.v, used_contacts)

        carry = self.initial_carry(method, seq.imu.shape[1])
        _, outputs = jax.jit(lambda c, xs: jax.lax.scan(time_step, c, xs))(carry, jax.tree_util.tree_map(jnp.asarray, seq))
        return tuple(np.asarray(value) for value in outputs)


# Metrics ----------------------------------------------------------------------------------------------------------
def _yaw(rotation: np.ndarray) -> np.ndarray:
    return np.arctan2(rotation[..., 1, 0], rotation[..., 0, 0])


def _wrap(angle: np.ndarray) -> np.ndarray:
    return (angle + np.pi) % (2.0 * np.pi) - np.pi


def _relative_pose_error(R_est, p_est, R_gt, p_gt, episode, horizon_steps: int, every: int) -> tuple[float, float]:
    """RMSE of the relative translation (in the frame at the start) [m] and of the relative yaw [rad] over
    ``horizon_steps``, from every ``every`` steps within an episode."""
    start = np.arange(0, R_est.shape[0] - horizon_steps, every)
    end = start + horizon_steps
    same = episode[start] == episode[end]  # [S, E]

    def relative(R, p):
        translation = np.einsum("...ji,...j->...i", R[start], p[end] - p[start])
        yaw = _yaw(np.einsum("...ji,...jk->...ik", R[start], R[end]))
        return translation, yaw

    translation_est, yaw_est = relative(R_est, p_est)
    translation_gt, yaw_gt = relative(R_gt, p_gt)
    translation_error = np.linalg.norm(translation_est - translation_gt, axis=-1)[same]
    yaw_error = _wrap(yaw_est - yaw_gt)[same]
    return float(np.sqrt(np.mean(translation_error**2))), float(np.sqrt(np.mean(yaw_error**2)))


def _default_model(path: str | None, config_name: str) -> Path | None:
    """The checkpoint given, or the one of deploy/config.py (None if it does not exist)."""
    if path is not None:
        return Path(path)
    value = getattr(deploy_config, config_name, None)
    if value is None:
        return None
    default = deploy_config.PROJECT_ROOT / value
    return default if default.exists() else None


def main() -> None:
    args = _parse_args()
    methods = [name.strip() for name in args.methods.split(",") if name.strip()]
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods {sorted(unknown)}; expected some of {METHODS}")
    candidate_models = {
        "learned_contact": _default_model(args.contact_model, "iekf_contact_covariance_model"),
    }
    contact_models = {}
    for method, path in candidate_models.items():
        if method not in methods:
            continue
        if path is None:
            print(f"[INFO] No checkpoint for {method}: skipped")
            methods.remove(method)
        else:
            contact_models[method] = path
    model_path = str(deploy_config.PROJECT_ROOT / "robot_model" / deploy_config.robot / f"{deploy_config.robot}.xml")

    start_time = time.time()
    seq, _, step_dt = train_contact_tcn._load_dataset(args.dataset, 0.0, np.random.default_rng(0), model_path)
    if args.noise:
        seq = train_contact_tcn.add_sensor_noise(seq, model_path, args.seed)
    num_steps, num_envs = seq.episode_start.shape
    episode = np.cumsum(seq.episode_start, axis=0)
    print(f"[INFO] {args.dataset}: {num_envs} envs x {num_steps * step_dt:.0f} s; noise {'training_noise_std of deploy/config.py' if args.noise else 'off'}")

    results: dict[str, Any] = {
        "dataset": args.dataset,
        "noise": args.noise,
        "contact_models": {method: str(path) for method, path in contact_models.items()},
        "methods": {},
    }
    replayer = Replayer(model_path, step_dt, contact_models)
    R_gt = np.asarray(jax.vmap(lambda q: iekf_math.quat_wxyz_to_rot(q, jnp.float64))(jnp.asarray(seq.gt_quat_wxyz.reshape(-1, 4))))
    R_gt = R_gt.reshape(num_steps, num_envs, 3, 3)
    horizons = [float(value) for value in args.rpe_horizons.split(",")]
    for method in methods:
        method_start = time.time()
        R, p, v, contacts = replayer.rollout(method, seq)
        velocity_error = np.einsum("teji,tej->tei", R, v) - seq.gt_velocity_body
        # Base poses: the filter estimates the IMU, the ground truth is the base.
        rotation_base = R @ np.asarray(replayer.imu_rotation_base).T
        position_base = p - rotation_base @ np.asarray(replayer.imu_position_base)
        entry: dict[str, Any] = {"velocity_rmse": float(np.sqrt(np.mean(np.sum(velocity_error**2, axis=-1))))}
        for horizon in horizons:
            translation, yaw = _relative_pose_error(
                rotation_base, position_base, R_gt, seq.gt_position, episode, round(horizon / step_dt), round(0.1 / step_dt)
            )
            entry[f"rpe_{horizon:g}s"] = {"translation_cm": 100.0 * translation, "yaw_deg": float(np.degrees(yaw))}
        if method == "momentum_based_residuals":
            entry["contact_agreement"] = float(np.mean(contacts == seq.contact_flags[..., :4]))
        results["methods"][method] = entry
        print(f"[INFO] {method}: {time.time() - method_start:.0f} s")

    print("\nIEKF:")
    print(f"{'':28s}{'vel RMSE':>9s}" + "".join(f"{f'RPE {h:g}s cm':>13s}{f'yaw deg':>9s}" for h in horizons) + f"{'contacts':>10s}")
    for method, entry in results["methods"].items():
        line = f"{'IEKF ' + method:28s}{entry['velocity_rmse']:9.4f}"
        for horizon in horizons:
            rpe = entry[f"rpe_{horizon:g}s"]
            line += f"{rpe['translation_cm']:13.2f}{rpe['yaw_deg']:9.3f}"
        line += f"{entry['contact_agreement']:10.3f}" if "contact_agreement" in entry else ""
        print(line)

    output = Path(args.output) if args.output else Path(args.dataset).with_name(f"eval_{Path(args.dataset).stem}.json")
    output.write_text(json.dumps(results, indent=2))
    print(f"\n[INFO] Saved {output} ({time.time() - start_time:.0f} s)")


if __name__ == "__main__":
    main()
