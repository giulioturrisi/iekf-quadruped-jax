"""Collect IsaacLab rollouts as state-estimation datasets: sensor readings and ground truth.

A trained locomotion policy walks the robot in IsaacLab and the script saves, for every env, what the robot sensors
measure next to the simulator ground truth. No estimator runs here: the IEKF and the learned contact model (CoCo) are
trained or evaluated offline on these datasets, all on the same recorded inputs.

The sensors are recorded at the IEKF rate of the robot, ``output_rate_hz`` in deploy/config.py (400 Hz): the physics
runs at that rate, the policy keeps its control step (50 Hz), and every physics step is one dataset row. Each control
step:
    1. compute the policy action;
    2. step the simulation, reading the sensors and the ground truth after every physics step;
    3. store the rows (not during the first --warmup_steps control steps).

The dataset is a single torch.save dict with one row per (physics step, env), in time-major order:
    gt_state                               base pose and velocities
    gt_contacts                            contact state of the feet and calves, from the simulator contact sensor
    imu, joint_state                       IMU and joint encoder readings
    actions, dones, env_ids, timesteps     rollout bookkeeping (timesteps count physics steps)
    contact                                IEKF contact flags and CoCo inputs (--collect_contact)
    env_attrs                              per-env attributes of the task (--record_env_attrs)
    metadata                               settings of the collection

The task comes from any installed IsaacLab extension: --task_package is the module that registers it (imported before
the task is resolved). The task must declare in its scene the entities "robot", "imu", "pva" (a PVA sensor at the IMU)
and "contact_sensor" (on all the bodies), and its env cfg the `contact_sensor` cfg. The tasks of
position-based-locomotion-isaaclab and basic-locomotion-isaaclab follow it.

Examples:
    python iekf_jax/learning/collect_dataset.py \
        --task=PositionBased-Go2-Rough-Blind --task_package=position_based_locomotion_isaaclab.tasks --num_envs=128 \
        --checkpoint=logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
        --collect_contact
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Repo root for `deploy` and `iekf_jax`, this folder for `cli_args`.
for path in (PROJECT_ROOT, Path(__file__).resolve().parent):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

# Isaac Sim 6 (Kit) crashes intermittently if mujoco.mjx is loaded before it starts. `python -m` imports the
# iekf_jax package (and mujoco.mjx) before this script runs, so it must be launched as a file instead.
if "mujoco.mjx" in sys.modules:
    sys.exit(
        "[ERROR] Launch this script as a file, e.g. `python iekf_jax/learning/collect_dataset.py ...`: "
        "`python -m iekf_jax.learning.collect_dataset` imports mujoco.mjx before Isaac Sim starts and crashes it."
    )

# Equivariant policies (scripts/morphosymm_rl/train_symm.py of the locomotion repo) load through morphosymm, which imports pinocchio: that
# fails once Isaac Sim has started, so import it first when it is installed.
try:
    import pinocchio  # noqa: F401
except ImportError:
    pass

from isaaclab.app import add_launcher_args, launch_simulation

import cli_args  # isort: skip


# Command line ------------------------------------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Collect state-estimation datasets from IsaacLab rollouts.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the IsaacLab task.")
parser.add_argument(
    "--task_package",
    type=str,
    default="position_based_locomotion_isaaclab.tasks",
    help="Module that registers --task, e.g. position_based_locomotion_isaaclab.tasks or basic_locomotion_isaaclab.tasks.",
)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent config entry point.")
parser.add_argument("--seed", type=int, default=None, help="Environment and agent seed.")
parser.add_argument("--max_steps", type=int, default=100000, help="Control steps (policy actions) to run.")
parser.add_argument(
    "--warmup_steps",
    type=int,
    default=50,
    help="Initial control steps that are run but not saved.",
)
parser.add_argument(
    "--dataset_path",
    type=str,
    default=None,
    help="Output dataset path. Defaults to state_estimation_<checkpoint>.pt next to the checkpoint.",
)
parser.add_argument("--save_interval_steps", type=int, default=10000, help="Periodic dataset save interval, in control steps.")
parser.add_argument(
    "--collect_contact",
    action="store_true",
    default=False,
    help="Also log the IEKF contact flags and the CoCo inputs (joint torques, contact-point kinematics).",
)
# Contact flags of the IEKF: thresholded contact forces, debounced so touchdown and liftoff chatter is ignored.
parser.add_argument("--contact_force_threshold", type=float, default=1.0, help="Force threshold for IsaacLab foot contact flags.")
parser.add_argument("--contact_on_debounce_steps", type=int, default=3, help="Consecutive raw-contact physics steps before filtered contact turns on.")
parser.add_argument("--contact_off_debounce_steps", type=int, default=2, help="Consecutive raw-no-contact physics steps before filtered contact turns off.")
parser.add_argument(
    "--record_env_attrs",
    type=str,
    default="",
    help="Comma-separated attributes of the env, one row per env (e.g. _per_leg_joint_status of the fault-locomotion "
    "tasks), recorded at every physics step under env_attrs.",
)
parser.add_argument(
    "--mjx_model_path",
    type=str,
    default=None,
    help="MuJoCo XML for the contact-point kinematics. Defaults to the robot model selected in deploy/config.py.",
)

cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not args_cli.checkpoint:
    parser.error("--checkpoint is required: the policy checkpoint (model_<iteration>.pt) that drives the robot")

# The remaining arguments are Hydra overrides of the task and agent configs.
sys.argv = [sys.argv[0]] + hydra_args


# The modules below are imported after parsing the arguments, as in the rsl_rl scripts of the locomotion repos.
from functools import partial
import gymnasium as gym
import importlib.metadata
import os

import jax
import jax.numpy as jnp
import numpy as np
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.utils.math as math_utils
from isaaclab.envs import DirectMARLEnv, DirectMARLEnvCfg, DirectRLEnvCfg, ManagerBasedRLEnvCfg, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

# Register the tasks of the extension that provides --task.
importlib.import_module(args_cli.task_package)
from deploy import config as deploy_config
from iekf_jax.learning.dataset_builder import StateEstimationDatasetBuilder
from iekf_jax.mjx_kinematics import contact_candidate_positions_body_mjx, load_mjx_kinematics
from iekf_jax.types import (
    DEFAULT_CALF_BODY_NAMES,
    DEFAULT_CONTACT_CANDIDATE_NAMES,
    DEFAULT_FOOT_BODY_NAMES,
    DEFAULT_JOINT_NAMES,
)


# Policy -------------------------------------------------------------------------------------------------------------
def _git_commit() -> str | None:
    """Commit of this repo, saved in the metadata to trace a dataset back to the code."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    return result.stdout.strip()


def _runner_class(agent_cfg: RslRlBaseRunnerCfg, checkpoint_path: str):
    """RSL-RL runner able to load the checkpoint, used only to load the policy.

    Policies of train_symm.py keep ``class_name: OnPolicyRunner`` in their config but have equivariant layers, which
    only the morphosymm runner builds, and Mixture-of-Experts policies need the moe-rsl-rl runner; both are recognized
    from the checkpoint.
    """
    actor_state = torch.load(checkpoint_path, map_location="cpu", weights_only=False).get("actor_state_dict", {})
    if any("_basisexpansion" in key for key in actor_state):
        from morphosymm_rsl_rl.runners.symm_on_policy_runner import SymmOnPolicyRunner

        return SymmOnPolicyRunner
    if any(".experts." in key or "shared_backbone" in key for key in actor_state):
        # Mixture-of-Experts policies (moe-rsl-rl, e.g. fault-locomotion-isaaclab)
        from moe_rsl_rl.runners.moe_on_policy_runner import MoEOnPolicyRunner

        return MoEOnPolicyRunner
    if agent_cfg.class_name == "DistillationRunner":
        return DistillationRunner
    return OnPolicyRunner


def _policy_module(runner: Any) -> Any:
    # rsl-rl >= 5.0: the actor model is the policy
    return runner.alg.get_policy()


def _as_torch(value: Any) -> Any:
    """Isaac Lab 3.0 sensor buffers are ProxyArray; return their zero-copy torch view."""
    return value.torch if hasattr(value, "torch") and not isinstance(value, torch.Tensor) else value


def _reset_policy(policy_nn: Any, dones: torch.Tensor) -> None:
    """Clear the memory of a recurrent policy in the envs that were reset (nothing to do for an MLP)."""
    reset = getattr(policy_nn, "reset", None)
    if callable(reset):
        reset(dones)


# Sensors and ground truth -------------------------------------------------------------------------------------------
def _get_robot_ground_truth(env_unwrapped: Any, origin_world: torch.Tensor) -> dict[str, torch.Tensor]:
    """Base ground truth, and the velocity of the IMU, the frame the IEKF estimates.

    Odometry estimates start at zero in every episode, so ``position`` is relative to where the episode started
    (``origin_world``). Orientation and base velocities are in the world frame; ``linear_velocity`` is the one of the
    base centre of mass (Isaac Lab ``root_lin_vel_w``).
    """
    data = env_unwrapped.scene["robot"].data
    position_world = data.root_pos_w.clone()
    position_local = position_world - origin_world
    return {
        "position": position_local,
        "position_local": position_local,
        "position_world": position_world,
        "origin_world": origin_world.clone(),
        # Isaac Lab 3.0 stores quaternions as xyzw; the datasets use wxyz like the IEKF.
        "quat_wxyz": math_utils.convert_quat(data.root_quat_w.torch, to="wxyz"),
        "linear_velocity": data.root_lin_vel_w.clone(),
        "angular_velocity": data.root_ang_vel_w.clone(),
        # Velocity of the IMU in the IMU frame, from the PVA sensor mounted at the IMU: what the IEKF estimates.
        "imu_linear_velocity_b": env_unwrapped.scene["pva"].data.lin_vel_b.clone(),
    }


def _get_ground_truth_contacts(env_unwrapped: Any, body_ids: list[int]) -> torch.Tensor:
    """Contact state of the given bodies [num_envs, len(body_ids)] as tracked by the simulator contact sensor.

    It uses the sensor's own force threshold (none with Newton), not the one of the IEKF contact flags.
    """
    return _as_torch(env_unwrapped.scene["contact_sensor"].data.current_contact_time)[:, body_ids] > 0.0


def _get_imu_measurement(env_unwrapped: Any, accel: torch.Tensor) -> dict[str, torch.Tensor]:
    """IMU readings in the IMU frame: angular velocity [rad/s] and proper acceleration [m/s^2] (+g at rest, like
    a real accelerometer).

    ``accel`` is the specific force over the last physics step, from the change of the IMU velocity
    (``PhysicsStepRecorder.accelerometer``): the Isaac Lab 3.0 IMU on Newton (``lin_acc_b``, from ``body_qdd``) disagrees with
    the simulated motion by about 3 m/s^2 RMS, with spikes of tens of m/s^2, which no IEKF can integrate. It is kept
    as ``accel_isaaclab_imu``. The IMU does not measure projected gravity, so it comes from the PVA sensor mounted at
    the IMU."""
    return {
        "gyro": env_unwrapped.scene["imu"].data.ang_vel_b.clone(),
        "accel": accel,
        "accel_isaaclab_imu": env_unwrapped.scene["imu"].data.lin_acc_b.clone(),
        "projected_gravity": env_unwrapped.scene["pva"].data.projected_gravity_b.clone(),
    }


def _get_joint_state(env_unwrapped: Any, joint_ids: Any) -> dict[str, torch.Tensor]:
    """Joint encoder readings in the MJX model order (per leg: hip, thigh, calf), the order of the IEKF."""
    data = env_unwrapped.scene["robot"].data
    return {
        "position": data.joint_pos[:, joint_ids].clone(),
        "velocity": data.joint_vel[:, joint_ids].clone(),
    }


# IEKF contact flags and CoCo inputs ---------------------------------------------------------------------------------
def _get_contact_flags_raw(env_unwrapped: Any, foot_ids: list[int], threshold: float) -> torch.Tensor:
    """Raw foot contacts [num_envs, 4]: the current contact force exceeds ``threshold`` [N], like the foot force
    sensors of the robot read at every IEKF step."""
    forces = _as_torch(env_unwrapped.scene["contact_sensor"].data.net_forces_w)[:, foot_ids, :]
    return forces.norm(dim=-1) > threshold


def _update_filtered_contacts(
    raw_contacts: torch.Tensor,
    filtered_contacts: torch.Tensor,
    true_counts: torch.Tensor,
    false_counts: torch.Tensor,
    on_steps: int,
    off_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Debounce the raw contacts: a foot switches to contact after ``on_steps`` consecutive raw contacts and back
    to swing after ``off_steps`` consecutive raw non-contacts, otherwise it keeps its previous state.

    ``true_counts`` and ``false_counts`` count the consecutive raw contacts and non-contacts of each foot.
    """
    true_counts = torch.where(raw_contacts, true_counts + 1, torch.zeros_like(true_counts))
    false_counts = torch.where(~raw_contacts, false_counts + 1, torch.zeros_like(false_counts))

    filtered_contacts = torch.where(true_counts >= on_steps, torch.ones_like(filtered_contacts), filtered_contacts)
    filtered_contacts = torch.where(false_counts >= off_steps, torch.zeros_like(filtered_contacts), filtered_contacts)

    return filtered_contacts, true_counts, false_counts


def _make_contact_candidate_kinematics(model_path: Path):
    """Batched forward kinematics of the contact points, the same MJX function and frame used by the IEKF.

    Returns a function mapping joint positions [num_envs, 12] (MJX order) to the positions [num_envs, 8, 3] of the
    contact points in the IMU frame.
    """
    kinematics = load_mjx_kinematics(
        model_path, DEFAULT_JOINT_NAMES, DEFAULT_FOOT_BODY_NAMES, imu_site_name="imu", base_body_name="base", dtype=jnp.float64
    )
    positions_fn = jax.jit(
        jax.vmap(partial(contact_candidate_positions_body_mjx, kinematics.mjx_model, kinematics.mjx_data, kinematics.config))
    )

    def contact_candidate_positions(joint_positions: torch.Tensor) -> torch.Tensor:
        positions = positions_fn(np.asarray(joint_positions.detach().cpu().numpy(), dtype=np.float64))
        # np.array copies: arrays coming from JAX are read-only, torch wants writable input.
        return torch.as_tensor(np.array(positions), dtype=torch.float32, device=joint_positions.device)

    return contact_candidate_positions


# Recording at the IEKF rate ---------------------------------------------------------------------------------------
class PhysicsStepRecorder:
    """Reads the sensors and the ground truth after every physics step, at the IEKF rate of the robot.

    The env calls ``scene.update`` after each physics step of ``env.step``; the recorder wraps it, so ``step()`` runs
    one control step and returns one sample (one row per env) per physics step.
    """

    def __init__(self, env_unwrapped: Any, args: argparse.Namespace, mjx_model_path: Path | None):
        if env_unwrapped._physics_handles_decimation:
            raise RuntimeError("The physics backend runs the physics steps of a control step internally: they cannot be recorded")
        self.env = env_unwrapped
        self.args = args
        robot = env_unwrapped.scene["robot"]
        num_envs, device = env_unwrapped.num_envs, env_unwrapped.device

        # Bodies and joints are looked up by name, in the order of the IEKF.
        self.joint_ids = robot.find_joints(name_keys=list(DEFAULT_JOINT_NAMES), preserve_order=True)[0]
        contact_sensor = env_unwrapped.scene["contact_sensor"]
        self.foot_ids = contact_sensor.find_bodies(list(DEFAULT_FOOT_BODY_NAMES), preserve_order=True)[0]
        self.calf_ids = contact_sensor.find_bodies(list(DEFAULT_CALF_BODY_NAMES), preserve_order=True)[0]

        # Odometry starts at zero in every episode, so the GT position is expressed relative to the episode start.
        self.gt_origin_world = robot.data.root_pos_w.clone()

        if args.collect_contact:
            self.contact_candidate_positions = _make_contact_candidate_kinematics(mjx_model_path)
            # State of the contact debouncing, see _update_filtered_contacts().
            self.contact_true_counts = torch.zeros((num_envs, 4), device=device, dtype=torch.long)
            self.contact_false_counts = torch.zeros((num_envs, 4), device=device, dtype=torch.long)
            self.contacts_filtered = torch.zeros((num_envs, 4), device=device, dtype=torch.bool)

        # IMU pose and velocity of the previous physics step, for the accelerometer (see accelerometer()). Before the
        # first step and after a reset the previous state is unknown: the current one is used.
        self.gravity_w = torch.tensor(env_unwrapped.cfg.sim.gravity, device=device, dtype=torch.float32)
        self.previous_imu_quat_w: torch.Tensor | None = None
        self.previous_imu_velocity_w: torch.Tensor | None = None
        self.imu_restarted = torch.ones(num_envs, device=device, dtype=torch.bool)

        self.env_attrs = [name.strip() for name in args.record_env_attrs.split(",") if name.strip()]
        for name in self.env_attrs:
            value = getattr(env_unwrapped, name, None)
            if not isinstance(value, torch.Tensor) or value.ndim < 1 or value.shape[0] != num_envs:
                raise ValueError(f"--record_env_attrs: {name!r} is not a tensor with one row per env")

        self.samples: list[dict[str, Any]] = []
        self.recording = False
        scene_update = env_unwrapped.scene.update

        def update_and_record(dt: float) -> None:
            scene_update(dt)
            # Every physics step, recorded or not, so the previous IMU state is always the one of the last step.
            accel = self.accelerometer(dt)
            if self.recording:
                self.samples.append(self.read(accel))

        env_unwrapped.scene.update = update_and_record

    def _imu_pose_velocity(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Orientation (Isaac Lab quaternion order) and world-frame velocity of the IMU, from the PVA sensor there."""
        pva = self.env.scene["pva"].data
        quat_w = pva.quat_w.torch.clone()
        return quat_w, math_utils.quat_apply(quat_w, pva.lin_vel_b.torch)

    def accelerometer(self, dt: float) -> torch.Tensor:
        """Specific force of the IMU over the last physics step, in the IMU frame: R_prev^T ((v - v_prev) / dt - g).

        This is exactly the reading with which the IEKF propagation (v = v_prev + (R_prev a + g) dt) reproduces the
        simulated IMU velocity. Pushes that set the base velocity appear as a spike, like the motion they cause.
        """
        quat_w, velocity_w = self._imu_pose_velocity()
        if self.previous_imu_quat_w is None:
            self.previous_imu_quat_w, self.previous_imu_velocity_w = quat_w, velocity_w
        restarted = self.imu_restarted[:, None]
        previous_quat_w = torch.where(restarted, quat_w, self.previous_imu_quat_w)
        previous_velocity_w = torch.where(restarted, velocity_w, self.previous_imu_velocity_w)
        accel = math_utils.quat_apply_inverse(previous_quat_w, (velocity_w - previous_velocity_w) / dt - self.gravity_w)
        self.previous_imu_quat_w, self.previous_imu_velocity_w = quat_w, velocity_w
        self.imu_restarted[:] = False
        return accel

    def ground_truth(self) -> dict[str, torch.Tensor]:
        return _get_robot_ground_truth(self.env, self.gt_origin_world)

    def read(self, accel: torch.Tensor) -> dict[str, Any]:
        """Sensors and ground truth of the current state, one row per env; ``accel`` from accelerometer()."""
        robot = self.env.scene["robot"]
        joint_state = _get_joint_state(self.env, self.joint_ids)
        sample = {
            "gt_state": self.ground_truth(),
            "gt_contacts": _get_ground_truth_contacts(self.env, self.foot_ids + self.calf_ids),
            "imu": _get_imu_measurement(self.env, accel),
            "joint_state": joint_state,
        }
        if self.env_attrs:
            sample["env_attrs"] = {name: getattr(self.env, name).clone() for name in self.env_attrs}
        if self.args.collect_contact:
            contacts_raw = _get_contact_flags_raw(self.env, self.foot_ids, self.args.contact_force_threshold)
            self.contacts_filtered, self.contact_true_counts, self.contact_false_counts = _update_filtered_contacts(
                contacts_raw,
                self.contacts_filtered,
                self.contact_true_counts,
                self.contact_false_counts,
                self.args.contact_on_debounce_steps,
                self.args.contact_off_debounce_steps,
            )
            sample["contact"] = {
                "flags_raw": contacts_raw,
                # Simulator contacts (debounced), the reference of the momentum observer contacts.
                "flags": self.contacts_filtered,
                # Inputs of the CoCo network, besides the IMU and joint readings.
                "candidate_positions": self.contact_candidate_positions(joint_state["position"]),
                "joint_torque": robot.data.applied_torque[:, self.joint_ids].clone(),
            }
        return sample

    def step(self, env: Any, actions: torch.Tensor) -> tuple[Any, torch.Tensor]:
        """Run one control step of the policy; ``samples`` then holds one sample per physics step."""
        self.samples = []
        self.recording = True
        try:
            obs, _, dones, _ = env.step(actions)
        finally:
            self.recording = False
        return obs, dones

    def start_episodes(self, env_ids: torch.Tensor) -> None:
        """The env reset these envs: restart their odometry origin, accelerometer and contact debouncing."""
        self.gt_origin_world[env_ids] = self.env.scene["robot"].data.root_pos_w[env_ids]
        self.imu_restarted[env_ids] = True
        if self.args.collect_contact:
            self.contact_true_counts[env_ids] = 0
            self.contact_false_counts[env_ids] = 0
            self.contacts_filtered[env_ids] = False


# Dataset ------------------------------------------------------------------------------------------------------------
def _metadata(
    args: argparse.Namespace,
    resume_path: str,
    log_dir: str,
    num_envs: int,
    step_dt: float,
    physics_steps_per_control_step: int,
    mjx_model_path: Path | None,
) -> dict[str, Any]:
    """Settings saved with the dataset: policy, data layout, collection options and code version."""
    metadata = {
        "task": args.task,
        "checkpoint_path": resume_path,
        "log_dir": log_dir,
        "num_envs": num_envs,
        # Time between two rows of an env (the IEKF step); the policy acts every physics_steps_per_control_step rows.
        "step_dt": step_dt,
        "physics_steps_per_control_step": physics_steps_per_control_step,
        "control_dt": step_dt * physics_steps_per_control_step,
        "max_steps": args.max_steps,
        "warmup_steps": args.warmup_steps,
        "max_steps_includes_warmup": True,
        "num_collected_steps_excludes_warmup": True,
        "gt_position_frame": "relative to the episode start (gt_state.origin_world)",
        "gt_velocity_frame": "world (imu_linear_velocity_b: IMU frame)",
        "imu_accel": "specific force over each physics step from the IMU velocity (accel_isaaclab_imu: Newton IMU)",
        "gt_quaternion_order": "wxyz",
        "gt_contact_names": list(DEFAULT_FOOT_BODY_NAMES) + list(DEFAULT_CALF_BODY_NAMES),
        "joint_names": list(DEFAULT_JOINT_NAMES),
        "collect_contact": args.collect_contact,
        "env_attrs": [name.strip() for name in args.record_env_attrs.split(",") if name.strip()],
        "git_commit": _git_commit(),
    }
    if args.collect_contact:
        metadata.update(
            {
                "contact_flag_names": list(DEFAULT_FOOT_BODY_NAMES),
                "contact_force_threshold": args.contact_force_threshold,
                "contact_on_debounce_steps": args.contact_on_debounce_steps,
                "contact_off_debounce_steps": args.contact_off_debounce_steps,
                "contact_candidate_names": list(DEFAULT_CONTACT_CANDIDATE_NAMES),
                "contact_candidate_frame": "imu",
                "mjx_model_path": str(mjx_model_path),
            }
        )
    return metadata


def _save_state_estimation_dataset(builder: StateEstimationDatasetBuilder, path: str | Path) -> None:
    """Write every sample collected so far (the file is rewritten at each save)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(builder.build(), path)


def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    # Configuration ----------------------------------------------------------------------------------------------
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    # Isaac Lab 3.0 / rsl-rl 5.x port: migrate deprecated cfg fields
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    # start directly from the final phase of the contact curriculum, not from the training one
    if hasattr(env_cfg, "use_contact_curriculum"):
        env_cfg.use_contact_curriculum = False
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if args_cli.contact_on_debounce_steps < 1 or args_cli.contact_off_debounce_steps < 1:
        raise ValueError("--contact_on_debounce_steps and --contact_off_debounce_steps must be at least 1")

    # Record at the IEKF rate of the robot: the physics runs at output_rate_hz and the policy keeps its control step,
    # so it is still queried at the rate it was trained at and holds each action for several physics steps.
    control_dt = env_cfg.sim.dt * env_cfg.decimation
    physics_steps = round(control_dt * deploy_config.output_rate_hz)
    if physics_steps < 1 or abs(physics_steps / deploy_config.output_rate_hz - control_dt) > 1e-9:
        raise ValueError(
            f"output_rate_hz={deploy_config.output_rate_hz} must be a multiple of the control rate {1.0 / control_dt} Hz"
        )
    env_cfg.sim.dt = control_dt / physics_steps
    env_cfg.decimation = physics_steps
    env_cfg.sim.render_interval = physics_steps
    # Contact forces at every physics step, like the robot foot sensors at every IEKF step.
    env_cfg.contact_sensor.update_period = 0.0
    print(
        f"[INFO] Recording at {deploy_config.output_rate_hz} Hz: {physics_steps} physics steps of {env_cfg.sim.dt} s "
        f"per control step of {control_dt} s."
    )

    # Policy that drives the robot; the dataset is saved in its run folder.
    resume_path = retrieve_file_path(args_cli.checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir
    dataset_path = args_cli.dataset_path or os.path.join(log_dir, f"state_estimation_{Path(resume_path).stem}.pt")
    print(f"[INFO] Warmup steps: {args_cli.warmup_steps}. Dataset collection starts at timestep {args_cli.warmup_steps}.")

    # Environment and policy ---------------------------------------------------------------------------------------
    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    env_unwrapped = env.unwrapped

    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner = _runner_class(agent_cfg, resume_path)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env_unwrapped.device)
    policy_nn = _policy_module(runner)

    num_envs = env_unwrapped.num_envs
    device = env_unwrapped.device
    env_ids = torch.arange(num_envs, device=device)

    mjx_model_path = None
    if args_cli.collect_contact:
        mjx_model_path = Path(args_cli.mjx_model_path) if args_cli.mjx_model_path else (
            PROJECT_ROOT / "robot_model" / deploy_config.robot / f"{deploy_config.robot}.xml"
        )
    recorder = PhysicsStepRecorder(env_unwrapped, args_cli, mjx_model_path)

    builder = StateEstimationDatasetBuilder(
        _metadata(args_cli, resume_path, log_dir, num_envs, env_cfg.sim.dt, physics_steps, mjx_model_path)
    )

    # Rollout ------------------------------------------------------------------------------------------------------
    obs = env.get_observations()
    timestep = 0
    try:
        while env.unwrapped.sim.is_running() and timestep < args_cli.max_steps:
            with torch.inference_mode():
                # 1-2. Policy action, then one control step: the recorder reads the sensors after every physics step.
                # `dones` marks the end of an episode: env.step already reset those envs.
                actions = policy(obs)
                obs, dones = recorder.step(env, actions)

                # 3. One dataset row per env and physics step; the episode ends at the last physics step. The builder
                # copies the samples to the CPU when they are added.
                if timestep >= args_cli.warmup_steps:
                    for physics_step, sample in enumerate(recorder.samples):
                        last = physics_step == len(recorder.samples) - 1
                        sample["actions"] = actions
                        sample["dones"] = dones if last else torch.zeros_like(dones)
                        sample["env_ids"] = env_ids
                        sample["timesteps"] = torch.full(
                            (num_envs,), timestep * physics_steps + physics_step, device=device, dtype=torch.long
                        )
                        builder.add_batch(sample)

                _reset_policy(policy_nn, dones)
                done_ids = torch.nonzero(dones, as_tuple=False).flatten()
                if done_ids.numel() > 0:
                    recorder.start_episodes(done_ids)

            timestep += 1
            # Periodic saves keep the data collected so far if the run is interrupted.
            if timestep % args_cli.save_interval_steps == 0:
                _save_state_estimation_dataset(builder, dataset_path)
                print(f"[INFO] timestep={timestep}, saved {builder.num_samples} samples to {dataset_path}")
    finally:
        _save_state_estimation_dataset(builder, dataset_path)
        print(f"[INFO] timestep={timestep}, saved final dataset with {builder.num_samples} samples to {dataset_path}")
        env.close()


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    # start only the runtime the task needs (Kit is launched only for PhysX / Kit visualizers)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
