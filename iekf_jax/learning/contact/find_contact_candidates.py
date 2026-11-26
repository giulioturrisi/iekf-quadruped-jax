"""Find the contact candidates of CoCo from the contacts of a policy in Isaac Lab.

A trained locomotion policy drives the robot in many envs. At every control step a contact sensor reports, for every
body of the robot, where it touches the ground (the force-weighted mean of its contact points with the terrain); the
point is stored in the frame of the body. At the end the points where the robot is most often in contact are chosen
as the extra contact candidates of CoCo, after the four feet (always candidates):

    contact_points.npz        every observed contact: body, point in the body frame, duration
    contact_candidates.json   the chosen extra candidates, for train_contact_tcn.py --contact_candidates

The selection (``select_contact_candidates.py``) can be repeated on contact_points.npz with other settings without
Isaac Lab. A candidate is a point fixed on a body of the MuJoCo model (``robot_model/<robot>/<robot>.xml``), whose body
frames are those of the Isaac Lab USD (generated from the same XML): the script checks it at the start.

The contacts depend on the policy and the terrain: a walking policy touches the ground with its feet and sometimes
the knees; to find trunk contacts, use a task where the robot falls, gets up or crawls. Needs the Newton backend
(contact positions against the terrain shapes).

Launch it as a file (Isaac Sim must start before mujoco.mjx is imported):

    python iekf_jax/learning/contact/find_contact_candidates.py \
        --task=PositionBased-Go2-Rough-Blind --task_package=position_based_locomotion_isaaclab.tasks \
        --checkpoint=logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
        --num_envs=256 --max_steps=3000 --max_candidates=8 --output=logs/coco/contact_candidates.json
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
LEARNING_DIR = Path(__file__).resolve().parents[1]
# Repo root for `deploy` and `iekf_jax`, the learning folder for `cli_args`.
for path in (PROJECT_ROOT, LEARNING_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

if "mujoco.mjx" in sys.modules:
    sys.exit(
        "[ERROR] Launch this script as a file, e.g. `python iekf_jax/learning/contact/find_contact_candidates.py ...`: "
        "`python -m` imports mujoco.mjx before Isaac Sim starts and crashes it."
    )

try:
    import pinocchio  # noqa: F401  (equivariant policies, see collect_dataset.py)
except ImportError:
    pass

from isaaclab.app import add_launcher_args, launch_simulation

import cli_args  # isort: skip


parser = argparse.ArgumentParser(description="Find the CoCo contact candidates from the contacts of a policy in Isaac Lab.")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the IsaacLab task.")
parser.add_argument(
    "--task_package",
    type=str,
    default="position_based_locomotion_isaaclab.tasks",
    help="Module that registers --task.",
)
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point", help="RL agent config entry point.")
parser.add_argument("--seed", type=int, default=None, help="Environment and agent seed.")
parser.add_argument("--max_steps", type=int, default=3000, help="Control steps (policy actions) to run.")
parser.add_argument("--warmup_steps", type=int, default=50, help="Initial control steps that are run but not recorded.")
parser.add_argument("--max_candidates", type=int, default=8, help="Extra contact candidates after the 4 feet, at most.")
parser.add_argument("--min_distance", type=float, default=0.05, help="Minimum distance between candidates of a body [m].")
parser.add_argument("--min_probability", type=float, default=1e-3, help="Minimum probability of contact of a candidate.")
parser.add_argument("--force_threshold", type=float, default=1.0, help="Contacts with a smaller force are ignored [N].")
parser.add_argument(
    "--ground_shape_expr",
    type=str,
    default="/World/ground/.*",
    help="Shapes of the terrain the contacts are measured against.",
)
parser.add_argument(
    "--output",
    type=str,
    default=None,
    help="Candidates JSON. Defaults to contact_candidates.json next to the checkpoint; the points go next to it.",
)
parser.add_argument(
    "--mjx_model_path",
    type=str,
    default=None,
    help="MuJoCo XML of the robot. Defaults to the robot selected in deploy/config.py.",
)
cli_args.add_rsl_rl_args(parser)
add_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if not args_cli.checkpoint:
    parser.error("--checkpoint is required: the policy checkpoint (model_<iteration>.pt) that drives the robot")
sys.argv = [sys.argv[0]] + hydra_args


import gymnasium as gym
import importlib
import importlib.metadata
import os

import numpy as np
import torch
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from isaaclab.envs import DirectMARLEnv, multi_agent_to_single_agent
from isaaclab.utils.assets import retrieve_file_path
from isaaclab_newton.physics import NewtonCfg
from isaaclab_newton.sensors import ContactSensorCfg as NewtonContactSensorCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config

importlib.import_module(args_cli.task_package)
from deploy import config as deploy_config
from iekf_jax.contact_candidates import ContactObservations
from iekf_jax.learning.contact.select_contact_candidates import save_observations, select_and_save
from iekf_jax.types import DEFAULT_JOINT_NAMES

SENSOR_NAME = "contact_points_sensor"


def _as_torch(value):
    """Isaac Lab 3.0 buffers are ProxyArray; return their zero-copy torch view."""
    return value.torch if hasattr(value, "torch") and not isinstance(value, torch.Tensor) else value


def _rotation_from_quat_xyzw(quat: torch.Tensor) -> torch.Tensor:
    """Rotation matrices [..., 3, 3] of [x, y, z, w] quaternions (the Isaac Lab 3.0 convention)."""
    x, y, z, w = (quat / quat.norm(dim=-1, keepdim=True)).unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(*quat.shape[:-1], 3, 3)


def _runner_class(agent_cfg, checkpoint_path: str):
    """RSL-RL runner able to load the checkpoint (as in collect_dataset.py)."""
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


def _check_body_frames(robot, body_ids: list[int], body_names: list[str], model_path: Path) -> None:
    """The bodies of the Isaac Lab robot must have the frames of the MuJoCo model, where the candidates are used:
    compare their poses relative to the base, in env 0, with the MuJoCo kinematics of the same joint positions."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(model_path))
    data = mujoco.MjData(model)
    joint_ids = robot.find_joints(list(DEFAULT_JOINT_NAMES), preserve_order=True)[0]
    joints = _as_torch(robot.data.joint_pos)[0, joint_ids].cpu().numpy().astype(np.float64)
    for name, value in zip(DEFAULT_JOINT_NAMES, joints):
        data.qpos[model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]] = value
    mujoco.mj_kinematics(model, data)
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_index = robot.find_bodies(["base"], preserve_order=True)[0][0]

    position = _as_torch(robot.data.body_link_pos_w)[0].double().cpu()
    rotation = _rotation_from_quat_xyzw(_as_torch(robot.data.body_link_quat_w)[0].double().cpu())
    R_base, p_base = rotation[base_index], position[base_index]
    R_base_mj, p_base_mj = data.xmat[base_id].reshape(3, 3), data.xpos[base_id]
    errors = []
    for index, name in zip(body_ids, body_names):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise RuntimeError(f"The body {name!r} of the Isaac Lab robot is not in {model_path}")
        isaac_position = (R_base.T @ (position[index] - p_base)).numpy()
        isaac_rotation = (R_base.T @ rotation[index]).numpy()
        mujoco_position = R_base_mj.T @ (data.xpos[body_id] - p_base_mj)
        mujoco_rotation = R_base_mj.T @ data.xmat[body_id].reshape(3, 3)
        errors.append((name, np.linalg.norm(isaac_position - mujoco_position), np.abs(isaac_rotation - mujoco_rotation).max()))
    worst = max(errors, key=lambda error: error[1] + error[2])
    print(f"[INFO] Body frames, Isaac Lab against MuJoCo: largest difference {1000 * worst[1]:.2f} mm, "
          f"{worst[2]:.4f} in rotation ({worst[0]})")
    if worst[1] > 5e-3 or worst[2] > 1e-2:
        raise RuntimeError(f"The body frames of the Isaac Lab robot differ from {model_path}: {errors}")


def main(env_cfg, agent_cfg) -> None:
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, importlib.metadata.version("rsl-rl-lib"))
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    if hasattr(env_cfg, "use_contact_curriculum"):
        env_cfg.use_contact_curriculum = False
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device
    if not isinstance(env_cfg.sim.physics, NewtonCfg):
        raise RuntimeError("The contact positions need the Newton backend")
    # A sensor of its own, so the one of the task (rewards, observations) is unchanged: every body of the robot
    # against the terrain shapes, with the mean contact position of each pair.
    robot_prim = env_cfg.scene.robot.prim_path if hasattr(env_cfg.scene, "robot") and env_cfg.scene.robot else env_cfg.robot.prim_path
    setattr(
        env_cfg.scene,
        SENSOR_NAME,
        NewtonContactSensorCfg(
            prim_path=f"{robot_prim}/.*",
            filter_shape_prim_expr=[args_cli.ground_shape_expr],
            track_contact_points=True,
            update_period=0.0,
        ),
    )
    control_dt = env_cfg.sim.dt * env_cfg.decimation

    resume_path = retrieve_file_path(args_cli.checkpoint)
    log_dir = os.path.dirname(resume_path)
    env_cfg.log_dir = log_dir
    output = Path(args_cli.output or os.path.join(log_dir, "contact_candidates.json"))
    output.parent.mkdir(parents=True, exist_ok=True)
    points_path = output.with_name(output.stem.replace("candidates", "points") + ".npz")
    if points_path == output.with_suffix(".npz"):
        points_path = output.with_name(output.stem + "_points.npz")
    model_path = Path(args_cli.mjx_model_path) if args_cli.mjx_model_path else (
        PROJECT_ROOT / "robot_model" / deploy_config.robot / f"{deploy_config.robot}.xml"
    )

    env = gym.make(args_cli.task, cfg=env_cfg)
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    env_unwrapped = env.unwrapped
    print(f"[INFO] Loading model checkpoint from: {resume_path}")
    runner = _runner_class(agent_cfg, resume_path)(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=env_unwrapped.device)
    policy_nn = runner.alg.get_policy()

    sensor = env_unwrapped.scene[SENSOR_NAME]
    robot = env_unwrapped.scene["robot"]
    body_names = list(sensor.sensor_names)
    body_ids = robot.find_bodies(body_names, preserve_order=True)[0]
    print(f"[INFO] Contacts of {len(body_names)} bodies against {sensor.num_filter_objects} terrain shapes "
          f"({', '.join(sensor.filter_object_names)}), every {control_dt} s")
    _check_body_frames(robot, body_ids, body_names, model_path)

    bodies, points, total_time = [], [], 0.0
    obs = env.get_observations()
    for timestep in range(args_cli.max_steps):
        with torch.inference_mode():
            obs, _, dones, _ = env.step(policy(obs))
            reset = getattr(policy_nn, "reset", None)
            if callable(reset):
                reset(dones)
            if timestep < args_cli.warmup_steps:
                continue
            # [N, S, F, 3] contact positions (NaN without contact) and forces against every terrain shape.
            position = _as_torch(sensor.data.contact_pos_w)
            force = _as_torch(sensor.data.force_matrix_w)
            touching = torch.isfinite(position).all(-1) & (force.norm(dim=-1) > args_cli.force_threshold)
            # One observation per (env, body): the force-weighted mean over the terrain shapes it touches.
            weight = torch.where(touching, force.norm(dim=-1), torch.zeros_like(touching, dtype=position.dtype))
            in_contact = weight.sum(-1) > 0.0
            mean = (torch.nan_to_num(position) * weight[..., None]).sum(-2) / weight.sum(-1, keepdim=True).clamp_min(1e-9)
            # In the body frame: R^T (p - x).
            body_position = _as_torch(robot.data.body_link_pos_w)[:, body_ids]
            body_rotation = _rotation_from_quat_xyzw(_as_torch(robot.data.body_link_quat_w)[:, body_ids])
            local = torch.einsum("nsji,nsj->nsi", body_rotation, mean - body_position)
            env_index, body_index = torch.nonzero(in_contact, as_tuple=True)
            bodies.append(body_index.cpu().numpy())
            points.append(local[env_index, body_index].cpu().numpy())
            total_time += control_dt * env_unwrapped.num_envs
        if (timestep + 1) % 500 == 0:
            print(f"[INFO] step {timestep + 1}/{args_cli.max_steps}: {sum(len(b) for b in bodies)} contacts")

    names = np.asarray(body_names)
    body_index = np.concatenate(bodies)
    observations = ContactObservations(
        bodies=names[body_index],
        points=np.concatenate(points).astype(np.float64),
        weights=np.full(len(body_index), control_dt),
        total_time=total_time,
    )
    metadata = {
        "task": args_cli.task,
        "checkpoint": str(resume_path),
        "num_envs": env_unwrapped.num_envs,
        "steps": args_cli.max_steps - args_cli.warmup_steps,
        "control_dt": control_dt,
        "force_threshold": args_cli.force_threshold,
        "robot_model": str(model_path),
    }
    save_observations(points_path, observations, metadata)
    print(f"[INFO] Saved {len(body_index)} contact observations to {points_path}")
    select_and_save(
        observations,
        output,
        model_path,
        args_cli.max_candidates,
        args_cli.min_distance,
        args_cli.min_probability,
        {key: value for key, value in metadata.items() if key != "robot_model"} | {"points": str(points_path)},
    )
    env.close()


if __name__ == "__main__":
    env_cfg, agent_cfg = resolve_task_config(args_cli.task, args_cli.agent)
    with launch_simulation(env_cfg, args_cli):
        main(env_cfg, agent_cfg)
