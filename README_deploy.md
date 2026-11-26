## Installation Deploy

1. Install [pixi](https://pixi.prefix.dev/latest/installation/).

2. Activate the environment from anywhere inside the repo (it uses [pixi.toml](./pixi.toml) in the repo root). The
   first run creates it, with ROS 2, MuJoCo/MJX, a CUDA-enabled JAX and `iekf_jax`:

```bash
# ROS2 lyrical (default)
pixi shell

# ROS2 humble
pixi shell -e humble
```

The environments restrict ROS 2 to localhost for safety (`ROS_LOCALHOST_ONLY` on humble,
`ROS_AUTOMATIC_DISCOVERY_RANGE` on lyrical).


## Test a controller with the state estimator in MuJoCo

> **Reminder.** Every policy repo has its own `deploy/play_mujoco.py`. To run it with the IEKF in the loop, use
> `MujocoStateEstimator` of `iekf_jax/mujoco_estimator.py` there, instead of copying the estimator code. It is the
> estimator of the former `deploy/play_mujoco.py` of this repo, extracted; no script uses it yet, and it has not been
> run yet.
>
> ```python
> from iekf_jax.mujoco_estimator import MujocoStateEstimator   # needs JAX and this repo importable
> estimator = MujocoStateEstimator.from_deploy_config(mj_model, mj_data)  # settings of this repo's deploy/config.py
> # in the loop, after mujoco.mj_step:
> estimator.update()                          # filter at output_rate_hz of simulated time
> policy_data = estimator.estimate_data()     # MjData with the estimated base and the true joints
> ```
>
> Build the policy input from `policy_data` in place of `mj_data` (base pose and velocities), and call
> `estimator.reset()` after resetting the simulation.


## Run Sim-to-Real

Choose in deploy/config.py the robot/policy you want to run. This script matches well with the repo [unitree-ros2-dls](https://github.com/iit-DLSLab/unitree_ros2_dls/tree/main) that you can use to control unitree go2/and soon a2. **If you use it, remember to source first ros2_connect.sh in every terminal.**

```bash
## Sim-to-Real with ROS2
python3 deploy/run_state_estimator_ros2.py
```

## Run the JAX/MJX InEKF ROS2 node

The repository has one state-estimator backend and one ROS 2 entrypoint:

```bash
python3 deploy/run_state_estimator_ros2.py
```

What the node does:
- **Topics:** it subscribes to `/blind_state` (`dls2_interface/msg/BlindState`: joint positions, velocities and
  efforts, matched by `joints_name`) and `/imu` (`dls2_interface/msg/Imu`), and publishes `dls2_interface/msg/BaseState` on `/base_state_iekf`.
- **Published state:** the state of the base body origin. The estimator computes it from its IMU-frame estimate
  (`IEKFEstimator.base_state_dict`) and the IMU site pose in the model.
- **Kinematics:** it uses the robot selected in `deploy/config.py` for the MJX foot kinematics.
- **Estimator:** the node runs `IEKFEstimator` from `iekf_jax/iekf_estimator.py`, the same class used in IsaacLab,
  with one robot. The filter equations are in `iekf_jax/iekf_math.py`.
- **Settings:** in the IEKF section of `deploy/config.py`, the same values used in IsaacLab:
  - the contact mode (`momentum_based_residuals` leg odometry or `learned_contact` CoCo);
  - the CoCo checkpoint (it also holds the contact candidates);
  - the noise and the initial state standard deviations.

<!-- On the real robot, do not source `deploy/ros2_localhost_connect.sh`; that script sets `ROS_LOCALHOST_ONLY=1`. Source the Unitree/robot ROS2 setup you normally use, then run: -->

```bash
cd iekf-quadruped-isaaclab
pixi shell
source unitree_ros2_dls/ros2_connect.sh
python3 deploy/run_state_estimator_ros2.py
```