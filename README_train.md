# Training

## Installation

1. Install [pixi](https://pixi.prefix.dev/latest/installation/) and git-lfs (`sudo apt install git-lfs`), then clone
   this repository and, next to it,
   [position-based-locomotion-isaaclab](https://github.com/iit-DLSLab/position-based-locomotion-isaaclab): the
   datasets are collected with its locomotion tasks and policies (or any task with the same scene entities, see
   [Collect a state-estimation dataset](#collect-a-state-estimation-dataset)).

```
isaaclab_ws/
├── iekf-quadruped-isaaclab/
└── position-based-locomotion-isaaclab/
```

2. The two steps use two environments of [pixi.toml](./pixi.toml), both with `iekf_jax` installed in editable mode:

```bash
# Dataset collection: Isaac Lab 3.0 from PyPI (Newton backend, no Isaac Sim) with the tasks of
# position-based-locomotion-isaaclab. Requires Ubuntu 22.04 or newer (glibc >= 2.35).
pixi shell -e train

# CoCo training, evaluation: JAX (CUDA), MuJoCo/MJX, ROS 2 lyrical (the deploy environment)
pixi shell
```

   With your own Isaac Lab installation instead of `pixi shell -e train`, install both packages in its Python
   environment (`python -m pip install -e .` and
   `python -m pip install -e ../position-based-locomotion-isaaclab/source/position_based_locomotion_isaaclab`).

Run all commands below from the repository root. The tests of `iekf_jax` run with `pixi run test-iekf`.

The steps that replay the IEKF (the CoCo training and the evaluation) run in float64,
which consumer GPUs run very slowly. Run them on the CPU with `JAX_PLATFORMS=cpu`,
one at a time: two JAX CPU jobs at once slow each other down several times.

## Train a locomotion policy

The locomotion policies are trained in
[position-based-locomotion-isaaclab](https://github.com/iit-DLSLab/position-based-locomotion-isaaclab).

## State estimation

The contact-aided IEKF itself is analytical and is not trained. An optional
neural model plugs into it, trained end to end through the IEKF on collected
datasets: the contact module of CoCo-InEKF (Baumgartner et al.,
arXiv:2605.15122). It is a TCN that predicts, for each contact candidate (by
default the four feet, then the four calf midpoints), the covariance of the
contact-point velocity from proprioception.

The `IEKFEstimator` class runs on the robot (`deploy/run_state_estimator_ros2.py`)
and in MuJoCo (`iekf_jax/mujoco_estimator.py`), with the settings of the IEKF section of
`deploy/config.py`: contact mode, checkpoints, noise and initial state standard
deviations. It is batched, so the same class can replay a recorded dataset with
one robot per environment. The modes (`iekf_contact_mode`):

- `momentum_based_residuals`: the binary foot contacts of the generalized
  momentum observer of De Luca on the joint torques, with the fixed contact
  covariance from `IEKFNoise`;
- `learned_contact`: CoCo. All candidates stay active and the network
  decides how much each contact point may move.

The full pipeline, detailed below:

1. collect a training dataset and a held-out test dataset;
2. optionally choose the contact candidates;
3. train CoCo;
4. evaluate every mode on the test dataset;
5. set the checkpoints in `deploy/config.py`.

### Collect a state-estimation dataset

Replace the checkpoint path with a trained RSL-RL policy. A training dataset and
a test dataset with another seed:

```bash
python iekf_jax/learning/collect_dataset.py \
    --task=PositionBased-Go2-Rough-Blind \
    --task_package=position_based_locomotion_isaaclab.tasks \
    --checkpoint=logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
    --collect_contact \
    --num_envs=64 --max_steps=4000 \
    --dataset_path=logs/coco/coco.pt

python iekf_jax/learning/collect_dataset.py \
    --task=PositionBased-Go2-Rough-Blind \
    --task_package=position_based_locomotion_isaaclab.tasks \
    --checkpoint=logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
    --collect_contact \
    --num_envs=16 --max_steps=4000 --seed=123 \
    --dataset_path=logs/coco/coco_test.pt
```

The task can come from any installed IsaacLab extension: `--task_package` is the
module that registers it (`position_based_locomotion_isaaclab.tasks` by default,
e.g. `basic_locomotion_isaaclab.tasks` for the tasks of
[basic-locomotion-isaaclab](https://github.com/iit-DLSLab/basic-locomotion-isaaclab)).
The task must declare in its scene the entities `robot`, `imu`, `pva` (a PVA
sensor at the IMU) and `contact_sensor` (see the docstring of
`iekf_jax/learning/collect_dataset.py`).

What is recorded:

- **No estimator runs during the collection.** The dataset records what the
  robot sensors measure (IMU, joint encoders) next to the ground truth: base
  pose and velocities, and the contact state of the feet and calves from the
  simulator. The IEKF and the learned models can then be trained and compared
  offline on the same inputs.
- **Rate.** The sensors are recorded at the IEKF rate of the robot,
  `output_rate_hz` in `deploy/config.py` (400 Hz). The physics runs at that rate
  while the policy is still queried at 50 Hz, so every control step gives eight
  rows per env.
- **Accelerometer.** `imu.accel` is the specific force of the IMU over each
  physics step, from the change of its simulated velocity. The Isaac Lab IMU on
  Newton disagrees with the simulated motion by about 3 m/s² RMS, and with it
  the IEKF error on the dataset is 10x larger (0.085 instead of
  0.008 m/s). Its reading is kept as `imu.accel_isaaclab_imu`.
- **Output and length.** Without `--dataset_path` the dataset is saved next to
  the checkpoint, as
  `logs/rsl_rl/<experiment>/<run>/state_estimation_model_<iteration>.pt`. It is
  saved periodically according to `--save_interval_steps` and once more when the
  rollout ends. The rollout runs for `--max_steps` control steps (100000 by
  default, i.e. 33 min of robot time per env, so lower it for large
  `--num_envs`: 4000 steps are 80 s). The first `--warmup_steps` (50) are not
  saved.

Optional data:

- `--collect_contact` also saves, under `contact`, the foot contact flags of the
  simulator (force above `--contact_force_threshold`, raw and debounced; the
  reference of the momentum observer contacts) and
  the CoCo inputs: joint torques and the positions of the eight contact
  candidates in the IMU frame. These come from the MuJoCo model selected in
  `deploy/config.py` (`--mjx_model_path` overrides it).

### Train the CoCo contact module

On one or more datasets collected with `--collect_contact`:

```bash
JAX_PLATFORMS=cpu python -m iekf_jax.learning.contact.train_contact_tcn \
    --dataset logs/coco/coco.pt \
    --noise --imu_inputs gyro,projected_gravity \
    --output logs/coco/contact_tcn.npz
```

- **Method.** As in the paper, the IEKF replays the recorded sensors with the
  covariances predicted by the TCN. The loss is the error of the body-frame
  velocity of the IMU (the frame the IEKF estimates,
  `gt_state.imu_linear_velocity_b`). The gradient flows back through the IEKF to
  the network over windows of `--window` steps (128), with the filter state
  carried from one window to the next.
- **IEKF settings.** The IEKF uses the noise of `deploy/config.py`, as on the
  robot.
- **Sensor noise.** `--noise` adds the sensor noise of `training_noise_std` of `deploy/config.py` to every
  input, drawn anew at every epoch: white noise per reading and a bias per
  episode on the IMU, joints and joint torques. The contact points follow the
  noisy joints. A CoCo trained without noise collapses on noisy inputs, so train
  with it.
- **Network inputs.** `--imu_inputs` chooses the IMU inputs of the network (the
  default is `gyro,accel`). The deployed model uses
  `gyro,projected_gravity`, where the projected gravity comes from the IMU's own
  orientation estimate.
- **Validation and output.** Every epoch reports the velocity error on held-out
  envs, and the best checkpoint is saved (`--save_last`: the last one). The
  default is `contact_tcn.npz` next to the first dataset.
- **Fine-tuning.** `--init_from` starts from a trained CoCo checkpoint (its
  weights, input normalization and architecture); its validation error is
  printed as a reference.

### Choose the contact candidates (optional)

By default CoCo keeps eight contact candidates: the four feet and the four
calf midpoints. To choose the candidates from the contacts of a policy instead
(for a policy that kneels, falls or crawls on its trunk), run it in Isaac Lab
(`pixi shell -e train`, Newton backend):

```bash
python iekf_jax/learning/contact/find_contact_candidates.py \
    --task=PositionBased-Go2-Rough-Blind \
    --task_package=position_based_locomotion_isaaclab.tasks \
    --checkpoint=logs/rsl_rl/<experiment>/<run>/model_<iteration>.pt \
    --num_envs=256 --max_steps=3000 \
    --max_candidates=8 --output=logs/coco/contact_candidates.json
```

- **What it records.** At every control step a contact sensor of its own (the
  task's one is unchanged) gives, for every body of the robot, where it touches
  the terrain. The point is stored in the frame of the body, in
  `contact_points.npz` next to the output.
- **Selection.** The four feet are always candidates. The other ones are the
  points where the robot is most often in contact: at most `--max_candidates`,
  at least `--min_distance` (5 cm) apart on the same body, each in contact for
  at least `--min_probability` of the time. Contacts of the feet, and within
  `--min_distance` of a foot centre, are left out. The script prints the
  contact probability of every body and of every candidate.
- **Body frames.** A candidate is a point fixed on a body of the MuJoCo model.
  The Isaac Lab USD is generated from the same XML, and the script checks that
  the body frames agree before recording.
- **Selecting again.** The selection can be repeated on the saved points
  without Isaac Lab:
  `python -m iekf_jax.learning.contact.select_contact_candidates --points logs/coco/contact_points.npz --max_candidates 4`.
- **Training with them.** Pass the file to the CoCo training with
  `--contact_candidates logs/coco/contact_candidates.json`. The candidate
  positions are computed from the recorded joint positions, so the existing
  datasets are used as they are. The checkpoint holds the candidates, and the
  estimator uses them: nothing to set in `deploy/config.py`. A fine-tuning with
  `--init_from` keeps the candidates of its checkpoint.
- **Cost.** Every candidate adds 3 dimensions to the state (39 with the default
  eight) and to the contact correction.

### Evaluate the estimators

On the held-out test dataset, with the sensor noise of `training_noise_std` of `deploy/config.py`:

```bash
JAX_PLATFORMS=cpu python -m iekf_jax.learning.evaluate_estimators \
    --dataset logs/coco/coco_test.pt --noise \
    --rpe_horizons 1,5
```

- **What it replays.** Both modes (`--methods`, default both) replay the same
  noisy test data, from the ground truth at every episode start.
  `learned_contact` uses `--contact_model` (default
  `iekf_contact_covariance_model` of `deploy/config.py`), and is skipped when
  its checkpoint does not exist.
- **Metrics.** It reports:
  - the velocity RMSE (body frame of the IMU);
  - the relative pose errors over `--rpe_horizons` seconds (translation and yaw);
  - for `momentum_based_residuals`, the agreement of its foot contacts with the
    simulator ones.
- **Horizons.** Episodes in Isaac Lab are at most 14 s long, so the horizons
  must be shorter.
- **Output.** The results are saved as JSON next to the dataset (`--output`
  overrides it).

### Use the models

Set in `deploy/config.py`:

```python
iekf_contact_mode = "learned_contact"        # or "momentum_based_residuals"
iekf_contact_covariance_model = "logs/coco/contact_tcn.npz"
```

- **On the robot.** Start `deploy/run_state_estimator_ros2.py` as usual. The node
  steps the IEKF at `output_rate_hz` with the latest BlindState and Imu, the same rate as
  the training data; if it ever runs k times faster, the CoCo input still
  advances once per training step.
- **In MuJoCo.** `MujocoStateEstimator` (`iekf_jax/mujoco_estimator.py`) runs
  the same estimator with the same settings, stepped with the simulated time, in
  the `play_mujoco.py` of a policy repo.

Run `python -m <module> --help` for the complete set of options.
