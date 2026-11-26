# `iekf_jax` code structure

The package has one deliberate split:

```text
iekf_jax/
├── iekf_math.py            pure IEKF equations for one robot (no classes, no state)
├── iekf_estimator.py       IEKFEstimator: the only class, holds N states, used by deploy and IsaacLab
├── contact_candidates.py   contact candidates of CoCo (body + point in its frame), their file and selection
├── lie.py                  Lie-group operations used by the IEKF
├── mjx_kinematics.py       shared MuJoCo/MJX forward kinematics
├── momentum_based_residuals.py  foot contacts from De Luca's momentum observer (deploy only)
├── types.py                state, noise, configuration, and robot-name constants
├── __init__.py             public formulation API
├── learning/               CoCo network and trainer, dataset collection, evaluation
└── tests/                  tests for the formulation and learning code
```

## IEKF formulation

The files directly under `iekf_jax/` contain the estimator used everywhere:

- `iekf_math.py` contains only pure functions on one robot's `IEKFState`:
  `propagate`, `initialize_contacts`, `correct_contacts`, and `step` (the three
  in sequence), plus `init_state` and `state_dict`. Example:
  `state = iekf_math.step(state, imu, p_bf, contact_flags, dt, noise, gravity)`.
- `iekf_estimator.py` contains `IEKFEstimator`, the only class. It holds the
  configuration, noise and one state per robot, computes MJX kinematics for all
  robots, selects the contact mode and updates every robot with one
  `jax.vmap`-ed `iekf_math.step`. The filter estimates the IMU frame
  (`state_dict`); `base_state_dict(gyro)` gives the pose and velocities of the
  base body origin, from the IMU site pose on the base. The robot node and
  `mujoco_estimator.py` use the latter.
- `mjx_kinematics.py` loads the MuJoCo XML, resolves joint/body/site IDs, builds
  the fixed MJX configuration, and computes foot positions in the body/IMU
  frame. This is the only kinematics implementation used by the IEKF.
- `momentum_based_residuals.py` contains `MomentumBasedResiduals`, the
  generalized momentum observer of De Luca on the MuJoCo model of one robot. It
  estimates the foot forces from the joint torques and the estimated base state
  and thresholds them into foot contacts, which the IEKF uses with a fixed
  contact noise (`iekf_contact_mode = "momentum_based_residuals"` in
  `deploy/config.py`), in place of the foot force sensors.
- `lie.py` contains SO(3) and extended-SE operations such as exponential maps,
  Jacobians, skew matrices, and adjoints.
- `types.py` defines the immutable IEKF state, noise, and configuration types.
  It also owns the shared leg, joint, and foot ordering constants.
- `__init__.py` exports the supported public API.

The core dependency direction is:

```text
joint angles → MJX foot positions → shared IEKF update → IEKF state
```

The ROS2 deploy uses `IEKFEstimator(num_robots=1)` and IsaacLab uses
`IEKFEstimator(num_robots=num_envs)`, so both run exactly the same code. The
estimator takes numpy (or torch) arrays and returns numpy arrays with a leading
robot dimension; there is no second IEKF formulation.

## Learning folder

Everything related to datasets, the learned contact covariance and analysis
lives in `iekf_jax/learning/`. Shared rollout code stays at the package
root, while focused utilities are grouped by responsibility:

| Location | Responsibility |
| --- | --- |
| `collect_dataset.py` | Run IsaacLab rollouts and record sensor readings and ground truth as state-estimation datasets. |
| `dataset_builder.py` | Accumulate and serialize state-estimation rollout samples. |
| `evaluate_estimators.py` | Replay every IEKF mode on a held-out dataset and compare velocity and relative pose errors. |
| `contact/` | CoCo-InEKF contact module (`contact_tcn.py`), its end-to-end trainer through the IEKF (`train_contact_tcn.py`), and the choice of the contact candidates from simulated contacts (`find_contact_candidates.py`, `select_contact_candidates.py`). |

### Contact handling modes

`IEKFEstimator` supports two contact models without duplicating the IEKF
equations:

- `momentum_based_residuals` (default) uses the binary foot contacts of the
  momentum observer, given to `step` by the caller, and the fixed contact
  process noise from `IEKFNoise`.
- `learned_contact` keeps n candidates in the state: the four feet, followed
  by the extra candidates of the checkpoint. By default these are the four
  calf midpoints (n = 8). With `find_contact_candidates.py` they are chosen
  from the contacts of a policy in Isaac Lab (`contact_candidates.py`): points
  fixed on a body, in its frame. n is a static shape: the IEKF reads it from
  `IEKFState.contacts`, and `types.error_dim(n)` and `types.bias_slices(n)`
  give the layout (the constants of `types.py` are those of n = 8). It uses one learned, full body-frame
  `3 x 3` contact-velocity process covariance per candidate, as in CoCo-InEKF
  (Baumgartner et al., arXiv:2605.15122).
In both modes the measured foot point is the centre of the spherical foot
(radius from the foot collision geom of the model). The sphere rolls during
stance, so `iekf_math.propagate` moves the active foot anchors with the rolling,
`w_foot x (r z)`, using the gyro and the foot angular velocities from the joint
velocities (`mjx_kinematics.foot_angular_velocities_body_mjx`). Without it the
anchors lag about 1 cm per stance on the Go2, which reads as a slower base and,
in turns, as a gyro bias that makes the yaw drift. `IEKFEstimator.step`
therefore needs `joint_velocities` (`foot_radius=0` disables the compensation).

The learned mode is selected with the `contact_mode` and
`contact_covariance_model_path` arguments of `IEKFEstimator`, and on the robot
with `iekf_contact_mode` and `iekf_contact_covariance_model` in
`deploy/config.py` (which also holds the noise and initial state standard
deviations). `collect_dataset.py` runs no estimator: with `--collect_contact`
it records the inputs of the contact module, so both modes can be trained and
evaluated offline on the same data.

`learning/contact/contact_tcn.py` is the contact module, in pure JAX so that
it is trained through the IEKF and runs inside the jitted IEKF step (no
PyTorch). A TCN (dilated causal convolutions) reads the history of IMU angular
velocity and acceleration, joint positions, velocities and torques, MJX
candidate positions and their finite-difference velocities, and outputs six
numbers per candidate: the lower-triangular `L` of the covariance `L L^T`. It
does not use binary contact flags or the IEKF state. Candidate ordering is the
four feet `[FL, FR, RL, RR]`, then the four corresponding calf midpoints. The
history advances once per step of the training data (`step_dt` in the
checkpoint), whatever the IEKF rate. `contact_module_step` builds the input in
training and at runtime, so the two cannot diverge.

`learning/contact/train_contact_tcn.py` trains it as in the paper (Fig. 2):
the IEKF replays the recorded sensors with the predicted covariances, the loss
is the body-frame velocity error of the IMU (the frame the IEKF estimates), and the gradient flows back through the IEKF
over windows of 128 steps, with the filter state carried from one window to the
next. The checkpoint (`contact_tcn.npz`) holds the weights, the input
normalization, the architecture and the IEKF noise used in training.

## Rules for future changes

- Put estimator equations only in `iekf_math.py`.
- Put robot forward kinematics and MuJoCo model resolution only in
  `mjx_kinematics.py`.
- Keep a single stateful wrapper (`IEKFEstimator`) for ROS2 and IsaacLab.
- Put shared dataset code in `learning/`, the contact module and its trainer
  in `learning/contact/`.
- Preserve `DEFAULT_JOINT_NAMES` ordering when passing joint angles to MJX.
