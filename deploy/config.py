"""Shared robot and state estimator configuration for deployment and evaluation."""

from pathlib import Path

from iekf_jax.types import DEFAULT_FOOT_BODY_NAMES, DEFAULT_FOOT_NAMES, DEFAULT_JOINT_NAMES

PROJECT_ROOT = Path(__file__).resolve().parents[1]

robot = "go2"

leg_order = list(DEFAULT_FOOT_NAMES)
joint_names = list(DEFAULT_JOINT_NAMES)
foot_names = list(DEFAULT_FOOT_BODY_NAMES)

# State estimator (IEKF), used by deploy/run_state_estimator_ros2.py.
# "learned_contact": CoCo, a network predicts the covariance of every contact point.
# "momentum_based_residuals": leg odometry with the binary foot contacts of the generalized momentum observer of De
# Luca (iekf_jax/momentum_based_residuals.py) and the fixed "contact" noise.
iekf_contact_mode = "momentum_based_residuals"

# CoCo checkpoint (contact_tcn.npz of train_contact_tcn.py), required by "learned_contact"
# (relative to the project root or absolute).
iekf_contact_covariance_model = "tested_policies/go2/symm/contact_tcn.npz"

# "momentum_based_residuals" only: observer gain, the bandwidth with which the residual follows the external
# forces [1/s], and vertical foot force above which a leg is in stance [N].
momentum_based_residuals_gain = 100.0
momentum_based_residuals_force_threshold = 20.0

# IEKF rate [Hz]: the robot steps the IEKF (and publishes) at this rate with the latest BlindState and Imu, and
# iekf_jax/learning/collect_dataset.py records IsaacLab at this rate, so the CoCo network sees the same step.
output_rate_hz = 400.0

# Noise standard deviations: one value, or [x, y, z].
iekf_noise_std = {
    "gyro": 0.015,               # gyroscope white noise [rad/s]
    "accel": 0.15,               # accelerometer white noise [m/s^2]
    "gyro_bias": 0.0005,         # gyroscope bias random walk [rad/s]
    "accel_bias": 0.005,         # accelerometer bias random walk [m/s^2]
    "contact": 0.05,             # foot slip velocity [m/s], "momentum_based_residuals" mode only
    "default_kinematic": 0.015,  # leg kinematics measurement [m]
}

# Initial standard deviations of the state: one value, or [x, y, z].
iekf_initial_std = {
    "orientation": 1.0,          # [rad]
    "velocity": 1.0,             # [m/s]
    "position": 1.0,             # [m]
    # Biases: a realistic turn-on bias. Much looser, the filter explains contact errors in turns as a gyro bias and
    # the yaw drifts (tens of degrees per minute in MuJoCo with 1.0).
    "gyro_bias": 0.01,           # [rad/s]
    "accel_bias": 0.1,           # [m/s^2]
}


# Sensor noise added to the simulated (noise-free) datasets to train and evaluate CoCo (train_contact_tcn.py and
# evaluate_estimators.py, --noise): (white std, bias std drawn once per episode) of every proprioceptive reading,
# the noise model of the locomotion policy observations. Not used by the IEKF on the robot.
training_noise_std = {
    "gyro": (0.05, 0.01),               # [rad/s], base_ang_vel of the policy
    "accel": (0.15, 0.1),               # [m/s^2], accelerometer noise and initial bias std of the IEKF
    "projected_gravity": (0.05, 0.01),  # unit gravity direction
    "joint_positions": (0.01, 0.01),    # [rad]
    "joint_velocities": (0.1, 0.01),    # [rad/s]
    "tau_est": (0.5, 0.01),             # [Nm], estimated torque from the joint torque sensors
}