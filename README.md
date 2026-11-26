<div style="text-align: left;">
  <img src="https://img.shields.io/badge/IsaacLab%20-v3.0.0-green" alt="IsaacLab v3.0.0" style="margin-bottom: 1px;">
  <img src="https://img.shields.io/badge/rsl_rl%20-v5.4.2-brown" alt="rsl-rl v5.4.2" style="margin-bottom: 1px;">
  <img src="https://img.shields.io/badge/Mujoco%20-v3.7.0-blue" alt="Mujoco v3.7.0" style="margin-bottom: 1px;">
</div>

## Overview

> **JAX implementation of an IEKF for quadruped robots, that works on real hardware. This repo implements use a momentum-observer for contact, and as optional [CoCo-InEKF](https://arxiv.org/abs/2605.15122) (Baumgartner et al., RSS 2026) collecting data in IsaacLab.

This repo includes scripts for both sim-to-sim and sim-to-real transfer.

Features:
- [Invariant Extended Kalman Filtering](https://arxiv.org/pdf/1904.09251) in JAX/MJX, with two contact modes:
  - `learned_contact`: learned contact covariances (CoCo), trained end to end through the IEKF, with contact candidates chosen from simulated contacts;
  - `momentum_based_residuals`: binary foot contacts from the generalized momentum observer of De Luca on the joint torques
- State-estimation dataset collection from any IsaacLab locomotion task
- Sim-to-Sim in [Mujoco](https://github.com/google-deepmind/mujoco)
- Sim-to-Real using ROS2

The locomotion policies (and their concurrent state estimator) are trained in
[position-based-locomotion-isaaclab](https://github.com/iit-DLSLab/position-based-locomotion-isaaclab).


## Installation 

If you want only to deploy a trained policy on your robot, continue on [README_DEPLOY](./README_deploy.md) otherwise on [README_TRAIN](./README_train.md).

**For the train, check first the compatibility with IsaacLab and rsl-rl at the top of this readme. They indicate the releases that we tested.**

