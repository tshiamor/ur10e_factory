# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory control module for UR10e robot.

This module provides control functions for the UR10e robot arm with Robotiq gripper.
Modified from the Franka version to support:
- 6 DoF arm (instead of 7 DoF)
- Different dynamics and control parameters

Key differences from Franka control:
- Joint torque computation for 6 joints
- Nullspace control for 6 DoF arm
- Different Jacobian dimensions (6x6 instead of 6x7)
"""

import math

import torch

import isaacsim.core.utils.torch as torch_utils

from isaaclab.utils.math import axis_angle_from_quat


def compute_dof_torque(
    cfg,
    dof_pos,
    dof_vel,
    fingertip_midpoint_pos,
    fingertip_midpoint_quat,
    fingertip_midpoint_linvel,
    fingertip_midpoint_angvel,
    jacobian,
    arm_mass_matrix,
    ctrl_target_fingertip_midpoint_pos,
    ctrl_target_fingertip_midpoint_quat,
    task_prop_gains,
    task_deriv_gains,
    device,
    num_arm_dof=6,
    dead_zone_thresholds=None,
):
    """Compute UR10e DOF torque to move end-effector towards target pose.

    This function implements operational space control for a 6 DoF arm.

    Args:
        cfg: Environment configuration.
        dof_pos: Current joint positions [num_envs, num_joints].
        dof_vel: Current joint velocities [num_envs, num_joints].
        fingertip_midpoint_pos: Current end-effector position [num_envs, 3].
        fingertip_midpoint_quat: Current end-effector quaternion [num_envs, 4].
        fingertip_midpoint_linvel: Current end-effector linear velocity [num_envs, 3].
        fingertip_midpoint_angvel: Current end-effector angular velocity [num_envs, 3].
        jacobian: End-effector Jacobian [num_envs, 6, num_arm_dof].
        arm_mass_matrix: Arm mass matrix [num_envs, num_arm_dof, num_arm_dof].
        ctrl_target_fingertip_midpoint_pos: Target position [num_envs, 3].
        ctrl_target_fingertip_midpoint_quat: Target quaternion [num_envs, 4].
        task_prop_gains: Proportional gains [num_envs, 6].
        task_deriv_gains: Derivative gains [num_envs, 6].
        device: Torch device.
        num_arm_dof: Number of arm degrees of freedom (default: 6 for UR10e).
        dead_zone_thresholds: Optional dead zone thresholds.

    Returns:
        dof_torque: Joint torques [num_envs, num_joints].
        task_wrench: Task-space wrench [num_envs, 6].
    """
    num_envs = cfg.scene.num_envs
    dof_torque = torch.zeros((num_envs, dof_pos.shape[1]), device=device)
    task_wrench = torch.zeros((num_envs, 6), device=device)

    # Compute pose error
    pos_error, axis_angle_error = get_pose_error(
        fingertip_midpoint_pos=fingertip_midpoint_pos,
        fingertip_midpoint_quat=fingertip_midpoint_quat,
        ctrl_target_fingertip_midpoint_pos=ctrl_target_fingertip_midpoint_pos,
        ctrl_target_fingertip_midpoint_quat=ctrl_target_fingertip_midpoint_quat,
        jacobian_type="geometric",
        rot_error_type="axis_angle",
    )
    delta_fingertip_pose = torch.cat((pos_error, axis_angle_error), dim=1)

    # Apply task-space PD control
    task_wrench_motion = _apply_task_space_gains(
        delta_fingertip_pose=delta_fingertip_pose,
        fingertip_midpoint_linvel=fingertip_midpoint_linvel,
        fingertip_midpoint_angvel=fingertip_midpoint_angvel,
        task_prop_gains=task_prop_gains,
        task_deriv_gains=task_deriv_gains,
    )
    task_wrench += task_wrench_motion

    # Apply dead zone if specified
    if dead_zone_thresholds is not None:
        task_wrench = torch.where(
            task_wrench.abs() < dead_zone_thresholds,
            torch.zeros_like(task_wrench),
            task_wrench.sign() * (task_wrench.abs() - dead_zone_thresholds),
        )

    # Map task-space wrench to joint torques: tau = J^T * F
    jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
    dof_torque[:, 0:num_arm_dof] = (jacobian_T @ task_wrench.unsqueeze(-1)).squeeze(-1)

    # Nullspace control for 6 DoF arm
    # For a 6 DoF arm with 6 task-space DoF, the nullspace is empty
    # However, we still add damping to prevent drift
    arm_mass_matrix_inv = torch.inverse(arm_mass_matrix)
    jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)

    # Compute task-space mass matrix
    arm_mass_matrix_task = torch.inverse(jacobian @ arm_mass_matrix_inv @ jacobian_T)

    # Compute pseudo-inverse weighted by mass matrix
    j_eef_inv = arm_mass_matrix_task @ jacobian @ arm_mass_matrix_inv

    # Get default joint positions for nullspace control
    default_dof_pos_tensor = torch.tensor(cfg.ctrl.default_dof_pos_tensor, device=device).repeat((num_envs, 1))

    # Compute distance to default pose (for 6 DoF arm)
    distance_to_default_dof_pos = default_dof_pos_tensor - dof_pos[:, :num_arm_dof]
    distance_to_default_dof_pos = (distance_to_default_dof_pos + math.pi) % (2 * math.pi) - math.pi

    # Nullspace torque for posture control
    u_null = cfg.ctrl.kd_null * -dof_vel[:, :num_arm_dof] + cfg.ctrl.kp_null * distance_to_default_dof_pos
    u_null = arm_mass_matrix @ u_null.unsqueeze(-1)

    # Project nullspace torque
    nullspace_projector = torch.eye(num_arm_dof, device=device).unsqueeze(0) - jacobian_T @ j_eef_inv
    torque_null = nullspace_projector @ u_null
    dof_torque[:, 0:num_arm_dof] += torque_null.squeeze(-1)

    # Clamp torques
    dof_torque = torch.clamp(dof_torque, min=-150.0, max=150.0)

    return dof_torque, task_wrench


def get_pose_error(
    fingertip_midpoint_pos,
    fingertip_midpoint_quat,
    ctrl_target_fingertip_midpoint_pos,
    ctrl_target_fingertip_midpoint_quat,
    jacobian_type,
    rot_error_type,
):
    """Compute task-space error between target and current end-effector pose.

    Args:
        fingertip_midpoint_pos: Current position [num_envs, 3].
        fingertip_midpoint_quat: Current quaternion [num_envs, 4].
        ctrl_target_fingertip_midpoint_pos: Target position [num_envs, 3].
        ctrl_target_fingertip_midpoint_quat: Target quaternion [num_envs, 4].
        jacobian_type: Type of Jacobian ("geometric").
        rot_error_type: Type of rotation error ("quat" or "axis_angle").

    Returns:
        pos_error: Position error [num_envs, 3].
        rot_error: Rotation error (quat or axis-angle) [num_envs, 4 or 3].
    """
    # Compute position error
    pos_error = ctrl_target_fingertip_midpoint_pos - fingertip_midpoint_pos

    # Compute rotation error
    if jacobian_type == "geometric":
        # Check for shortest path using quaternion dot product
        quat_dot = (ctrl_target_fingertip_midpoint_quat * fingertip_midpoint_quat).sum(dim=1, keepdim=True)
        ctrl_target_fingertip_midpoint_quat = torch.where(
            quat_dot.expand(-1, 4) >= 0, ctrl_target_fingertip_midpoint_quat, -ctrl_target_fingertip_midpoint_quat
        )

        # Compute quaternion inverse
        fingertip_midpoint_quat_norm = torch_utils.quat_mul(
            fingertip_midpoint_quat, torch_utils.quat_conjugate(fingertip_midpoint_quat)
        )[:, 0]
        fingertip_midpoint_quat_inv = (
            torch_utils.quat_conjugate(fingertip_midpoint_quat) / fingertip_midpoint_quat_norm.unsqueeze(-1)
        )

        # Compute error quaternion
        quat_error = torch_utils.quat_mul(ctrl_target_fingertip_midpoint_quat, fingertip_midpoint_quat_inv)

        # Convert to axis-angle
        axis_angle_error = axis_angle_from_quat(quat_error)

    if rot_error_type == "quat":
        return pos_error, quat_error
    elif rot_error_type == "axis_angle":
        return pos_error, axis_angle_error


def get_delta_dof_pos(delta_pose, ik_method, jacobian, device):
    """Get delta joint positions from delta pose using IK.

    Args:
        delta_pose: Desired pose change [num_envs, 6].
        ik_method: IK method ("pinv", "trans", "dls", "svd").
        jacobian: End-effector Jacobian [num_envs, 6, num_dof].
        device: Torch device.

    Returns:
        delta_dof_pos: Joint position changes [num_envs, num_dof].
    """
    if ik_method == "pinv":
        k_val = 1.0
        jacobian_pinv = torch.linalg.pinv(jacobian)
        delta_dof_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
        delta_dof_pos = delta_dof_pos.squeeze(-1)

    elif ik_method == "trans":
        k_val = 1.0
        jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
        delta_dof_pos = k_val * jacobian_T @ delta_pose.unsqueeze(-1)
        delta_dof_pos = delta_dof_pos.squeeze(-1)

    elif ik_method == "dls":
        lambda_val = 0.1
        jacobian_T = torch.transpose(jacobian, dim0=1, dim1=2)
        lambda_matrix = (lambda_val**2) * torch.eye(n=jacobian.shape[1], device=device)
        delta_dof_pos = jacobian_T @ torch.inverse(jacobian @ jacobian_T + lambda_matrix) @ delta_pose.unsqueeze(-1)
        delta_dof_pos = delta_dof_pos.squeeze(-1)

    elif ik_method == "svd":
        k_val = 1.0
        U, S, Vh = torch.linalg.svd(jacobian)
        S_inv = 1.0 / S
        min_singular_value = 1.0e-5
        S_inv = torch.where(S > min_singular_value, S_inv, torch.zeros_like(S_inv))
        jacobian_pinv = (
            torch.transpose(Vh, dim0=1, dim1=2)[:, :, :6] @ torch.diag_embed(S_inv) @ torch.transpose(U, dim0=1, dim1=2)
        )
        delta_dof_pos = k_val * jacobian_pinv @ delta_pose.unsqueeze(-1)
        delta_dof_pos = delta_dof_pos.squeeze(-1)

    return delta_dof_pos


def _apply_task_space_gains(
    delta_fingertip_pose, fingertip_midpoint_linvel, fingertip_midpoint_angvel, task_prop_gains, task_deriv_gains
):
    """Apply PD gains to task-space error.

    Args:
        delta_fingertip_pose: Pose error [num_envs, 6].
        fingertip_midpoint_linvel: Linear velocity [num_envs, 3].
        fingertip_midpoint_angvel: Angular velocity [num_envs, 3].
        task_prop_gains: Proportional gains [num_envs, 6].
        task_deriv_gains: Derivative gains [num_envs, 6].

    Returns:
        task_wrench: Task-space wrench [num_envs, 6].
    """
    task_wrench = torch.zeros_like(delta_fingertip_pose)

    # Linear error
    lin_error = delta_fingertip_pose[:, 0:3]
    task_wrench[:, 0:3] = task_prop_gains[:, 0:3] * lin_error + task_deriv_gains[:, 0:3] * (
        0.0 - fingertip_midpoint_linvel
    )

    # Angular error
    rot_error = delta_fingertip_pose[:, 3:6]
    task_wrench[:, 3:6] = task_prop_gains[:, 3:6] * rot_error + task_deriv_gains[:, 3:6] * (
        0.0 - fingertip_midpoint_angvel
    )

    return task_wrench
