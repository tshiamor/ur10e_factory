# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Observation functions for UR10e Factory imitation learning tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def ee_frame_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """End-effector position in world frame."""
    ee_frame = env.scene[asset_cfg.name]
    return ee_frame.data.target_pos_w[:, 0, :]


def ee_frame_quat(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")) -> torch.Tensor:
    """End-effector orientation (quaternion) in world frame."""
    ee_frame = env.scene[asset_cfg.name]
    return ee_frame.data.target_quat_w[:, 0, :]


def gripper_pos(env: ManagerBasedEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Gripper finger position for Robotiq 2F-140.

    Returns the main finger_joint position (index 6 for UR10e with 6 arm joints).
    """
    robot = env.scene[asset_cfg.name]
    # For UR10e + Robotiq: joints 0-5 are arm, joint 6 is finger_joint
    return robot.data.joint_pos[:, 6:7]


def image(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    data_type: str = "rgb",
    normalize: bool = False,
) -> torch.Tensor:
    """Get image observation from camera sensor.

    Args:
        env: The environment instance.
        sensor_cfg: Configuration for the camera sensor.
        data_type: Type of data to retrieve ("rgb", "depth", etc.).
        normalize: Whether to normalize the image to [0, 1].

    Returns:
        Image tensor from the camera.
    """
    camera = env.scene[sensor_cfg.name]
    img = camera.data.output[data_type]

    if normalize and data_type == "rgb":
        img = img.float() / 255.0

    return img
