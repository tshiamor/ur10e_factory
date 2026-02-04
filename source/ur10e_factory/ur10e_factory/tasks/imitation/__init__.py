# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Imitation learning tasks for UR10e Factory.

These tasks are designed for data collection via teleoperation (CloudXR/Vision Pro)
with dual camera setup (wrist camera + table camera) for visuomotor policy learning.

Available environments:
    - UR10e-Factory-PegInsert-Teleop-v0
    - UR10e-Factory-GearMesh-Teleop-v0
    - UR10e-Factory-NutThread-Teleop-v0
    - UR10e-Factory-MCXCardBlockInsert-Teleop-v0
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments for imitation learning / teleoperation
##

gym.register(
    id="UR10e-Factory-PegInsert-Teleop-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_teleop_env_cfg:FactoryPegInsertTeleopEnvCfg",
    },
)

gym.register(
    id="UR10e-Factory-GearMesh-Teleop-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_teleop_env_cfg:FactoryGearMeshTeleopEnvCfg",
    },
)

gym.register(
    id="UR10e-Factory-NutThread-Teleop-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_teleop_env_cfg:FactoryNutThreadTeleopEnvCfg",
    },
)

gym.register(
    id="UR10e-Factory-MCXCardBlockInsert-Teleop-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_teleop_env_cfg:MCXCardBlockInsertTeleopEnvCfg",
    },
)
