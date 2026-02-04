# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory tasks for UR10e robot with Robotiq 2F-140 gripper.

Available environments:
    - UR10e-Factory-PegInsert-Direct-v0
    - UR10e-Factory-GearMesh-Direct-v0
    - UR10e-Factory-NutThread-Direct-v0
"""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="UR10e-Factory-PegInsert-Direct-v0",
    entry_point=f"{__name__}.factory_env_ur10e:FactoryEnvUR10e",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_env_cfg_ur10e:FactoryTaskPegInsertCfgUR10e",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)

gym.register(
    id="UR10e-Factory-GearMesh-Direct-v0",
    entry_point=f"{__name__}.factory_env_ur10e:FactoryEnvUR10e",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_env_cfg_ur10e:FactoryTaskGearMeshCfgUR10e",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)

gym.register(
    id="UR10e-Factory-NutThread-Direct-v0",
    entry_point=f"{__name__}.factory_env_ur10e:FactoryEnvUR10e",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.factory_env_cfg_ur10e:FactoryTaskNutThreadCfgUR10e",
        "rl_games_cfg_entry_point": f"{agents.__name__}:rl_games_ppo_cfg.yaml",
    },
)
