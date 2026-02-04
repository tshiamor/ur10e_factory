# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Factory environment configuration for UR10e with Robotiq 2F-140 gripper.

This module provides configuration classes for the factory manipulation tasks
using the UR10e robot arm with Robotiq 2F-140 gripper instead of Franka Panda.

Key differences from Franka version:
- 6 DoF arm (vs 7 DoF for Franka)
- Robotiq 2F-140 parallel gripper
- Different joint names and body frames
- Modified control parameters for UR10e dynamics
"""

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import PhysxCfg, SimulationCfg
from isaaclab.sim.spawners.materials.physics_materials_cfg import RigidBodyMaterialCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from .factory_tasks_cfg import (
    ASSET_DIR,
    FactoryTask,
    GearMesh,
    NutThread,
    PegInsert,
    RobotCfg,
)

# Observation dimensions for UR10e (same as Franka)
OBS_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
}

# State dimensions for UR10e (joint_pos is 6 instead of 7)
STATE_DIM_CFG = {
    "fingertip_pos": 3,
    "fingertip_pos_rel_fixed": 3,
    "fingertip_quat": 4,
    "ee_linvel": 3,
    "ee_angvel": 3,
    "joint_pos": 6,  # UR10e has 6 arm joints (vs 7 for Franka)
    "held_pos": 3,
    "held_pos_rel_fixed": 3,
    "held_quat": 4,
    "fixed_pos": 3,
    "fixed_quat": 4,
    "task_prop_gains": 6,
    "ema_factor": 1,
    "pos_threshold": 3,
    "rot_threshold": 3,
}


@configclass
class UR10eRobotCfg(RobotCfg):
    """Robot configuration for UR10e with Robotiq gripper."""

    robot_usd: str = ""
    # Robotiq 2F-140 fingerpad length (approximate)
    fingerpad_length: float = 0.025
    friction: float = 0.75


@configclass
class ObsRandCfg:
    """Observation randomization configuration."""

    fixed_asset_pos = [0.001, 0.001, 0.001]


@configclass
class CtrlCfgUR10e:
    """Control configuration for UR10e robot.

    Modified from Franka version to account for:
    - 6 DoF arm (vs 7 DoF)
    - Different dynamics and control gains
    """

    ema_factor = 0.2

    pos_action_bounds = [0.05, 0.05, 0.05]
    rot_action_bounds = [1.0, 1.0, 1.0]

    pos_action_threshold = [0.02, 0.02, 0.02]
    rot_action_threshold = [0.097, 0.097, 0.097]

    # UR10e reset joint positions (6 joints)
    reset_joints = [3.14159, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
    reset_task_prop_gains = [300, 300, 300, 20, 20, 20]
    reset_rot_deriv_scale = 10.0
    default_task_prop_gains = [100, 100, 100, 30, 30, 30]

    # Null space parameters for 6 DoF arm
    default_dof_pos_tensor = [3.14159, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]
    kp_null = 10.0
    kd_null = 6.3246


@configclass
class FactoryEnvCfgUR10e(DirectRLEnvCfg):
    """Factory environment configuration for UR10e robot.

    This configuration uses the UR10e arm with Robotiq 2F-140 gripper
    for the factory manipulation tasks (peg insertion, gear mesh, nut thread).
    """

    decimation = 8
    action_space = 6

    # Observation/state spaces will be overwritten based on obs_order, state_order
    observation_space = 21
    state_space = 71  # 72 - 1 (6 joints instead of 7)

    obs_order: list = ["fingertip_pos_rel_fixed", "fingertip_quat", "ee_linvel", "ee_angvel"]
    state_order: list = [
        "fingertip_pos",
        "fingertip_quat",
        "ee_linvel",
        "ee_angvel",
        "joint_pos",
        "held_pos",
        "held_pos_rel_fixed",
        "held_quat",
        "fixed_pos",
        "fixed_quat",
    ]

    task_name: str = "peg_insert"
    task: FactoryTask = FactoryTask()
    obs_rand: ObsRandCfg = ObsRandCfg()
    ctrl: CtrlCfgUR10e = CtrlCfgUR10e()

    # Number of arm DoF (used by control code)
    num_arm_dof: int = 6

    episode_length_s = 10.0
    sim: SimulationCfg = SimulationCfg(
        device="cuda:0",
        dt=1 / 120,
        gravity=(0.0, 0.0, -9.81),
        physx=PhysxCfg(
            solver_type=1,
            max_position_iteration_count=192,
            max_velocity_iteration_count=1,
            bounce_threshold_velocity=0.2,
            friction_offset_threshold=0.01,
            friction_correlation_distance=0.00625,
            gpu_max_rigid_contact_count=2**23,
            gpu_max_rigid_patch_count=2**23,
            gpu_collision_stack_size=2**28,
            gpu_max_num_partitions=1,
        ),
        physics_material=RigidBodyMaterialCfg(
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
    )

    # Note: clone_in_fabric=False because UR10e USD is not instanceable
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=128, env_spacing=2.0, clone_in_fabric=False)

    # UR10e robot with Robotiq 2F-140 gripper configuration
    robot = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Robots/UniversalRobots/ur10e/ur10e.usd",
            activate_contact_sensors=True,
            variants={"Gripper": "Robotiq_2f_140"},
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=True,
                max_depenetration_velocity=5.0,
                linear_damping=0.0,
                angular_damping=0.0,
                max_linear_velocity=1000.0,
                max_angular_velocity=3666.0,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=192,
                solver_velocity_iteration_count=1,
                max_contact_impulse=1e32,
            ),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False,
                solver_position_iteration_count=192,
                solver_velocity_iteration_count=1,
            ),
            collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.005, rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            joint_pos={
                # UR10e arm joints
                "shoulder_pan_joint": 3.141592653589793,
                "shoulder_lift_joint": -1.5707963267948966,
                "elbow_joint": 1.5707963267948966,
                "wrist_1_joint": -1.5707963267948966,
                "wrist_2_joint": -1.5707963267948966,
                "wrist_3_joint": 0.0,
                # Robotiq gripper joints
                "finger_joint": 0.0,
                "left_inner_finger_joint": 0.0,
                "right_inner_finger_joint": 0.0,
            },
            pos=(0.0, 0.0, 0.0),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
        actuators={
            # UR10e shoulder joints
            "ur10e_shoulder": ImplicitActuatorCfg(
                joint_names_expr=["shoulder_.*"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                armature=0.0,
                effort_limit_sim=150.0,
                velocity_limit_sim=3.14,
            ),
            # UR10e elbow joint
            "ur10e_elbow": ImplicitActuatorCfg(
                joint_names_expr=["elbow_joint"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                armature=0.0,
                effort_limit_sim=150.0,
                velocity_limit_sim=3.14,
            ),
            # UR10e wrist joints
            "ur10e_wrist": ImplicitActuatorCfg(
                joint_names_expr=["wrist_.*"],
                stiffness=0.0,
                damping=0.0,
                friction=0.0,
                armature=0.0,
                effort_limit_sim=28.0,
                velocity_limit_sim=3.14,
            ),
            # Robotiq gripper main drive
            "robotiq_hand": ImplicitActuatorCfg(
                joint_names_expr=["finger_joint"],
                effort_limit_sim=40.0,
                velocity_limit_sim=0.1,
                stiffness=7500.0,
                damping=173.0,
                friction=0.1,
                armature=0.0,
            ),
            # Robotiq inner finger joints (auxiliary)
            "robotiq_fingers": ImplicitActuatorCfg(
                joint_names_expr=[".*_inner_finger_joint"],
                effort_limit_sim=10.0,
                velocity_limit_sim=0.1,
                stiffness=100.0,
                damping=10.0,
                friction=0.0,
                armature=0.0,
            ),
        },
    )


# Task-specific configurations for UR10e


@configclass
class FactoryTaskPegInsertCfgUR10e(FactoryEnvCfgUR10e):
    """Peg insertion task configuration for UR10e."""

    task_name = "peg_insert"
    task = PegInsert()
    episode_length_s = 10.0

    def __post_init__(self):
        """Update robot configuration reference."""
        self.task.robot_cfg = UR10eRobotCfg()


@configclass
class FactoryTaskGearMeshCfgUR10e(FactoryEnvCfgUR10e):
    """Gear mesh task configuration for UR10e."""

    task_name = "gear_mesh"
    task = GearMesh()
    episode_length_s = 20.0

    def __post_init__(self):
        """Update robot configuration reference."""
        self.task.robot_cfg = UR10eRobotCfg()


@configclass
class FactoryTaskNutThreadCfgUR10e(FactoryEnvCfgUR10e):
    """Nut threading task configuration for UR10e."""

    task_name = "nut_thread"
    task = NutThread()
    episode_length_s = 30.0

    def __post_init__(self):
        """Update robot configuration reference."""
        self.task.robot_cfg = UR10eRobotCfg()
