# UR10e Factory Tasks

Factory manipulation tasks for the UR10e robot with Robotiq 2F-140 gripper using IsaacLab.

## Overview

This extension provides precision manipulation tasks including:
- **Peg Insertion**: Insert a peg into a hole
- **Gear Mesh**: Place a gear onto a shaft and mesh with adjacent gears
- **Nut Threading**: Thread a nut onto a bolt

## Installation

1. Make sure IsaacLab is installed and working
2. Install this extension:

```bash
cd /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory
python -m pip install -e source/ur10e_factory
```

## Available Environments

| Environment ID | Description |
|---------------|-------------|
| `UR10e-Factory-PegInsert-Direct-v0` | Peg insertion task |
| `UR10e-Factory-GearMesh-Direct-v0` | Gear meshing task |
| `UR10e-Factory-NutThread-Direct-v0` | Nut threading task |

## Usage

### List Environments

```bash
cd /home/tshiamo/IsaacLab
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/list_envs.py
```

### Run with Random Actions

```bash
./isaaclab.sh -p scripts/environments/random_agent.py --task UR10e-Factory-PegInsert-Direct-v0 --num_envs 4
```

### Train with RL Games

```bash
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/rl_games/train.py --task UR10e-Factory-PegInsert-Direct-v0 --headless
```

### Play Trained Model

```bash
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/rl_games/play.py --task UR10e-Factory-PegInsert-Direct-v0 --checkpoint <path_to_checkpoint> --num_envs 4
```

## Project Structure

```
ur10e_factory/
├── README.md
├── scripts/
│   ├── list_envs.py
│   └── rl_games/
│       ├── train.py
│       └── play.py
└── source/
    └── ur10e_factory/
        ├── config/
        │   └── extension.toml
        ├── pyproject.toml
        ├── setup.py
        └── ur10e_factory/
            ├── __init__.py
            └── tasks/
                └── direct/
                    └── factory/
                        ├── __init__.py
                        ├── factory_env_ur10e.py
                        ├── factory_env_cfg_ur10e.py
                        ├── factory_control_ur10e.py
                        ├── factory_tasks_cfg.py
                        ├── factory_utils.py
                        └── agents/
                            └── rl_games_ppo_cfg.yaml
```

## Robot Configuration

- **Robot**: UR10e (6 DoF arm) + Robotiq 2F-140 gripper
- **Control**: Operational space control with torque commands
- **Gripper**: Robotiq 2F-140 parallel gripper

## Key Configuration Notes

### Non-Instanceable USD

The UR10e USD file is **not instanceable**. The following settings are required:

```python
# In scene configuration
clone_in_fabric = False

# In environment class
self.scene.clone_environments(copy_from_source=True)
```

### Key Differences from Franka

| Feature | Franka Panda | UR10e + Robotiq |
|---------|--------------|-----------------|
| Arm DoF | 7 joints | 6 joints |
| Jacobian | 6x7 | 6x6 |
| USD Type | Instanceable | Non-instanceable |
| clone_in_fabric | True | False |
| copy_from_source | False | True |

## Training Notes

Training may require tuning for optimal performance with the UR10e robot:
- Gripper offset may need adjustment
- Control gains may need tuning for UR10e dynamics

---

## Imitation Learning Tasks

This extension also provides teleoperation environments for imitation learning
data collection using CloudXR/Vision Pro or other input devices.

### Available Teleoperation Environments

| Environment ID | Description |
|---------------|-------------|
| `UR10e-Factory-PegInsert-Teleop-v0` | Peg insertion with dual cameras |
| `UR10e-Factory-GearMesh-Teleop-v0` | Gear meshing with dual cameras |
| `UR10e-Factory-NutThread-Teleop-v0` | Nut threading with dual cameras |
| `UR10e-Factory-MCXCardBlockInsert-Teleop-v0` | Insert block into MCX card slot |

### Camera Setup

The teleoperation environments include dual cameras for visuomotor learning:
- **wrist_cam**: Mounted on the wrist (wrist_3_link) for close-up manipulation view
- **table_cam**: Fixed overhead/side view for context awareness

### Teleoperation (Practice)

Test the environment with keyboard control before recording:

```bash
cd /home/tshiamo/IsaacLab
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/teleop/teleop_agent.py \
    --task UR10e-Factory-PegInsert-Teleop-v0
```

With CloudXR/Vision Pro hand tracking:

```bash
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/teleop/teleop_agent.py \
    --task UR10e-Factory-PegInsert-Teleop-v0 \
    --teleop_device handtracking
```

### Recording Demonstrations

Record demonstrations for imitation learning:

```bash
# With keyboard
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/teleop/record_demos.py \
    --task UR10e-Factory-PegInsert-Teleop-v0 \
    --dataset_file ./datasets/ur10e_peg_demos.hdf5

# With CloudXR/Vision Pro
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/teleop/record_demos.py \
    --task UR10e-Factory-PegInsert-Teleop-v0 \
    --teleop_device handtracking \
    --dataset_file ./datasets/ur10e_peg_demos.hdf5

# Record specific number of demos
./isaaclab.sh -p /home/tshiamo/SIMULATION_MANIPULATION/ur10e_factory/scripts/teleop/record_demos.py \
    --task UR10e-Factory-PegInsert-Teleop-v0 \
    --num_demos 50 \
    --dataset_file ./datasets/ur10e_peg_demos.hdf5
```

### Keyboard Controls

When using keyboard teleoperation:
- **WASD**: Move end-effector in X/Y plane
- **Q/E**: Move end-effector up/down (Z axis)
- **Arrow keys**: Rotate end-effector
- **Space**: Toggle Robotiq gripper open/close
- **R**: Reset environment

### CloudXR/Vision Pro Controls

When using hand tracking:
- **Pinch gesture**: Start/stop recording
- Hand position controls end-effector position
- Hand orientation controls end-effector rotation

### Key Differences from Franka Teleoperation

| Feature | Franka Panda | UR10e + Robotiq |
|---------|--------------|-----------------|
| Arm DoF | 7 joints | 6 joints |
| Wrist Camera | panda_hand | wrist_3_link |
| Gripper | Parallel fingers | Robotiq 2F-140 |
| clone_in_fabric | True | False (required) |

### Project Structure (with Imitation Learning)

```
ur10e_factory/
├── README.md
├── scripts/
│   ├── list_envs.py
│   ├── rl_games/
│   │   ├── train.py
│   │   └── play.py
│   └── teleop/
│       ├── record_demos.py
│       └── teleop_agent.py
└── source/
    └── ur10e_factory/
        └── ur10e_factory/
            └── tasks/
                ├── direct/
                │   └── factory/
                └── imitation/
                    ├── __init__.py
                    ├── factory_teleop_env_cfg.py
                    ├── agents/
                    └── mdp/
                        ├── observations.py
                        ├── events.py
                        └── terminations.py
```

## MCX Card Block Insert Task

The `UR10e-Factory-MCXCardBlockInsert-Teleop-v0` task features:
- **Blue block**: 10cm × 2cm × 1cm cuboid (pickup object)
- **MCX Cards**: 5 network cards arranged in a line along Y axis, spaced 5cm apart
- **Success condition**: Block placed within 3cm of first card's slot

### Card Positions

| Card | Position (X, Y, Z) |
|------|-------------------|
| Card 1 (target) | [0.5, 0.10, 0.13] |
| Card 2 | [0.5, 0.15, 0.13] |
| Card 3 | [0.5, 0.20, 0.13] |
| Card 4 | [0.5, 0.25, 0.13] |
| Card 5 | [0.5, 0.30, 0.13] |

### Running MCX Card Task

```bash
# Teleop with keyboard
./isaaclab.sh -p scripts/teleop/teleop_agent.py --task UR10e-Factory-MCXCardBlockInsert-Teleop-v0

# Teleop with CloudXR/Vision Pro
./isaaclab.sh -p scripts/teleop/teleop_agent.py --task UR10e-Factory-MCXCardBlockInsert-Teleop-v0 --teleop_device handtracking

# Record demonstrations
./isaaclab.sh -p scripts/teleop/record_demos.py --task UR10e-Factory-MCXCardBlockInsert-Teleop-v0 --num_demos 10 --dataset_file ./demos/mcx_card_demos.hdf5
```
