# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""UR10e Factory extension for IsaacLab.

This extension provides factory manipulation tasks using the UR10e robot
with Robotiq 2F-140 gripper.
"""

import os
import toml

# Conveniences to other module directories via relative paths
UR10E_FACTORY_EXT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../"))
"""Path to the extension source directory."""

UR10E_FACTORY_METADATA = toml.load(os.path.join(UR10E_FACTORY_EXT_DIR, "config", "extension.toml"))
"""Extension metadata dictionary parsed from the extension.toml file."""

# Configure the module-level variables
__version__ = UR10E_FACTORY_METADATA["package"]["version"]

##
# Register Gym environments.
##
from .tasks import *
