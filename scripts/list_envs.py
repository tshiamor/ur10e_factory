#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to list all registered environments in the UR10e Factory extension."""

import gymnasium as gym

# Import the extension to register environments
import ur10e_factory  # noqa: F401


def main():
    """List all UR10e Factory environments."""
    print("\n" + "=" * 60)
    print("UR10e Factory Environments")
    print("=" * 60 + "\n")

    # Get all registered environments
    all_envs = gym.envs.registry.keys()

    # Filter for UR10e Factory environments
    ur10e_envs = [env for env in all_envs if "UR10e-Factory" in env]

    if ur10e_envs:
        for env in sorted(ur10e_envs):
            print(f"  - {env}")
    else:
        print("  No UR10e Factory environments found.")

    print("\n" + "=" * 60 + "\n")


if __name__ == "__main__":
    main()
