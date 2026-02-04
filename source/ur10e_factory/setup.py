#!/usr/bin/env python
# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Installation script for the 'ur10e_factory' package."""

import os
import toml
from setuptools import setup

# Obtain the extension data from the extension.toml file
EXTENSION_PATH = os.path.dirname(os.path.realpath(__file__))
# Read the extension.toml file
EXTENSION_TOML_DATA = toml.load(os.path.join(EXTENSION_PATH, "config", "extension.toml"))

# Installation operation
setup(
    name="ur10e_factory",
    author=EXTENSION_TOML_DATA["package"]["author"],
    version=EXTENSION_TOML_DATA["package"]["version"],
    description=EXTENSION_TOML_DATA["package"]["description"],
    keywords=EXTENSION_TOML_DATA["package"]["keywords"],
    packages=["ur10e_factory", "ur10e_factory.tasks", "ur10e_factory.tasks.direct", "ur10e_factory.tasks.direct.factory"],
    python_requires=">=3.10",
    install_requires=["psutil", "toml"],
)
