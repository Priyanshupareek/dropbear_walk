# Copyright (c) 2025, Hyperspawn Robotics.
# All rights reserved.
#
# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Level-based uniform velocity command — extends the stock `UniformVelocityCommandCfg`
with a `limit_ranges` ceiling that the curriculum term `lin_vel_cmd_levels`
anneals the current `ranges` toward. Ported from `unitree_rl_lab`.
"""
from __future__ import annotations

from dataclasses import MISSING

from isaaclab.envs.mdp.commands.commands_cfg import UniformVelocityCommandCfg
from isaaclab.utils import configclass


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    """`UniformVelocityCommandCfg` + an additional `limit_ranges` field.

    - `ranges` (inherited): the CURRENT sampled command range. Starts narrow.
    - `limit_ranges`: the UPPER BOUND the curriculum can push `ranges` toward.
    """

    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
