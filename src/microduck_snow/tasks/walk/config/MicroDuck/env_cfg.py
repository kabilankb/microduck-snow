# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""MicroDuck velocity walking on normal flat ground.

This is the upstream ``IsaacContrib-Velocity-Flat-MicroDuck`` task (Newton MJWarp, BAM servo model; use
``presets=backlash`` for the gear-play robot) unchanged. The policy learns to walk on flat ground; the snow comes
afterwards, in ``scripts/snow_walk.py`` (Newton implicit-MPM snow) and in the Isaac Sim snow world.
"""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.microduck.flat_env_cfg import MicroDuckVelocityFlatEnvCfg


@configclass
class MicroDuckSnowFlatEnvCfg(MicroDuckVelocityFlatEnvCfg):
    """Upstream MicroDuck flat walking, registered under this project."""
