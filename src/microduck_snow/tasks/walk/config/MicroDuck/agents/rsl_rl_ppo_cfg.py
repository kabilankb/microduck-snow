# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The upstream MicroDuck PPO recipe with this project's experiment name."""

from isaaclab.utils import configclass

from isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg import MicroDuckPPORunnerCfg
from isaaclab_tasks.utils import preset


@configclass
class MicroDuckSnowPPORunnerCfg(MicroDuckPPORunnerCfg):
    """Same networks, PPO settings and curriculum schedules as upstream; logs under logs/rsl_rl/microduck_snow_*."""

    experiment_name = preset(default="microduck_snow_flat", backlash="microduck_snow_flat_backlash")
