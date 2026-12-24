# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Let MicroDuck's BAM servo model run inside a coupled (robot + MPM) Newton solver.

Isaac Lab binds BAM actuators to the active solver only when it *is* a MuJoCo-Warp solver. With the proxy coupler the
active solver is the coupler, whose "robot" entry is the MuJoCo-Warp solver. This patch hands the bridge that entry.
It changes nothing for an uncoupled solver. Imported by the MPM snow task; Isaac Lab's sources stay untouched.
"""

from __future__ import annotations

from newton.solvers import SolverMuJoCo

from isaaclab_newton.physics.mjwarp_actuator_bridge import MjWarpActuatorBridge


def _mujoco_entry(solver):
    """The solver itself, or the MuJoCo-Warp entry of a coupled solver."""
    if isinstance(solver, SolverMuJoCo) or solver is None:
        return solver
    if hasattr(solver, "entry_names") and hasattr(solver, "solver"):
        for name in solver.entry_names():
            entry = solver.solver(name)
            if isinstance(entry, SolverMuJoCo):
                return entry
    return solver


if not getattr(MjWarpActuatorBridge, "_microduck_snow_patched", False):
    _is_available = MjWarpActuatorBridge.is_available
    _init = MjWarpActuatorBridge.__init__

    MjWarpActuatorBridge.is_available = staticmethod(lambda solver: _is_available(_mujoco_entry(solver)))

    def _patched_init(self, solver, *args, **kwargs):
        _init(self, _mujoco_entry(solver), *args, **kwargs)

    MjWarpActuatorBridge.__init__ = _patched_init
    MjWarpActuatorBridge._microduck_snow_patched = True
