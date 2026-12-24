# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""The flat-trained MicroDuck walking through a bed of real (MPM) snow.

Newton's MuJoCo-Warp solver runs the robot (with the BAM servo model it was trained with) and Newton's implicit
Material Point Method (MPM) solver runs the snow. Isaac Lab's proxy coupler exchanges contact impulses between the two
every step, so the feet compress the snow and leave footprints, and the snow pushes back on the feet. The setup follows
Isaac Lab's ``IsaacContrib-G1-Terrain`` granular course.

The snow material comes from Newton's ``example_mpm_snow_ball`` (density 400 kg/m^3, E = 1.4 MPa, hardening 5),
with a much lower yield pressure so that a 0.6 kg robot can compact fresh snow.
"""

from __future__ import annotations

from isaaclab_newton.assets import MPMObjectCfg
from isaaclab_newton.physics import MPMSolverCfg
from isaaclab_newton.sim.spawners.mpm import MPMGridCfg, MPMParticleMaterialCfg

from isaaclab.utils import configclass

from isaaclab_contrib.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg

from isaaclab_tasks.utils import preset

from isaaclab_assets.robots.microduck import MICRODUCK_BACKLASH_CFG, MICRODUCK_CFG

from microduck_snow import coupling_patch  # noqa: F401  (BAM servos inside the coupled solver)

from .env_cfg import MicroDuckSnowFlatEnvCfg

SNOW_DEPTH = 0.03
"""Snow depth [m] on top of the ground plane."""

SNOW_VOXEL = 0.01
"""MPM grid voxel size [m]; 2 x 2 x 2 particles per voxel."""

FRESH_SNOW = MPMParticleMaterialCfg(
    density=400.0,
    young_modulus=1.4e6,
    poisson_ratio=0.3,
    friction=0.5,
    damping=0.01,
    yield_pressure=2.0e3,
    tensile_yield_ratio=0.2,
    hardening=5.0,
    dilatancy=1.0,
)
"""Fresh, cohesive snow that compacts under a footstep (yield pressure 2 kPa)."""


@configclass
class NoRewardsCfg:
    """Playback only: no reward terms (they read contact sensors, which the coupler does not support yet)."""


@configclass
class MicroDuckSnowMPMEnvCfg(MicroDuckSnowFlatEnvCfg):
    """One MicroDuck walking straight ahead across an MPM snow bed."""

    snow_lower: tuple[float, float, float] = (-0.25, -0.35, 0.0)
    """Snow bed lower corner in the env frame [m]."""

    snow_upper: tuple[float, float, float] = (2.25, 0.35, SNOW_DEPTH)
    """Snow bed upper corner in the env frame [m]."""

    walk_speed: float = 0.2
    """Commanded forward speed [m/s]."""

    turn_rate: float = 0.0
    """Commanded yaw rate [rad/s]; walk_speed / turn_rate is the radius of a circular walk."""

    snow_material: MPMParticleMaterialCfg = FRESH_SNOW

    def __post_init__(self):
        super().__post_init__()
        self.events.push_robot = None
        # start at the bed's entry, facing along it (+x), so the walk stays on the snow
        self.events.reset_base.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0),
                                                       "yaw": (0.0, 0.0)}
        # Newton contact sensors are not supported with CouplerProxyCfg yet. The actor (policy) observations do not
        # use them; only the critic, rewards, curriculum and the NaN termination do, and those are training-only.
        self.scene.contact_forces = None
        self.scene.self_collision = None
        self.observations.critic = None
        self.rewards = NoRewardsCfg()
        self.curriculum = None
        self.terminations.nan_state = None
        self.scene.num_envs = 1
        self.episode_length_s = 30.0
        # start standing on the snow surface (rebuild the robot preset: its options are class attributes)
        def on_snow(cfg):
            x, y, z = cfg.init_state.pos
            return cfg.replace(
                prim_path="{ENV_REGEX_NS}/Robot",
                init_state=cfg.init_state.replace(pos=(x, y, z + self.snow_upper[2] + 0.005)),
            )

        self.scene.robot = preset(default=on_snow(MICRODUCK_CFG), backlash=on_snow(MICRODUCK_BACKLASH_CFG))
        # a fixed walking command (no standing, no random turns)
        cmd = self.commands.base_velocity
        cmd.resampling_time_range = (1.0e6, 1.0e6)
        cmd.rel_standing_envs = 0.0
        cmd.rel_forward_envs = 0.0
        cmd.rel_turn_in_place_envs = 0.0
        cmd.debug_vis = False
        cmd.ranges.lin_vel_x = (self.walk_speed, self.walk_speed)
        cmd.ranges.lin_vel_y = (0.0, 0.0)
        cmd.ranges.ang_vel_z = (self.turn_rate, self.turn_rate)
        self.terminations.time_out = None
        # Newton: MuJoCo-Warp robot + implicit-MPM snow, coupled by proxy colliders (lagged one step)
        robot_pattern = r"{ENV_REGEX_NS}/Robot"
        self.sim.physics.solver_cfg = CouplerProxyCfg(
            entries=[
                CouplerEntryCfg(
                    name="robot", solver_cfg=self.sim.physics.solver_cfg, bodies=[robot_pattern],
                    include_static_shapes=True,
                ),
                CouplerEntryCfg(
                    name="snow",
                    solver_cfg=MPMSolverCfg(
                        voxel_size=SNOW_VOXEL,
                        grid_type="sparse",
                        grid_padding=0,
                        max_active_cell_count=1 << 18,
                        max_leaf_node_count=1 << 15,
                        max_lower_node_count=1024,
                        max_upper_node_count=32,
                        max_iterations=50,
                        strain_basis="P0",
                        critical_fraction=0.0,
                        transfer_scheme="pic",
                    ),
                    all_particles=True,
                    in_place=True,
                ),
            ],
            proxies=[
                CouplerProxyMappingCfg(
                    source="robot", destination="snow", bodies=[robot_pattern], mode="lagged", collision_pipeline=None
                )
            ],
            iterations=1,
        )
        self.sim.physics.collision_cfg.soft_contact_max = 0
        self.scene.snow = MPMObjectCfg(
            prim_path="{ENV_REGEX_NS}/Snow",
            spawn=MPMGridCfg(
                lower=self.snow_lower,
                upper=self.snow_upper,
                voxel_size=SNOW_VOXEL,
                particles_per_cell=2,
                particle_placement="cell_center",
                jitter=0.002,
                material=self.snow_material,
                visual_color=(0.93, 0.95, 1.0),
            ),
        )
