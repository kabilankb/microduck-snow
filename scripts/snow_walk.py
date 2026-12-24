# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Walk the trained MicroDuck through real MPM snow and record the run.

Runs task ``MicroDuckSnow-MPM-Play-v0`` (Newton MuJoCo-Warp robot + implicit-MPM snow, coupled) with the exported
actor network of a ``MicroDuckSnow-Flat-v0`` training run, and writes an ``.npz`` with, per control step (50 Hz):

- the world pose of every robot link (for replay in the Isaac Sim snow world),
- the snow surface height map (max particle height per 1 cm cell, footprints included),
- the commanded and measured velocity, and the trunk tilt.

It prints walking metrics at the end. Usage (from the project root)::

    uv run python scripts/snow_walk.py --policy logs/rsl_rl/microduck_snow_flat_backlash/<run>/exported/policy.pt \
        --seconds 12 --speed 0.2 --out outputs/snow_walk.npz presets=backlash
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from isaaclab.app import add_launcher_args, launch_simulation

from isaaclab_rl.entrypoints.common import set_hydra_args

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config, setup_preset_cli

import microduck_snow.tasks  # noqa: F401

TASK = "MicroDuckSnow-MPM-Play-v0"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--policy", type=Path, required=True, help="exported TorchScript actor (exported/policy.pt)")
parser.add_argument("--seconds", type=float, default=12.0)
parser.add_argument("--speed", type=float, default=0.2, help="commanded forward speed [m/s]")
parser.add_argument("--turn", type=float, default=0.0, help="commanded yaw rate [rad/s]")
parser.add_argument("--stand-start", type=float, default=0.0, help="stand still for this long first [s]")
parser.add_argument("--stand-end", type=float, default=0.0, help="stand still for the last seconds [s]")
parser.add_argument("--bed", type=float, nargs=6, default=None, metavar=("X0", "Y0", "Z0", "X1", "Y1", "Z1"),
                    help="snow bed corners in the env frame [m] (default: the task's 2.5 m x 0.7 m x 3 cm strip)")
parser.add_argument("--yield-pressure", type=float, default=None, help="snow yield pressure [Pa]")
parser.add_argument("--hard", action="store_true", help="baseline: same run on the hard ground plane, no snow")
parser.add_argument("--couple-mode", choices=["lagged", "staggered"], default="lagged")
parser.add_argument("--couple-iters", type=int, default=1, help="proxy relaxation passes per step")
parser.add_argument("--relax", choices=["fixed", "aitken"], default="fixed")
parser.add_argument("--z-offset", type=float, default=0.0, help="shift the start height [m] (e.g. -0.03 when the bed is elsewhere)")
parser.add_argument("--seed", type=int, default=0, help="environment seed (head-pose commands, start noise)")
parser.add_argument("--cell", type=float, default=0.01, help="height-map cell [m]")
parser.add_argument("--out", type=Path, default=Path("outputs/snow_walk.npz"))
add_launcher_args(parser)
args, remaining = setup_preset_cli(parser, sys.argv[1:])
set_hydra_args(remaining)

env_cfg, _agent_cfg = resolve_task_config(TASK, "rsl_rl_cfg_entry_point", play_mode=True)
cmd = env_cfg.commands.base_velocity
cmd.ranges.lin_vel_x = (args.speed, args.speed)
cmd.ranges.ang_vel_z = (args.turn, args.turn)
if args.bed is not None:
    env_cfg.scene.snow.spawn.lower = tuple(args.bed[:3])
    env_cfg.scene.snow.spawn.upper = tuple(args.bed[3:])
if args.yield_pressure is not None:
    env_cfg.scene.snow.spawn.material.yield_pressure = args.yield_pressure
env_cfg.seed = args.seed
bed_lower = np.array(env_cfg.scene.snow.spawn.lower, dtype=float)
bed_upper = np.array(env_cfg.scene.snow.spawn.upper, dtype=float)
robot_solver = env_cfg.sim.physics.solver_cfg.entries[0].solver_cfg
robot_solver.nconmax = 256
robot_solver.njmax = 1024
coupler = env_cfg.sim.physics.solver_cfg
coupler.iterations = args.couple_iters
coupler.proxies[0].mode = args.couple_mode
coupler.proxies[0].proxy_relaxation_mode = args.relax
if args.z_offset:
    env_cfg.events.reset_base.params["pose_range"]["z"] = (args.z_offset, args.z_offset)
if args.hard:
    env_cfg.sim.physics.solver_cfg = robot_solver
    env_cfg.scene.snow = None
    top = env_cfg.snow_upper[2]
    env_cfg.events.reset_base.params["pose_range"]["z"] = (-top, -top)

with launch_simulation(env_cfg, args):
    import gymnasium as gym

    env = gym.make(TASK, cfg=env_cfg)
    uenv = env.unwrapped
    robot = uenv.scene["robot"]
    snow = None if args.hard else uenv.scene["snow"]
    device = uenv.device
    policy = torch.jit.load(str(args.policy), map_location=device).eval()
    origin = uenv.scene.env_origins[0].cpu().numpy()

    lo = bed_lower + origin
    hi = bed_upper + origin
    nx = int(round((hi[0] - lo[0]) / args.cell))
    ny = int(round((hi[1] - lo[1]) / args.cell))

    def heightmap() -> np.ndarray:
        if snow is None:
            return np.zeros((nx, ny), dtype=np.float16)
        p = snow.data.particle_pos_w.torch.reshape(-1, 3)
        ix = ((p[:, 0] - float(lo[0])) / args.cell).long().clamp(0, nx - 1)
        iy = ((p[:, 1] - float(lo[1])) / args.cell).long().clamp(0, ny - 1)
        h = torch.zeros(nx * ny, device=p.device)
        h.scatter_reduce_(0, ix * ny + iy, p[:, 2] - float(lo[2]), reduce="amax", include_self=True)
        return h.reshape(nx, ny).cpu().numpy().astype(np.float16)

    obs, _ = env.reset()
    if hasattr(policy, "reset"):
        policy.reset()
    body_names = list(robot.data.body_names)
    steps = int(args.seconds / uenv.step_dt)
    poses, hmaps, vel_cmd, vel_meas, tilt = [], [], [], [], []
    t0 = time.time()
    cmd_term = uenv.command_manager.get_term("base_velocity")
    with torch.inference_mode():
        for k in range(steps):
            t = k * uenv.step_dt
            walking = args.stand_start <= t < args.seconds - args.stand_end
            cmd_term.vel_command_b[:, 0] = args.speed if walking else 0.0
            cmd_term.vel_command_b[:, 1] = 0.0
            cmd_term.vel_command_b[:, 2] = args.turn if walking else 0.0
            action = policy(obs["policy"])
            obs, _, _, _, _ = env.step(action)
            poses.append(robot.data.body_link_pose_w.torch[0].cpu().numpy().copy())
            hmaps.append(heightmap())
            vel_cmd.append(uenv.command_manager.get_command("base_velocity")[0, :3].cpu().numpy())
            vel_meas.append(robot.data.root_lin_vel_b.torch[0, :2].cpu().numpy())
            g = robot.data.projected_gravity_b.torch[0].cpu().numpy()
            tilt.append(math.degrees(math.acos(max(-1.0, min(1.0, -float(g[2]))))))
            if k % 50 == 0:
                print(f"[snow_walk] t={k * uenv.step_dt:5.1f}s  root={poses[-1][0, :3].round(3)}  tilt={tilt[-1]:4.1f} deg"
                      f"  wall {time.time() - t0:5.1f}s", flush=True)
    wall = time.time() - t0
    poses = np.stack(poses)
    hm = np.stack(hmaps)
    root = poses[:, 0, :3]
    dist = float(np.linalg.norm(root[-1, :2] - root[0, :2]))
    depth = float(lo[2] * 0 + (hi[2] - lo[2]))
    trench = hm[-1].astype(np.float32)
    # footprint depth: how far below the untouched surface the snow was pressed, inside the bed (1 cm margin)
    inner = trench[1:-1, 1:-1]
    metrics = {
        "seconds": args.seconds, "commanded_speed": args.speed, "turn_rate": args.turn,
        "walk_seconds": args.seconds - args.stand_start - args.stand_end,
        "distance_m": round(dist, 3),
        "mean_walking_speed": round(dist / max(1e-6, args.seconds - args.stand_start - args.stand_end), 3),
        "max_tilt_deg": round(float(np.max(tilt)), 1), "fell": bool(np.max(tilt) > 60.0),
        "snow_depth_m": depth, "deepest_print_m": round(float(depth - inner.min()), 4),
        "particles": 0 if snow is None else int(snow.data.particle_pos_w.torch.reshape(-1, 3).shape[0]),
        "ground": "hard" if args.hard else "mpm_snow",
        "yield_pressure": None if args.hard else env_cfg.scene.snow.spawn.material.yield_pressure,
        "coupling": None if args.hard else f"{args.couple_mode} x{args.couple_iters} {args.relax}",
        "sim_seconds_per_wall_second": round(args.seconds / wall, 3),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out, body_names=np.array(body_names), poses=poses.astype(np.float32), heightmaps=hm,
        bed_lower=lo, bed_upper=hi, cell=args.cell, dt=uenv.step_dt, vel_cmd=np.stack(vel_cmd),
        vel_meas=np.stack(vel_meas), tilt=np.array(tilt), env_origin=origin, metrics=json.dumps(metrics),
    )
    print("[snow_walk] metrics", json.dumps(metrics), flush=True)
    print(f"[snow_walk] wrote {args.out}", flush=True)
    env.close()
