# MicroDuck in the Snow

[![MicroDuck walking past a Christmas tree in the snow world](docs/media/poster.jpg)](https://kabilankb.github.io/microduck-snow/)

**[Project page and film](https://kabilankb.github.io/microduck-snow/)**

An Isaac Lab extension for Pollen Robotics' **MicroDuck** (everything here is simulation):

1. it learns to walk **on normal flat ground** (Isaac Lab 3 + Newton);
2. the trained duck then walks through **simulated snow**: Newton's implicit **MPM** solver, coupled both ways with the
   robot, so the feet press footprints into the snow and the snow pushes back;
3. a **snow world** in Isaac Sim 5.1 (RTX), with a decorated Christmas tree and **falling snow simulated by Omni
   PhysX particles**, replays those walks;
4. `film/run_film.sh` turns all of it into a 52 s film, *MicroDuck in the Snow*.

| Task | What it is |
|---|---|
| `MicroDuckSnow-Flat-v0` | Training: the upstream `IsaacContrib-Velocity-Flat-MicroDuck` task (Newton MuJoCo-Warp, BAM servo model, `presets=backlash`), unchanged |
| `MicroDuckSnow-MPM-Play-v0` | Playback only: one duck on a bed of implicit-MPM snow, coupled to the robot by Isaac Lab's proxy coupler (the setup of Isaac Lab's `IsaacContrib-G1-Terrain` granular course) |

## Install

Needs Linux, an NVIDIA GPU, [uv](https://docs.astral.sh/uv/), a checkout of Isaac Lab 3 next to this folder
(`../IsaacLab3`, see `[tool.uv.sources]` in `pyproject.toml`) and, for the snow world, an Isaac Sim 5.1 binary install
(`$ISAACSIM_ROOT`, default `~/isaacsim`).

```bash
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab3
git -C IsaacLab3 checkout 9860e2bd8638adee97dc08f62299c1243344611a   # the commit this was built on
git clone https://github.com/kabilankb/microduck-snow.git
cd microduck-snow
uv sync
uv run pytest                          # task registration
world/scripts/fetch_assets.sh          # NVIDIA spruce, skies and the MicroDuck USD for the snow world (~150 MB)
```

If your `PYTHONPATH` holds ROS 2 or another OpenUSD build, put `env -u PYTHONPATH` in front of every command below.

## 1. Train on flat ground

```bash
uv run isaaclab train --rl_library rsl_rl --task MicroDuckSnow-Flat-v0 --num_envs 4096 --max_iterations 10000 presets=backlash
```

About 0.7 to 0.8 s per iteration on one RTX PRO 6000 Blackwell when nothing else uses the GPU (10,000 iterations: ~2 h). Logs go to
`logs/rsl_rl/microduck_snow_flat_backlash/<date>/`. Watch it, and export the actor network
(`exported/policy.pt`, used by everything below):

```bash
uv run --extra video isaaclab play --rl_library rsl_rl --task MicroDuckSnow-Flat-v0 --num_envs 25 \
    --checkpoint latest --video --video_length 345 presets=backlash env.commands.base_velocity.debug_vis=false
```

## 2. Walk in simulated snow (Newton MPM)

To skip training, use the included iteration-4500 actor: `--policy policies/microduck_flat_iter4500.pt`.

```bash
uv run python scripts/snow_walk.py --policy logs/rsl_rl/microduck_snow_flat_backlash/<run>/exported/policy.pt \
    --seconds 12 --stand-start 2 --stand-end 2 --speed 0.2 \
    --bed -0.25 -0.3 0 2.5 0.3 0.02 --z-offset -0.01 --yield-pressure 2e3 --out outputs/walk.npz presets=backlash
```

The duck stands, walks straight ahead at the commanded speed, and stands again. The script prints walking metrics and
saves an `.npz` with every link pose and the snow height map at 50 Hz. Useful options:

- `--bed X0 Y0 Z0 X1 Y1 Z1`: the snow bed in the env frame; `Z1` is the snow depth. Pass `--z-offset` = depth - 0.03
  so the duck starts on the snow surface (the task's default bed is 3 cm deep).
- `--yield-pressure`: snow strength. 2 kPa = fresh snow (the feet press through to the ground); 100 kPa and more =
  packed snow (the duck stands on it).
- `--hard`: the same run on the hard ground plane, for comparison.
- `--couple-mode lagged|staggered`, `--couple-iters`, `--relax fixed|aitken`: proxy-coupling settings.
- `--seed`: changes the head-pose commands and start noise.

Snow material (Newton's `example_mpm_snow_ball` values): density 400 kg/m^3, E = 1.4 MPa, Poisson 0.3, friction 0.5,
hardening 5, tensile ratio 0.2; 1 cm voxels with 8 particles each. A 3.2 m x 0.6 m x 2 cm strip is ~310k particles
and runs at ~0.085 simulated seconds per wall-clock second, using ~14 GB of GPU memory.

### What the snow does to a flat-trained duck

`film/sweep.py` measures one policy on hard ground and in snow (`results/sweep.json` holds the published run). Iteration-4500 checkpoint,
7 s walks at 0.2 m/s commanded, 2 runs per condition:

| Ground | Walking speed | Falls |
|---|---|---|
| hard ground | 0.19 m/s | no |
| 1 cm fresh snow (2 kPa yield) | 0.17 m/s | no |
| 2 cm fresh snow | 0.13 m/s | no |
| 3 cm fresh snow | 0.11 m/s | no |
| 3 cm packed snow (100 kPa) | - | yes |

The policy tracks a velocity, not a heading, so it drifts sideways. One of the two 3 cm runs left the 0.6 m wide bed
after 5.3 s; counting only the time on snow gives the same rounded speeds as the table.

**The three 30 s film walks are only partly on snow.** Each duck curved off the side of the strip after 9 to 11 s of
walking, having covered 1.3 to 1.6 m of 2 cm snow at 0.14 m/s, and finished on the bare ground plane. The snow world draws
snow there too, so in the later shots of the film the ducks are walking on hard ground. None of the three fell. The
`distance_m` and `mean_walking_speed` that `snow_walk.py` prints for them cover the whole walk, not just the snow.

In fresh snow the feet press through to the hard ground: the duck walks, slower in deeper snow. On packed snow it
stands on the snow itself, which supports a 0.6 kg robot softly and one step late; the knees fold and it falls.
Moving the bed away from the duck (coupler still on) gives normal walking, so the falls come from the snow contact,
not from the coupling setup. Next steps: train with soft, compliant ground contact, and add heading control so that long walks stay on the snow.

## 3. The snow world (Isaac Sim 5.1)

```bash
world/run_world.sh outputs/duck_1.npz outputs/duck_2.npz outputs/duck_3.npz            # GUI on :0, loops
world/run_world.sh ... --headless --record outputs/world.mp4                          # 1080p video
world/run_world.sh ... --preview outputs/stills                                       # stills
```

A moonlit clearing in a spruce forest (NVIDIA Vegetation `Colorado_Spruce`, NVIDIA `moonlit_golf` sky), a decorated
Christmas tree (220-bulb chasing light string, baubles, star, presents), four lanterns, and up to three ducks in Santa
hats walking the sides of a triangle around the tree. In the viewport camera menu, **Tour** is the film's camera.

- **The ducks and their footprints are replays** of `snow_walk.py` recordings: each run is placed on one side of the
  triangle; the duck's links follow the recorded poses (a physics-free copy of the USD made by
  `world/scripts/make_visual_duck.py`) and the snow surface mesh takes the recorded height-map changes.
- **The falling snow is simulated live** by Omni PhysX: a GPU PBD particle system with 120k flakes (gravity scale
  0.15, max velocity 0.55 m/s, a light wind), landing on the snow. The flakes do not touch the ducks.

## 4. The film

```bash
film/run_film.sh            # newest run and checkpoint; ~30 min after training
```

Exports the policy and records the training clip, runs the sweep and three 30 s snow walks, renders the snow world,
synthesises the music (`film/make_music.py`: *Jingle Bells*, J. L. Pierpont, 1857, public domain; no samples) and edits
`outputs/microduck_in_the_snow.mp4` (`film/make_film.py`: title, training, snow world, results card, credits; cut on
the music's bars at 140 BPM).

## Notes

- `src/microduck_snow/coupling_patch.py`: Isaac Lab binds the BAM servo model only to a plain MuJoCo-Warp solver.
  Inside the coupler it is one entry of a coupled solver; the patch hands the servo bridge that entry. Isaac Lab's
  own sources are untouched.
- Newton contact sensors are not supported with `CouplerProxyCfg` yet. The policy (actor) does not read them, so the
  MPM task drops the contact sensors, critic observations, rewards and curriculum; `snow_walk.py` runs the exported
  actor directly.
- The simulated snow bed has open sides that slump a little; the snow world fades the recorded change out over the
  last 3 to 10 cm of each bed.
- Licences: MicroDuck geometry CC BY-NC-SA 4.0 (non-commercial; see `world/assets/duck/LICENSE`), the rest of the
  MicroDuck asset Apache-2.0; NVIDIA assets under their terms and not included here; Geist fonts SIL OFL 1.1
  (`film/fonts/OFL.txt`); this project's code BSD-3-Clause. The film and images show the MicroDuck geometry, so they are
  shared under CC BY-NC-SA 4.0 as well.
