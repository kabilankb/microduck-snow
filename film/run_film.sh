#!/usr/bin/env bash
# Make "MicroDuck in the Snow" from a finished MicroDuckSnow-Flat-v0 training run:
#   1. export the policy + record the flat-ground training clip (Isaac Lab, Newton viewer)
#   2. speed sweep: hard ground vs 1/2/3 cm fresh snow vs packed snow (Newton MPM)   -> outputs/sweep.json
#   3. three 30 s snow walks for the film (Newton MPM, 2 cm fresh snow)              -> outputs/duck_*.npz
#   4. render the snow world (Isaac Sim 5.1 RTX, Omni PhysX snowfall)                -> outputs/world.mp4
#   5. music + edit                                                                  -> outputs/microduck_in_the_snow.mp4
# Usage: film/run_film.sh [run_dir] [checkpoint]     (defaults: newest run, newest checkpoint)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY="${FILM_PYTHON:-python3}"   # any Python with numpy, scipy, soundfile, Pillow
ISAACSIM="${ISAACSIM_ROOT:-$HOME/isaacsim}/python.sh"
RUN="${1:-$(ls -d logs/rsl_rl/microduck_snow_flat_backlash/*/ | tail -1)}"
CKPT="${2:-$(ls "$RUN" | grep -E '^model_[0-9]+\.pt$' | sort -V | tail -1)}"
ITERS="${CKPT//[!0-9]/}"
mkdir -p outputs
echo "[film] run $RUN checkpoint $CKPT"

echo "[film] 1/5 export + training clip"
env -u PYTHONPATH uv run --extra video isaaclab play --rl_library rsl_rl --task MicroDuckSnow-Flat-v0 \
  --num_envs 25 --checkpoint "$RUN/$CKPT" --video --video_length 345 presets=backlash \
  env.commands.base_velocity.debug_vis=false env.scene.env_spacing=0.9 \
  "env.sim.visualizer_cfgs.eye=[1.9,-2.3,0.75]" "env.sim.visualizer_cfgs.lookat=[0.0,0.0,0.08]" > outputs/play.log 2>&1
cp "$RUN/exported/policy.pt" outputs/policy.pt
cp "$(ls -t "$RUN"/videos/play/clip_${CKPT%.pt}_*.mp4 | head -1)" outputs/training.mp4

echo "[film] 2/5 speed sweep"
env -u PYTHONPATH "$PY" film/sweep.py --policy outputs/policy.pt --iterations "$ITERS" --seeds 2 --parallel 3

echo "[film] 3/5 snow walks"
for seed in 1 2 3; do
  env -u PYTHONPATH uv run --extra video python scripts/snow_walk.py --policy outputs/policy.pt --seconds 30 \
    --stand-start 2 --stand-end 2 --speed 0.2 --bed -0.25 -0.3 0 3.8 0.3 0.02 --z-offset -0.01 \
    --yield-pressure 2e3 --seed "$seed" --out "outputs/duck_$seed.npz" presets=backlash > "outputs/duck_$seed.log" 2>&1 &
done
wait
grep -h "metrics" outputs/duck_*.log

echo "[film] 4/5 snow world"
env -u PYTHONPATH "$ISAACSIM" world/scripts/snow_world.py --runs outputs/duck_1.npz outputs/duck_2.npz outputs/duck_3.npz \
  --headless --record outputs/world.mp4 --subframes 3 > outputs/world.log 2>&1

echo "[film] 5/5 music + edit"
"$PY" film/make_music.py film/music.wav 2
"$PY" film/make_film.py "$ITERS"
echo "[film] done: outputs/microduck_in_the_snow.mp4"
