#!/usr/bin/env bash
# Open the MicroDuck snow world in the Isaac Sim 5.1 GUI (loops the recorded walks; it keeps snowing).
#   world/run_world.sh                                   uses outputs/duck_1..3.npz
#   world/run_world.sh a.npz b.npz c.npz                 your own snow_walk recordings (one duck each)
#   world/run_world.sh ... --record out.mp4 --headless   render a video instead
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export DISPLAY="${DISPLAY:-:0}"
if [ -z "${XAUTHORITY:-}" ] && [ -f "/run/user/$(id -u)/gdm/Xauthority" ]; then
  export XAUTHORITY="/run/user/$(id -u)/gdm/Xauthority"
fi
runs=()
while [ $# -gt 0 ] && [[ "$1" == *.npz ]]; do runs+=("$1"); shift; done
[ ${#runs[@]} -eq 0 ] && runs=(outputs/duck_1.npz outputs/duck_2.npz outputs/duck_3.npz)
# PYTHONPATH on this machine carries ROS 2 and a custom OpenUSD build; Isaac Sim must not see them.
exec env -u PYTHONPATH "${ISAACSIM_ROOT:-$HOME/isaacsim}/python.sh" world/scripts/snow_world.py --runs "${runs[@]}" "$@"
