#!/usr/bin/env bash
# Download the snow world's NVIDIA assets into world/assets (they are git-ignored), then build the visual-only duck.
#   Colorado_Spruce + its materials (NVIDIA Vegetation library), night/evening sky HDRs (NVIDIA Skies),
#   MicroDuck (Isaac Lab 6.3 asset library, Pollen Robotics; geometry CC BY-NC-SA 4.0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../assets"
B=https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets
get() { mkdir -p "$(dirname "$2")"; [ -s "$2" ] || curl -sfL -o "$2" "$B/$1"; }
get Vegetation/Trees/Colorado_Spruce.usd Vegetation/Trees/Colorado_Spruce.usd
for f in TreeBark_10.mdl Spruce_needles.mdl textures/alter49_tree10_basecolor.png textures/alter49_tree10_normal.png \
         textures/alter49_tree10_roughness.png textures/spruce_needles.png; do
  get "Vegetation/Trees/materials/$f" "Vegetation/Trees/materials/$f"
done
for f in Night/moonlit_golf_4k.hdr Night/kloppenheim_02_4k.hdr Evening/evening_road_01_4k.hdr; do
  get "Skies/$f" "skies/$(basename "$f")"
done
M=Isaac/6.3/Isaac/IsaacLab/Robots/PollenRobotics/MicroDuck
for f in microduck_walk.usd LICENSE ATTRIBUTION.txt; do get "$M/$f" "duck/$f"; done
cd ..
env -u PYTHONPATH "${ISAACSIM_ROOT:-$HOME/isaacsim}/python.sh" scripts/make_visual_duck.py
echo "assets ready in world/assets"
