#!/usr/bin/env python3
"""Make a visual-only copy of the MicroDuck USD (no rigid bodies, colliders, joints or Newton actuators).

The snow world replays recorded link poses on this copy, and the only simulated thing there is the falling snow
(PhysX particles). Physics left on the duck's instanced parts would become invisible static colliders for the
snowflakes, so everything physical is removed from a flattened copy. Run with Isaac Sim's python.sh (pxr).
"""
from pathlib import Path

from pxr import Sdf, Usd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "assets" / "duck" / "microduck_walk.usd"
OUT = ROOT / "assets" / "duck" / "microduck_visual.usd"

layer = Usd.Stage.Open(str(SRC)).Flatten()
stage = Usd.Stage.Open(layer)
removed_api = removed_prims = 0
to_remove = []
for prim in stage.TraverseAll():
    t = prim.GetTypeName()
    if t.startswith("Physics") or t.startswith("Newton") or prim.GetName() in ("Physics", "joints"):
        to_remove.append(prim.GetPath())
        continue
    for api in list(prim.GetAppliedSchemas()):
        if api.startswith(("Physics", "Physx", "Newton", "Mjc", "MuJoCo", "Mujoco")):
            prim.RemoveAppliedSchema(api)
            removed_api += 1
    for prop in list(prim.GetAuthoredProperties()):
        if prop.GetName().split(":")[0] in ("physics", "physxCollision", "physxRigidBody", "newton", "mjc", "mujoco"):
            prim.RemoveProperty(prop.GetName())
for path in sorted(to_remove, key=lambda p: -len(str(p))):
    if stage.GetPrimAtPath(path):
        stage.RemovePrim(path)
        removed_prims += 1
stage.GetRootLayer().Export(str(OUT))
print(f"wrote {OUT}: removed {removed_api} physics schemas and {removed_prims} physics prims")
