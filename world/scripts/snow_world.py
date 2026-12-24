#!/usr/bin/env python3
"""MicroDuck snow world (Isaac Sim 5.1, RTX): ducks walk through snow around a Christmas tree while it snows.

What is simulated where:
- The ducks and the snow they walk in come from Newton (scripts/snow_walk.py in the project root): the trained policy
  walking on an implicit-MPM snow bed, coupled both ways. Each recorded run (.npz) holds the duck's link poses and the
  snow height map at 50 Hz. Here every run is placed on one side of a triangle around the tree and replayed: the
  links follow the recording and the snow surface takes the recorded footprints.
- The falling snow is simulated live by Omni PhysX (a GPU PBD particle system): flakes fall slowly, drift and settle on
  the snow. They do not touch the ducks (the duck motion is a replay).

Modes:  GUI (default) | --record out.mp4 [--cam tour|wide] | --preview DIR (stills).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--runs", type=Path, nargs="+", required=True, help="snow_walk .npz recordings, one per duck")
ap.add_argument("--headless", action="store_true")
ap.add_argument("--record", type=Path)
ap.add_argument("--cam", choices=["tour", "wide"], default="tour")
ap.add_argument("--duration", type=float, default=None, help="seconds (default: length of the longest run)")
ap.add_argument("--fps", type=int, default=30)
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--subframes", type=int, default=3)
ap.add_argument("--preview", type=Path, help="render stills into this folder and exit")
ap.add_argument("--preview-time", type=float, default=8.0)
ap.add_argument("--flakes", type=int, default=120000, help="falling snowflakes (0 = no snowfall)")
ap.add_argument("--sky", default="moonlit_golf_4k.hdr")
ap.add_argument("--save-scene", type=Path, default=ROOT / "scenes" / "snow_world.usda")
ARGS = ap.parse_args()

from isaacsim import SimulationApp  # noqa: E402

simulation_app = SimulationApp({"headless": ARGS.headless or ARGS.preview is not None, "width": 1600, "height": 900,
                                "renderer": "RaytracedLighting", "anti_aliasing": 3})

import carb  # noqa: E402
import omni.kit.commands  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import omni.usd  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.utils.viewports import set_camera_view  # noqa: E402
from omni.physx.scripts import particleUtils, physicsUtils  # noqa: E402
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt  # noqa: E402

A = ROOT / "assets"
TREE_USD = A / "Vegetation" / "Trees" / "Colorado_Spruce.usd"
DUCK_USD = A / "duck" / "microduck_visual.usd"
ENVELOPE = json.loads((A / "tree_envelope.json").read_text())

# ----------------------------------------------------------------------------- layout (m, Z up)
SNOW_TOP = 0.03            # snow surface height; set from the recordings (bed top above the ground plane at z = 0)
TREE = np.array([0.0, 0.0])
TREE_H, TREE_BASE = 2.3, SNOW_TOP - 0.02
TREE_YAW = 15.0
TREE_XY = 0.0050
TREE_Z = (TREE_H - TREE_BASE) / ENVELOPE["z1"]
TRI_R = 2.4                # ducks walk the sides of a triangle around the tree (circumradius)
GRID_HALF, GRID_CELL = 3.3, 0.016   # deformable snow grid around the tree

stage: Usd.Stage = None
_mats: dict = {}


# ----------------------------------------------------------------------------- small helpers
def xform(path, t=(0, 0, 0), yaw=0.0, scale=(1, 1, 1)):
    x = UsdGeom.Xform.Define(stage, path)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t)))
    x.AddRotateZOp().Set(float(yaw))
    x.AddScaleOp().Set(Gf.Vec3f(*map(float, scale)))
    return x


def pbr(name, color, rough=0.5, metal=0.0, emissive=None):
    if name in _mats:
        return _mats[name]
    m = UsdShade.Material.Define(stage, f"/World/Looks/{name}")
    s = UsdShade.Shader.Define(stage, f"/World/Looks/{name}/Shader")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(rough)
    s.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
    if emissive is not None:
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*emissive))
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    _mats[name] = m
    return m


def glow(name, color, intensity, base=(0.9, 0.9, 0.9), rough=0.2):
    path = f"/World/Looks/{name}"
    if name not in _mats:
        omni.kit.commands.execute("CreateMdlMaterialPrim", mtl_url="OmniPBR.mdl", mtl_name="OmniPBR", mtl_path=path)
        sh = UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Shader"))
        sh.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*base))
        sh.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(rough)
        sh.CreateInput("enable_emission", Sdf.ValueTypeNames.Bool).Set(True)
        sh.CreateInput("emissive_color", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        sh.CreateInput("emissive_intensity", Sdf.ValueTypeNames.Float).Set(intensity)
        _mats[name] = UsdShade.Material(stage.GetPrimAtPath(path))
    return _mats[name], UsdShade.Shader(stage.GetPrimAtPath(f"{path}/Shader")).GetInput("emissive_intensity")


def bind(geom, mat):
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat)


def box(path, center, size, mat=None, yaw=0.0):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if yaw:
        c.AddRotateZOp().Set(float(yaw))
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    if mat is not None:
        bind(c, mat)
    return c


def cyl(path, center, radius, height, mat=None, axis="Z", rot=None):
    c = UsdGeom.Cylinder.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr(axis)
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if rot is not None:
        c.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    if mat is not None:
        bind(c, mat)
    return c


def sphere(path, center, radius, mat=None):
    s = UsdGeom.Sphere.Define(stage, path)
    s.CreateRadiusAttr(radius)
    s.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if mat is not None:
        bind(s, mat)
    return s


def cone(path, center, radius, height, mat=None, rot=None):
    c = UsdGeom.Cone.Define(stage, path)
    c.CreateRadiusAttr(radius)
    c.CreateHeightAttr(height)
    c.CreateAxisAttr("Z")
    c.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    if rot is not None:
        c.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))
    if mat is not None:
        bind(c, mat)
    return c


def mesh(path, points, faces, mat=None):
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, dtype=np.float32)))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([len(f) for f in faces]))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([int(i) for f in faces for i in f]))
    m.CreateSubdivisionSchemeAttr("none")
    if mat is not None:
        bind(m, mat)
    return m


def light_at(light, t, rot=None):
    x = UsdGeom.Xformable(light.GetPrim())
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, t)))
    if rot is not None:
        x.AddRotateXYZOp().Set(Gf.Vec3f(*map(float, rot)))


def look_at(cam, eye, target):
    m = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eye)), Gf.Vec3d(*map(float, target)), Gf.Vec3d(0, 0, 1)).GetInverse()
    x = UsdGeom.Xformable(cam.GetPrim())
    ops = x.GetOrderedXformOps()
    if not ops:
        ops = [x.AddTransformOp()]
    ops[0].Set(m)


def camera(path, eye, target, focal=24.0):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.CreateFocalLengthAttr(focal)
    cam.CreateHorizontalApertureAttr(36.0)
    cam.CreateVerticalApertureAttr(20.25)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 300.0))
    look_at(cam, eye, target)
    return cam


# ----------------------------------------------------------------------------- recorded runs
class Run:
    """One recorded duck walk, placed in the world by a 2D rigid transform (start point + heading)."""

    def __init__(self, path: Path, start_xy, heading):
        d = np.load(path)
        self.names = [str(n) for n in d["body_names"]]
        self.origin = np.array(d["env_origin"], dtype=float)
        self.poses = d["poses"].astype(np.float64)          # (T, B, 7) pos + quat (x, y, z, w), world of the sim
        self.poses[:, :, :3] -= self.origin
        self.h = d["heightmaps"].astype(np.float32)          # (T, nx, ny) snow height above the bed bottom
        self.lo = np.array(d["bed_lower"]) - self.origin
        self.hi = np.array(d["bed_upper"]) - self.origin
        self.cell = float(d["cell"])
        self.dt = float(d["dt"])
        self.T = len(self.poses)
        self.metrics = json.loads(str(d["metrics"]))
        self.start = np.array(start_xy, dtype=float)
        self.heading = float(heading)
        c, s = math.cos(heading), math.sin(heading)
        self.R2 = np.array([[c, -s], [s, c]])
        self.M = np.eye(4)
        self.M[:2, :2] = self.R2
        self.M[:2, 3] = self.start

    @property
    def duration(self):
        return self.T * self.dt

    def frame(self, t):
        f = min(max(t / self.dt, 0.0), self.T - 1.0)
        i = int(f)
        return i, min(i + 1, self.T - 1), f - i

    def link_worlds(self, t):
        i, j, w = self.frame(t)
        out = {}
        for b, name in enumerate(self.names):
            p = (1 - w) * self.poses[i, b, :3] + w * self.poses[j, b, :3]
            q0, q1 = self.poses[i, b, 3:], self.poses[j, b, 3:]
            if np.dot(q0, q1) < 0:
                q1 = -q1
            q = (1 - w) * q0 + w * q1
            q /= np.linalg.norm(q)
            x, y, z, qw = q
            Rm = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * qw), 2 * (x * z + y * qw)],
                           [2 * (x * y + z * qw), 1 - 2 * (x * x + z * z), 2 * (y * z - x * qw)],
                           [2 * (x * z - y * qw), 2 * (y * z + x * qw), 1 - 2 * (x * x + y * y)]])
            T = np.eye(4)
            T[:3, :3] = Rm
            T[:3, 3] = p
            out[name] = self.M @ T
        return out

    def delta(self, t):
        """Snow height change since the start (footprints negative, pushed-up rims positive)."""
        i, j, w = self.frame(t)
        return (1 - w) * self.h[i] + w * self.h[j] - self.h[0]


# ----------------------------------------------------------------------------- the deformable snow surface
class SnowSurface:
    """A grid mesh around the tree: SNOW_TOP plus the recorded footprints of every run."""

    def __init__(self, runs):
        n = int(round(2 * GRID_HALF / GRID_CELL)) + 1
        self.n = n
        g = np.linspace(-GRID_HALF, GRID_HALF, n)
        self.X, self.Y = np.meshgrid(g, g, indexing="ij")
        rng = np.random.default_rng(5)
        # gentle drifts away from the trails, a mound at the tree, a rim at the grid edge (meets the far terrain)
        r = np.hypot(self.X, self.Y)
        noise = np.zeros_like(self.X)
        for k in range(6):
            a, ph, fr = rng.uniform(0, 2 * np.pi), rng.uniform(0, 2 * np.pi), rng.uniform(1.2, 3.5)
            noise += 0.004 * np.sin(fr * (self.X * np.cos(a) + self.Y * np.sin(a)) + ph)
        self.trail_mask = np.zeros_like(self.X, dtype=bool)
        self.samplers = []
        for run in runs:
            # world -> bed frame
            rel = np.stack([self.X - run.start[0], self.Y - run.start[1]], -1) @ run.R2
            u = (rel[..., 0] - run.lo[0]) / run.cell - 0.5
            v = (rel[..., 1] - run.lo[1]) / run.cell - 0.5
            nx, ny = run.h.shape[1:]
            inside = (u >= 0) & (u <= nx - 1) & (v >= 0) & (v <= ny - 1)
            near = (u >= -8) & (u <= nx + 7) & (v >= -8) & (v <= ny + 7)
            self.trail_mask |= near
            idx = np.nonzero(inside)
            uu, vv = u[idx], v[idx]
            i0, j0 = np.floor(uu).astype(int), np.floor(vv).astype(int)
            i1, j1 = np.minimum(i0 + 1, nx - 1), np.minimum(j0 + 1, ny - 1)
            # the simulated bed has open sides that slump a little: fade the recorded change out at its edges
            edge = np.minimum.reduce([uu, nx - 1 - uu, vv, ny - 1 - vv]) * run.cell
            fade = np.clip((edge - 0.03) / 0.07, 0.0, 1.0)
            fade = fade * fade * (3 - 2 * fade)
            self.samplers.append((run, idx, i0, j0, i1, j1, uu - i0, vv - j0, fade))
        mound = 0.06 * np.exp(-((r / 0.75) ** 2))
        rim = 0.0 * r
        self.base = SNOW_TOP + np.where(self.trail_mask, 0.0, noise) + mound + rim
        faces = []
        idx = np.arange(n * n).reshape(n, n)
        a, b, c, d = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
        self.counts = Vt.IntArray(np.full(len(a), 4, dtype=np.int32).tolist())
        self.indices = Vt.IntArray(np.stack([a, b, c, d], 1).ravel().astype(np.int32).tolist())
        self.mesh = UsdGeom.Mesh.Define(stage, "/World/Snow/Surface")
        self.mesh.CreateFaceVertexCountsAttr(self.counts)
        self.mesh.CreateFaceVertexIndicesAttr(self.indices)
        self.mesh.CreateSubdivisionSchemeAttr("none")
        self.mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        bind(self.mesh, pbr("Snow", (0.90, 0.93, 0.98), rough=0.62))
        self.update(0.0)

    def update(self, t):
        h = self.base.copy()
        for run, idx, i0, j0, i1, j1, fu, fv, fade in self.samplers:
            dlt = run.delta(t)
            val = ((1 - fu) * (1 - fv) * dlt[i0, j0] + fu * (1 - fv) * dlt[i1, j0]
                   + (1 - fu) * fv * dlt[i0, j1] + fu * fv * dlt[i1, j1])
            h[idx] += val * fade
        gx, gy = np.gradient(h, GRID_CELL)
        nrm = np.stack([-gx, -gy, np.ones_like(h)], -1)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        pts = np.stack([self.X, self.Y, h], -1).reshape(-1, 3).astype(np.float32)
        self.mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts))
        self.mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(nrm.reshape(-1, 3).astype(np.float32)))


# ----------------------------------------------------------------------------- landscape
def build_landscape(rng):
    snow = pbr("Snow", (0.90, 0.93, 0.98), rough=0.62)
    # far terrain: a polar mesh from the grid edge outwards, rising into drifts and hills
    rings, segs = 60, 160
    pts, faces = [], []
    for i in range(rings + 1):
        r = GRID_HALF * 1.42 + (120.0 - GRID_HALF * 1.42) * (i / rings) ** 2
        for j in range(segs):
            a = 2 * math.pi * j / segs
            hill = (0.0 if r < 6 else 0.35 * (r - 6) / 10) * (1 + 0.6 * math.sin(3 * a + 1.3) * math.sin(0.11 * r))
            hill += 4.0 * max(0.0, (r - 25) / 95) ** 1.3 * (0.6 + 0.4 * math.sin(2 * a + 0.4))
            pts.append((r * math.cos(a), r * math.sin(a), SNOW_TOP + min(hill, 14.0)))
    for i in range(rings):
        for j in range(segs):
            a, b = i * segs + j, i * segs + (j + 1) % segs
            faces.append([a, b, b + segs, a + segs])
    mesh("/World/Snow/Far", pts, faces, snow)
    # fill between the square grid and the far ring
    box("/World/Snow/Under", (0, 0, SNOW_TOP / 2 - 0.0015), (GRID_HALF * 3, GRID_HALF * 3, SNOW_TOP), snow)
    # a ring of spruces (instanced references of the same NVIDIA asset)
    k = 0
    for ring_r, count in ((10.5, 13), (14.0, 16), (19.0, 20), (27.0, 24)):
        for i in range(count):
            a = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / count + ring_r
            r = ring_r + rng.uniform(-1.2, 1.2)
            s = rng.uniform(0.9, 1.7) * (1 + ring_r / 30)
            p = xform(f"/World/Forest/Spruce_{k}", (r * math.cos(a), r * math.sin(a), SNOW_TOP - 0.05),
                      rng.uniform(0, 360), (0.006 * s, 0.006 * s, 0.0075 * s))
            p.GetPrim().GetReferences().AddReference(str(TREE_USD))
            p.GetPrim().SetInstanceable(True)
            k += 1


# ----------------------------------------------------------------------------- the Christmas tree
def tree_radius(z, theta):
    env, nz, nt = ENVELOPE["env"], ENVELOPE["NZ"], ENVELOPE["NT"]
    zc = (z - TREE_BASE) / TREE_Z
    fz = (zc - ENVELOPE["z0"]) / (ENVELOPE["z1"] - ENVELOPE["z0"]) * nz - 0.5
    tl = (theta - math.radians(TREE_YAW) + math.pi) % (2 * math.pi) - math.pi
    ft = (tl + math.pi) / (2 * math.pi) * nt - 0.5
    z0, t0 = int(math.floor(fz)), int(math.floor(ft))
    az, at = fz - z0, ft - t0

    def e(a, b):
        return env[min(max(a, 0), nz - 1)][b % nt]
    r = ((1 - az) * ((1 - at) * e(z0, t0) + at * e(z0, t0 + 1)) + az * ((1 - at) * e(z0 + 1, t0) + at * e(z0 + 1, t0 + 1)))
    return r * TREE_XY


def on_tree(z, th, inset=0.92):
    r = tree_radius(z, th) * inset
    return np.array([TREE[0] + r * math.cos(th), TREE[1] + r * math.sin(th), z])


def build_tree(rng):
    t = xform("/World/Tree/Spruce", (TREE[0], TREE[1], TREE_BASE), TREE_YAW, (TREE_XY, TREE_XY, TREE_Z))
    t.GetPrim().GetReferences().AddReference(str(TREE_USD))
    # baubles
    cols = [("BaubleRed", (0.75, 0.02, 0.03), 0.18, 0.6), ("BaubleGold", (0.95, 0.70, 0.25), 0.15, 1.0),
            ("BaubleSilver", (0.85, 0.86, 0.9), 0.08, 1.0), ("BaubleBlue", (0.05, 0.15, 0.65), 0.15, 0.5)]
    mats = [pbr(n, c, r, m) for n, c, r, m in cols]
    for i in range(70):
        f = (i + 0.5) / 70
        z = 0.3 + (TREE_H - 0.6) * (1 - math.sqrt(1 - f))
        th = (i * 2.39996 + rng.uniform(-0.2, 0.2)) % (2 * math.pi) - math.pi
        sphere(f"/World/Tree/Baubles/B{i}", on_tree(z, th, 0.86), 0.028 + 0.014 * rng.random(), mats[i % 4])
    # serial light string: 5 colours x 4 phase groups of OmniPBR emission, animated as a chase
    palette = [(1.0, 0.12, 0.08), (0.10, 1.0, 0.25), (0.15, 0.35, 1.0), (1.0, 0.75, 0.15), (1.0, 0.92, 0.75)]
    groups = {(c, p): glow(f"Bulb_{c}_{p}", palette[c], 5000.0) for c in range(5) for p in range(4)}
    for i in range(220):
        f = i / 219
        z = 0.2 + (TREE_H - 0.4) * f
        th = (2 * math.pi * 7.5 * f) % (2 * math.pi) - math.pi
        s = sphere(f"/World/Tree/Lights/Bulb_{i}", on_tree(z, th, 0.95), 0.012, groups[(i % 5, (i // 5) % 4)][0])
        s.AddScaleOp().Set(Gf.Vec3f(1, 1, 1.35))
    tree_lights = []
    for i in range(10):
        z = 0.35 + (TREE_H - 0.9) * i / 9
        th = i * 2.4 % (2 * math.pi) - math.pi
        sl = UsdLux.SphereLight.Define(stage, f"/World/Tree/Lights/Glow_{i}")
        sl.CreateRadiusAttr(0.04)
        sl.CreateIntensityAttr(9000.0)
        sl.CreateColorAttr(Gf.Vec3f(*palette[i % 5]))
        light_at(sl, on_tree(z, th, 0.75))
        tree_lights.append((sl, i % 5))
    # star
    R, r, th = 0.13, 0.055, 0.03
    pts = []
    for zf in (-th / 2, th / 2):
        pts.append((0.0, zf, 0.0))
        for i in range(10):
            a = math.pi / 2 + i * math.pi / 5
            rad = R if i % 2 == 0 else r
            pts.append((rad * math.cos(a), zf, rad * math.sin(a)))
    faces = []
    for i in range(10):
        faces += [[0, 1 + i, 1 + (i + 1) % 10], [11, 12 + (i + 1) % 10, 12 + i],
                  [1 + i, 12 + i, 12 + (i + 1) % 10, 1 + (i + 1) % 10]]
    star_mat, star_inp = glow("StarGold", (1.0, 0.78, 0.30), 6000.0, base=(1.0, 0.8, 0.35))
    xform("/World/Tree/Star", (TREE[0], TREE[1], TREE_H + 0.06), 0.0)
    mesh("/World/Tree/Star/Mesh", pts, faces, star_mat)
    sl = UsdLux.SphereLight.Define(stage, "/World/Tree/Star/Light")
    sl.CreateRadiusAttr(0.05)
    sl.CreateIntensityAttr(25000.0)
    sl.CreateColorAttr(Gf.Vec3f(1.0, 0.8, 0.45))
    # presents on the snow under the tree
    wraps = [((0.75, 0.05, 0.06), (0.95, 0.80, 0.30)), ((0.05, 0.40, 0.15), (0.95, 0.10, 0.10)),
             ((0.10, 0.20, 0.60), (0.95, 0.95, 0.95)), ((0.95, 0.93, 0.88), (0.80, 0.05, 0.05)),
             ((0.90, 0.70, 0.20), (0.10, 0.35, 0.15))]
    for i, (rr, a, sx, sy, sz) in enumerate([(0.62, -2.0, 0.28, 0.22, 0.2), (0.6, -1.2, 0.22, 0.22, 0.15),
                                               (0.66, -0.4, 0.3, 0.25, 0.13), (0.58, 0.6, 0.2, 0.2, 0.24),
                                               (0.64, 1.5, 0.26, 0.2, 0.17), (0.6, 2.5, 0.3, 0.24, 0.2)]):
        p, rb = wraps[i % 5]
        root = f"/World/Gifts/G{i}"
        xform(root, (rr * math.cos(a), rr * math.sin(a), SNOW_TOP + 0.03), math.degrees(a) + 15 * i)
        pm, rm = pbr(f"Wrap_{i % 5}", p, 0.55), pbr(f"Ribbon_{i % 5}", rb, 0.3, 0.3)
        box(f"{root}/Box", (0, 0, sz / 2), (sx, sy, sz), pm)
        box(f"{root}/RA", (0, 0, sz / 2), (sx + 0.004, 0.025, sz + 0.004), rm)
        box(f"{root}/RB", (0, 0, sz / 2), (0.025, sy + 0.004, sz + 0.004), rm)
        sphere(f"{root}/Bow", (0, 0, sz + 0.012), 0.022, rm)
    return groups, tree_lights, star_inp


def build_lanterns():
    """Four warm lanterns on posts around the clearing: they light the ducks."""
    post = pbr("LanternIron", (0.05, 0.05, 0.055), 0.4, 0.8)
    lamp_mat, _ = glow("LanternGlass", (1.0, 0.72, 0.40), 2500.0, base=(1.0, 0.85, 0.6))
    out = []
    for i, a in enumerate((math.radians(a) for a in (-100, -20, 75, 170))):
        x, y = 3.6 * math.cos(a), 3.6 * math.sin(a)
        cyl(f"/World/Lanterns/L{i}/Post", (x, y, 0.55), 0.02, 1.1, post)
        box(f"/World/Lanterns/L{i}/Cage", (x, y, 1.16), (0.12, 0.12, 0.16), lamp_mat)
        cone(f"/World/Lanterns/L{i}/Roof", (x, y, 1.27), 0.1, 0.07, post)
        sl = UsdLux.SphereLight.Define(stage, f"/World/Lanterns/L{i}/Light")
        sl.CreateRadiusAttr(0.05)
        sl.CreateIntensityAttr(60000.0)
        sl.CreateColorTemperatureAttr(2600.0)
        sl.CreateEnableColorTemperatureAttr(True)
        light_at(sl, (x, y, 1.16))
        out.append(sl)
    return out


def build_sky():
    dome = UsdLux.DomeLight.Define(stage, "/World/Lights/Sky")
    dome.CreateTextureFileAttr(str(A / "skies" / ARGS.sky))
    dome.CreateTextureFormatAttr("latlong")
    dome.CreateIntensityAttr(200.0)
    moon = UsdLux.DistantLight.Define(stage, "/World/Lights/Moon")
    moon.CreateIntensityAttr(520.0)
    moon.CreateAngleAttr(0.6)
    moon.CreateColorAttr(Gf.Vec3f(0.62, 0.72, 1.0))
    light_at(moon, (0, 0, 0), rot=(-50, 0, 35))
    fill = UsdLux.RectLight.Define(stage, "/World/Lights/SoftFill")
    fill.CreateWidthAttr(4.0)
    fill.CreateHeightAttr(2.0)
    fill.CreateIntensityAttr(900.0)
    fill.CreateColorTemperatureAttr(4200.0)
    fill.CreateEnableColorTemperatureAttr(True)
    light_at(fill, (0.0, -5.5, 3.2), rot=(62, 0, 0))
    fill.GetPrim().CreateAttribute("visibleInPrimaryRay", Sdf.ValueTypeNames.Bool).Set(False)


# ----------------------------------------------------------------------------- ducks
class Duck:
    def __init__(self, i, run: Run):
        self.run = run
        self.path = f"/World/Ducks/Duck_{i}"
        UsdGeom.Xform.Define(stage, self.path).GetPrim().GetReferences().AddReference(str(DUCK_USD))
        root = stage.GetPrimAtPath(self.path)
        self.links = {}
        for p in Usd.PrimRange(root):
            if p.GetName() in run.names and p.GetName() not in self.links and p.IsA(UsdGeom.Xformable):
                self.links[p.GetName()] = p
        self.parent = {}
        for name, p in self.links.items():
            q = p.GetParent()
            while q and q != root and q.GetName() not in self.links:
                q = q.GetParent()
            self.parent[name] = q.GetName() if q and q != root else None
        self.ops = {}
        for name, p in self.links.items():
            x = UsdGeom.Xformable(p)
            x.ClearXformOpOrder()
            self.ops[name] = x.AddTransformOp(UsdGeom.XformOp.PrecisionDouble, "replay")
        self.hat = False

    def update(self, t):
        W = self.run.link_worlds(t)
        with Sdf.ChangeBlock():
            for name, op in self.ops.items():
                par = self.parent[name]
                local = W[name] if par is None else np.linalg.inv(W[par]) @ W[name]
                op.Set(Gf.Matrix4d(local.T.tolist()))
        if not self.hat:
            self.add_hat(W)

    def add_hat(self, W):
        self.hat = True
        head = self.links.get("yaw_roll_motion")
        if head is None:
            return
        red, fur = pbr("HatRed", (0.78, 0.03, 0.05), 0.85), pbr("HatFur", (0.97, 0.97, 0.95), 1.0)
        bb = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(head).ComputeAlignedRange()
        Minv = np.linalg.inv(W["yaw_roll_motion"])
        top = Minv @ np.array([(bb.GetMin()[0] + bb.GetMax()[0]) / 2, (bb.GetMin()[1] + bb.GetMax()[1]) / 2,
                               bb.GetMax()[2] - 0.006, 1.0])
        z = Minv[:3, :3] @ np.array([0, 0, 1.0])
        z /= np.linalg.norm(z)
        xh = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0, 0], z)
        xh /= np.linalg.norm(xh)
        H = np.eye(4)
        H[:3, 0], H[:3, 1], H[:3, 2], H[:3, 3] = xh, np.cross(z, xh), z, top[:3]
        hp = f"{head.GetPath()}/SantaHat"
        hx = UsdGeom.Xform.Define(stage, hp)
        hx.AddTransformOp().Set(Gf.Matrix4d(H.T.tolist()))
        cyl(f"{hp}/Brim", (0, 0, 0.006), 0.036, 0.014, fur)
        cone(f"{hp}/Cone", (0, 0, 0.042), 0.031, 0.065, red, rot=(0, -14, 0))
        sphere(f"{hp}/Pom", (-0.016, 0, 0.074), 0.011, fur)

    def position(self, t):
        return self.run.link_worlds(t)["trunk_base"][:3, 3]


# ----------------------------------------------------------------------------- falling snow (Omni PhysX particles)
def build_snowfall(n, rng):
    if n <= 0:
        return
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    px = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    px.CreateEnableGPUDynamicsAttr(True)
    px.CreateBroadphaseTypeAttr("GPU")
    # what the flakes land on: an invisible slab whose top is the snow surface, plus the presents' tops
    g = box("/World/Snowfall/Ground", (0, 0, SNOW_TOP - 0.05), (60, 60, 0.1))
    UsdGeom.Imageable(g.GetPrim()).MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(g.GetPrim())
    radius = 0.004
    particleUtils.add_physx_particle_system(
        stage, "/World/Snowfall/System", simulation_owner=scene.GetPath(), contact_offset=radius * 1.5,
        rest_offset=radius, particle_contact_offset=radius * 1.5, solid_rest_offset=radius,
        fluid_rest_offset=radius * 0.6, solver_position_iterations=2, max_velocity=0.55,
        global_self_collision_enabled=False, non_particle_collision_enabled=True, wind=Gf.Vec3f(0.12, 0.05, 0.0))
    particleUtils.add_pbd_particle_material(stage, "/World/Snowfall/FlakeMaterial", friction=0.95, damping=0.6,
                                            gravity_scale=0.15, adhesion=0.2)
    physicsUtils.add_physics_material_to_prim(stage, stage.GetPrimAtPath("/World/Snowfall/System"),
                                              "/World/Snowfall/FlakeMaterial")
    half = 7.0
    pos = np.c_[rng.uniform(-half, half, n), rng.uniform(-half, half, n), rng.uniform(0.05, 26.0, n)]
    vel = np.c_[rng.normal(0.05, 0.05, n), rng.normal(0.02, 0.05, n), np.full(n, -0.5)]
    widths = rng.uniform(0.005, 0.011, n)
    pts = particleUtils.add_physx_particleset_points(
        stage, "/World/Snowfall/Flakes", Vt.Vec3fArray.FromNumpy(pos.astype(np.float32)),
        Vt.Vec3fArray.FromNumpy(vel.astype(np.float32)), Vt.FloatArray.FromNumpy(widths.astype(np.float32)),
        "/World/Snowfall/System", self_collision=False, fluid=False, particle_group=0, particle_mass=1e-5,
        density=0.0)
    bind(pts, glow("Flake", (0.92, 0.95, 1.0), 450.0, base=(0.95, 0.97, 1.0), rough=0.6)[0])


# ----------------------------------------------------------------------------- light show
def animate_lights(t, groups, tree_lights, star_inp):
    for (c, ph), (_m, inp) in groups.items():
        mode = int(t // 10) % 2
        if mode == 0:
            k = 0.5 + 0.5 * math.cos(2 * math.pi * (t * 1.1 - ph / 4))
            level = 0.1 + 0.9 * k ** 3
        else:
            level = 0.3 + 0.7 * (0.5 + 0.5 * math.sin(6.3 * t + 2.9 * ph + 1.7 * c)) ** 4
        inp.Set(float(9000.0 * level))
    for sl, c in tree_lights:
        sl.GetIntensityAttr().Set(float(6000.0 + 5000.0 * (0.5 + 0.5 * math.sin(2.0 * t + 1.3 * c))))
    star_inp.Set(float(5000.0 + 2500.0 * math.sin(1.7 * t)))


# ----------------------------------------------------------------------------- cameras
class Tour:
    """wide push-in -> follow each duck (low, ahead, footprints behind) -> footprint close-up -> rising wide."""

    def __init__(self, ducks, total):
        self.d = ducks
        self.total = total
        self.eye = self.tgt = None
        seg = (total - 10.0) / max(1, len(ducks))
        self.shots = [(0.0, "wide")] + [(5.0 + k * seg, f"duck{k}") for k in range(len(ducks))] + \
                     [(total - 5.0, "finale")]

    def pose(self, t):
        name, t0 = [(n, s) for s, n in self.shots if t >= s][-1]
        u = t - t0
        if name == "wide":
            k = min(1.0, u / 5.0)
            return (0.6, -6.8 + 1.8 * k, 1.6 - 0.35 * k), (0.0, 0.0, 0.7 - 0.2 * k), 22.0
        if name.startswith("duck"):
            duck = self.d[int(name[4:])]
            p = duck.position(t)
            hd = duck.run.heading
            fwd = np.array([math.cos(hd), math.sin(hd)])
            side = np.array([-fwd[1], fwd[0]])
            out = side if np.dot(side, p[:2] - TREE) > 0 else -side
            phase = (u / 8.0) % 1.0
            if phase < 0.5:   # ahead and outside, looking back at the duck and the tree
                e = p[:2] + fwd * 0.75 + out * 0.45
                return (e[0], e[1], 0.22), (p[0], p[1], 0.11), 24.0
            e = p[:2] - fwd * 0.6 + out * 0.55   # behind: the footprints
            return (e[0], e[1], 0.42), (p[0] + fwd[0] * 0.2, p[1] + fwd[1] * 0.2, 0.06), 24.0
        k = min(1.0, u / 5.0)
        a = -math.pi / 2 + 0.6 * k
        r = 3.2 + 2.6 * k
        return (r * math.cos(a), r * math.sin(a), 0.6 + 1.6 * k), (0.0, 0.0, 0.6 + 0.4 * k), 22.0

    def update(self, t, dt, cam):
        e, g, f = self.pose(t)
        e, g = np.array(e, float), np.array(g, float)
        cut = self.eye is None or any(abs(t - s) < dt * 0.5 for s, _ in self.shots) or \
            any(abs((t - s) % 8.0 - 4.0) < dt * 0.5 for s, n in self.shots if n.startswith("duck") and t > s)
        if cut:
            self.eye, self.tgt = e, g
        else:
            a = 1.0 - math.exp(-dt / 0.3)
            self.eye = self.eye + a * (e - self.eye)
            self.tgt = self.tgt + a * (g - self.tgt)
        cam.GetFocalLengthAttr().Set(f)
        look_at(cam, self.eye, self.tgt)


class Recorder:
    def __init__(self, cam_path, out: Path, w, h, fps):
        out.parent.mkdir(parents=True, exist_ok=True)
        self.out = out
        self.rp = rep.create.render_product(cam_path, (w, h))
        self.an = rep.AnnotatorRegistry.get_annotator("rgb")
        self.an.attach([self.rp])
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
             "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
        self.n = 0

    def grab(self):
        d = self.an.get_data()
        if d is not None and d.size:
            self.proc.stdin.write(np.ascontiguousarray(d[..., :3]).tobytes())
            self.n += 1

    def close(self):
        self.proc.stdin.close()
        self.proc.wait()
        print(f"[snow_world] wrote {self.out} ({self.n} frames)", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    global stage
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    rng = np.random.default_rng(11)
    prng = random.Random(7)

    # ducks on the three sides of a triangle around the tree, walking counter-clockwise
    runs = []
    for k, f in enumerate(ARGS.runs):
        a0 = math.radians(-150 + 120 * k)
        a1 = a0 + math.radians(120)
        v0 = np.array([TRI_R * math.cos(a0), TRI_R * math.sin(a0)])
        v1 = np.array([TRI_R * math.cos(a1), TRI_R * math.sin(a1)])
        runs.append(Run(f, v0, math.atan2(*(v1 - v0)[::-1])))
        print(f"[snow_world] duck {k}: {f.name} {runs[-1].metrics}", flush=True)
    total = ARGS.duration or max(r.duration for r in runs)
    global SNOW_TOP, TREE_BASE
    SNOW_TOP = float(runs[0].hi[2])
    TREE_BASE = SNOW_TOP - 0.02

    build_sky()
    build_landscape(prng)
    groups, tree_lights, star_inp = build_tree(prng)
    build_lanterns()
    surface = SnowSurface(runs)
    ducks = [Duck(k, r) for k, r in enumerate(runs)]
    for d in ducks:
        d.update(0.0)
    build_snowfall(ARGS.flakes, rng)
    tour_cam = camera("/World/Cameras/Tour", (0.6, -6.8, 1.6), (0, 0, 0.7), 22.0)
    camera("/World/Cameras/Wide", (0.6, -6.0, 1.5), (0.0, 0.0, 0.6), 22.0)
    tour = Tour(ducks, total)

    world = World(stage_units_in_meters=1.0, physics_dt=1.0 / 60.0, rendering_dt=1.0 / ARGS.fps)
    world.reset()
    for _ in range(10):
        simulation_app.update()
    if ARGS.save_scene:
        ARGS.save_scene.parent.mkdir(parents=True, exist_ok=True)
        stage.GetRootLayer().Export(str(ARGS.save_scene))

    def advance(t, dt):
        for d in ducks:
            d.update(t)
        surface.update(t)
        animate_lights(t, groups, tree_lights, star_inp)
        tour.update(t, dt, tour_cam)

    if ARGS.preview:
        from PIL import Image
        ARGS.preview.mkdir(parents=True, exist_ok=True)
        dt = 1.0 / ARGS.fps
        for k in range(int(ARGS.preview_time * ARGS.fps)):
            advance(k * dt, dt)
            world.step(render=False)
            world.step(render=False)
        t = ARGS.preview_time
        p0 = ducks[0].position(t)
        hd = ducks[0].run.heading
        f = np.array([math.cos(hd), math.sin(hd)])
        shots = {"wide": ((0.6, -6.0, 1.5), (0.0, 0.0, 0.6), 22.0),
                 "top": ((0.01, 0.0, 9.0), (0.0, 0.0, 0.0), 18.0),
                 "duck_front": ((p0[0] + f[0] * 0.7, p0[1] + f[1] * 0.7, 0.22), (p0[0], p0[1], 0.11), 24.0),
                 "duck_tracks": ((p0[0] - f[0] * 0.5, p0[1] - f[1] * 0.5 + 0.35, 0.45), (p0[0], p0[1], 0.05), 24.0),
                 "tree": ((2.2, -2.6, 1.2), (0.0, 0.0, 1.0), 24.0)}
        for name, (e, g, foc) in shots.items():
            cam = camera(f"/World/Cameras/Preview_{name}", e, g, foc)
            rp = rep.create.render_product(str(cam.GetPath()), (1280, 720))
            an = rep.AnnotatorRegistry.get_annotator("rgb")
            an.attach([rp])
            for _ in range(24):
                rep.orchestrator.step(rt_subframes=4, delta_time=0.0, pause_timeline=False)
            Image.fromarray(an.get_data()[..., :3]).save(ARGS.preview / f"{name}.png")
            an.detach()
            print(f"[snow_world] preview {name}", flush=True)
        simulation_app.close()
        return

    set_camera_view(eye=[0.6, -6.0, 1.5], target=[0.0, 0.0, 0.6], camera_prim_path="/OmniverseKit_Persp")
    if ARGS.record:
        cam = "/World/Cameras/Tour" if ARGS.cam == "tour" else "/World/Cameras/Wide"
        rec = Recorder(cam, ARGS.record, ARGS.width, ARGS.height, ARGS.fps)
        dt = 1.0 / ARGS.fps
        n = int(total * ARGS.fps)
        t0 = time.time()
        for k in range(n):
            advance(k * dt, dt)
            world.step(render=False)
            world.step(render=False)
            rep.orchestrator.step(rt_subframes=ARGS.subframes, delta_time=0.0, pause_timeline=False)
            rec.grab()
            if k % 60 == 0:
                print(f"[snow_world] frame {k}/{n}  {time.time() - t0:.0f}s", flush=True)
        rec.close()
        if ARGS.headless:
            simulation_app.close()
            return
    print("[snow_world] running (loops). Viewport camera menu: Tour / Wide.", flush=True)
    t, last = 0.0, time.perf_counter()
    while simulation_app.is_running():
        now = time.perf_counter()
        dt = min(0.1, now - last)
        last = now
        t = (t + dt) % total
        advance(t, dt)
        world.step(render=True)
    simulation_app.close()


if __name__ == "__main__":
    main()
