#!/usr/bin/env python3
"""Edit the MicroDuck snow film (52.3 s, 1920x1080, 30 fps) from the rendered pieces, cut on the music's bars.

    A  title           world clip 0-3.43 s, "MicroDuck in the Snow"
    B  training        Isaac Lab play clip on flat ground, caption
    C  the snow world  world clip 3.43-30 s, captions on what is simulated where
    D  results         walking speed against snow depth (from outputs/sweep.json)
    E  end card        credits

Inputs (paths relative to the project root): outputs/world.mp4, outputs/training.mp4, outputs/sweep.json,
film/music.wav. Output: outputs/microduck_in_the_snow.mp4. Needs numpy, Pillow, ffmpeg.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FONT = ROOT / "film" / "fonts" / "geist.ttf"
MONO = ROOT / "film" / "fonts" / "geist-mono.ttf"
W, H, FPS = 1920, 1080, 30
BAR = 4 * 60.0 / 140.0
SEG = {"A": 2 * BAR, "B": 4 * BAR, "C": 30.0 - 2 * BAR, "D": 5 * BAR, "E": 4 * BAR}


def font(size, weight="Regular", mono=False):
    f = ImageFont.truetype(str(MONO if mono else FONT), size)
    try:
        f.set_variation_by_name(weight)
    except Exception:  # noqa: BLE001
        pass
    return f


def read_frames(path: Path, start: float, seconds: float, size=(W, H)):
    n = int(round(seconds * FPS))
    cmd = ["ffmpeg", "-loglevel", "error", "-ss", f"{start:.3f}", "-i", str(path), "-frames:v", str(n),
           "-vf", f"scale={size[0]}:{size[1]}:force_original_aspect_ratio=increase,crop={size[0]}:{size[1]},fps={FPS}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, size[1], size[0], 3)
    while len(frames) < n:          # hold the last frame if the clip is short
        frames = np.concatenate([frames, frames[-1:]])
    return frames[:n]


def overlay(base: Image.Image, draw_fn, alpha=1.0):
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    if alpha < 1.0:
        layer.putalpha(layer.getchannel("A").point(lambda a: int(a * alpha)))
    return Image.alpha_composite(base.convert("RGBA"), layer).convert("RGB")


def fade(t, t_in, t_out, total, d=0.4):
    return max(0.0, min(1.0, (t - t_in) / d, (t_out - t) / d)) if t_out < total + 1 else max(0.0, min(1.0, (t - t_in) / d))


def shadowed(d, xy, text, f, fill=(255, 255, 255, 255), anchor="la"):
    x, y = xy
    d.text((x + 2, y + 3), text, font=f, fill=(0, 0, 0, 150), anchor=anchor)
    d.text((x, y), text, font=f, fill=fill, anchor=anchor)


def caption(d, lines, a):
    for yy in range(H - 230, H):           # soft dark band behind the text
        d.line([(0, yy), (W, yy)], fill=(0, 0, 0, int(110 * a * (yy - (H - 230)) / 230)))
    y = H - 70 - 46 * (len(lines) - 1)
    for i, s in enumerate(lines):
        shadowed(d, (72, y + 46 * i - (6 if i == 0 else 0)), s, font(40 if i == 0 else 32, "SemiBold" if i == 0 else "Regular"),
                 fill=(255, 255, 255, int(255 * a)))


def segment_a(frames):
    out = []
    for k, fr in enumerate(frames):
        t = k / FPS
        a = min(1.0, t / 0.6)

        def draw(d, a=a):
            shadowed(d, (W // 2, H // 2 - 70), "MicroDuck in the Snow", font(112, "SemiBold"), anchor="mm",
                     fill=(255, 255, 255, int(255 * a)))
            shadowed(d, (W // 2, H // 2 + 40), "Trained on flat ground. Tested in real snow.", font(44, "Regular"),
                     anchor="mm", fill=(235, 240, 255, int(255 * a)))
        out.append(np.asarray(overlay(Image.fromarray(fr), draw)))
    return out


def segment_b(frames, iters):
    out = []
    for k, fr in enumerate(frames):
        t = k / FPS

        def draw(d, t=t):
            a = min(1.0, t / 0.4)
            caption(d, ["1  Learning to walk on flat ground",
                        f"Isaac Lab + Newton (MuJoCo-Warp), 4,096 ducks in parallel, {iters:,} PPO iterations"], a)
        out.append(np.asarray(overlay(Image.fromarray(fr), draw)))
    return out


C_CAPTIONS = [  # (start, end) in segment-C seconds
    (0.2, 6.5, ["2  Walking through real snow",
                "Newton implicit MPM: 2 cm of fresh snow, ~400k particles per duck, coupled both ways"]),
    (9.0, 15.0, ["Every footprint is simulated",
                 "the feet press the snow down to the ground; the snow pushes back"]),
    (17.0, 21.5, ["3  Falling snow",
                  "Omni PhysX GPU particles, rendered in Isaac Sim RTX"]),
]


def segment_c(frames):
    out = []
    for k, fr in enumerate(frames):
        t = k / FPS
        img = Image.fromarray(fr)
        for t0, t1, lines in C_CAPTIONS:
            if t0 <= t <= t1:
                a = max(0.0, min(1.0, (t - t0) / 0.4, (t1 - t) / 0.4))
                img = overlay(img, lambda d, lines=lines, a=a: caption(d, lines, a))
        out.append(np.asarray(img))
    return out


def card_background(frame):
    img = Image.fromarray(frame).filter(ImageFilter.GaussianBlur(14))
    return Image.blend(img, Image.new("RGB", img.size, (8, 12, 26)), 0.55)


def segment_d(bg, sweep):
    rows = sweep["rows"]
    n = int(round(SEG["D"] * FPS))
    out = []
    for k in range(n):
        t = k / FPS

        def draw(d, t=t):
            a = min(1.0, t / 0.5)
            shadowed(d, (180, 150), "Same policy, deeper snow", font(72, "SemiBold"), fill=(255, 255, 255, int(255 * a)))
            runs = f"{sweep['seeds']} runs each" if sweep['seeds'] > 1 else "one run each"
            shadowed(d, (180, 240), f"commanded {sweep['command']:.2f} m/s, {sweep['seconds']:.0f} s walks, {runs}",
                     font(34), fill=(205, 215, 240, int(255 * a)))
            vmax = max(r["speed"] for r in rows if r["speed"] is not None) * 1.15
            for i, r in enumerate(rows):
                ai = max(0.0, min(1.0, (t - 0.4 - 0.25 * i) / 0.4))
                y = 350 + i * 118
                shadowed(d, (180, y + 18), r["label"], font(40, "Medium"), fill=(255, 255, 255, int(255 * ai)))
                if r["speed"] is None:
                    shadowed(d, (760, y + 18), r["note"], font(40, "Medium"), fill=(255, 170, 150, int(255 * ai)))
                    continue
                L = int(900 * r["speed"] / vmax * ai)
                d.rounded_rectangle([760, y + 8, 760 + max(L, 8), y + 70], radius=10,
                                    fill=(int(150 + 100 * (1 - i / 5)), int(205 - 15 * i), 255, int(235 * ai)))
                shadowed(d, (780 + L, y + 18), f"{r['speed']:.2f} m/s" + (f"   {r['note']}" if r.get("note") else ""),
                         font(40, "Medium", mono=False), fill=(255, 255, 255, int(255 * ai)))
        out.append(np.asarray(overlay(bg, draw)))
    return out


def segment_e(bg):
    n = int(round(SEG["E"] * FPS))
    lines = [
        ("Merry Christmas", font(96, "SemiBold"), (255, 255, 255)),
        ("", None, None),
        ("Robot: MicroDuck by Pollen Robotics (geometry CC BY-NC-SA 4.0), Isaac Lab asset", font(34), (215, 222, 240)),
        ("Training: NVIDIA Isaac Lab 3 + Newton (MuJoCo-Warp, BAM servo model), rsl_rl PPO", font(34), (215, 222, 240)),
        ("Snow under the feet: Newton implicit MPM, coupled to the robot", font(34), (215, 222, 240)),
        ("Falling snow: NVIDIA Omni PhysX particles.  Rendering: NVIDIA Isaac Sim 5.1 RTX", font(34), (215, 222, 240)),
        ("Trees and sky: NVIDIA Vegetation library and Skies (moonlit_golf)", font(34), (215, 222, 240)),
        ("Music: Jingle Bells (J. L. Pierpont, 1857, public domain), synthesised", font(34), (215, 222, 240)),
    ]
    out = []
    for k in range(n):
        t = k / FPS

        def draw(d, t=t):
            a = min(1.0, t / 0.6) * min(1.0, (SEG["E"] - t) / 0.8)
            y = 260
            for s, f, c in lines:
                if f is None:
                    y += 40
                    continue
                shadowed(d, (W // 2, y), s, f, anchor="mm", fill=(*c, int(255 * a)))
                y += f.size + 30
        out.append(np.asarray(overlay(bg, draw)))
    return out


def main():
    sweep = json.loads((OUT / "sweep.json").read_text())
    iters = int(sys.argv[1]) if len(sys.argv) > 1 else sweep.get("iterations", 10000)
    world = OUT / "world.mp4"
    parts = []
    parts += segment_a(read_frames(world, 0.0, SEG["A"]))
    parts += segment_b(read_frames(OUT / "training.mp4", 0.0, SEG["B"]), iters)
    wc = read_frames(world, SEG["A"], SEG["C"])
    parts += segment_c(wc)
    bg = card_background(wc[-1])
    parts += segment_d(bg, sweep)
    parts += segment_e(bg)
    total = len(parts) / FPS
    print(f"[film] {len(parts)} frames, {total:.2f} s", flush=True)
    out = OUT / "microduck_in_the_snow.mp4"
    proc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-i", str(ROOT / "film" / "music.wav"), "-map", "0:v", "-map", "1:a", "-c:v", "libx264",
         "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
         "-af", f"afade=t=out:st={total - 1.5:.2f}:d=1.5", "-shortest", "-movflags", "+faststart", str(out)],
        stdin=subprocess.PIPE)
    for fr in parts:
        proc.stdin.write(np.ascontiguousarray(fr).tobytes())
    proc.stdin.close()
    proc.wait()
    print(f"[film] wrote {out}", flush=True)


if __name__ == "__main__":
    main()
