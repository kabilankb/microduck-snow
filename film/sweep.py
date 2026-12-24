#!/usr/bin/env python3
"""Walking speed of one policy on hard ground and in MPM snow of different depths -> outputs/sweep.json.

Runs scripts/snow_walk.py for every condition and seed (up to --parallel at a time; each MPM run needs ~14 GB of GPU
memory) and averages the walking speed. A condition where any run falls is reported as "falls over".
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--policy", required=True)
ap.add_argument("--seeds", type=int, default=2)
ap.add_argument("--seconds", type=float, default=8.0)
ap.add_argument("--parallel", type=int, default=3)
ap.add_argument("--iterations", type=int, default=10000)
args = ap.parse_args()

CONDITIONS = [  # label, depth [m], yield pressure [Pa] (None = hard ground)
    ("Hard ground", 0.0, None), ("1 cm fresh snow", 0.01, 2e3), ("2 cm fresh snow", 0.02, 2e3),
    ("3 cm fresh snow", 0.03, 2e3), ("3 cm packed snow", 0.03, 1e5),
]
jobs = []
for label, depth, yp in CONDITIONS:
    for seed in range(args.seeds):
        out = ROOT / "outputs" / "sweep" / f"{label.replace(' ', '_')}_{seed}.npz"
        cmd = ["uv", "run", "--extra", "video", "python", "scripts/snow_walk.py", "--policy", args.policy,
               "--seconds", str(args.seconds), "--stand-start", "1", "--speed", "0.2", "--seed", str(seed),
               "--out", str(out), "presets=backlash"]
        if yp is None:
            cmd += ["--hard"]
        else:
            cmd += ["--bed", "-0.25", "-0.3", "0", "2.0", "0.3", str(depth), "--z-offset", str(depth - 0.03),
                    "--yield-pressure", str(yp)]
        jobs.append((label, seed, cmd, out))


def run(job):
    label, seed, cmd, out = job
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log")
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env={**__import__("os").environ, "PYTHONPATH": ""})
    for line in log.read_text().splitlines():
        if "[snow_walk] metrics" in line:
            return label, json.loads(line.split("metrics", 1)[1])
    return label, None


with ThreadPoolExecutor(args.parallel) as ex:
    results = list(ex.map(run, jobs))
rows = []
for label, _d, _y in CONDITIONS:
    ms = [m for lab, m in results if lab == label and m is not None]
    fell = any(m["fell"] for m in ms)
    speed = sum(m["mean_walking_speed"] for m in ms) / len(ms) if ms else None
    rows.append({"label": label, "speed": None if fell or speed is None else round(speed, 3),
                 "note": "falls over" if fell else "", "runs": ms})
out = {"command": 0.2, "seconds": args.seconds - 1, "seeds": args.seeds, "iterations": args.iterations, "rows": rows}
(ROOT / "outputs" / "sweep.json").write_text(json.dumps(out, indent=1))
for r in rows:
    print(f"{r['label']:18s} {r['speed']} {r['note']}")
