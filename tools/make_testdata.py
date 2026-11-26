#!/usr/bin/env python3
"""Cut a clip from a video into shuffled PNG frames plus a truth.json (dev tool only).

usage: make_testdata.py INPUT OUTDIR START DURATION FPS WIDTH [SEED]
"""
import json, os, random, subprocess, sys, shutil, glob, secrets

src, out, start, dur, fps, width = sys.argv[1:7]
seed = int(sys.argv[7]) if len(sys.argv) > 7 else 0
if os.path.exists(out):
    shutil.rmtree(out)
os.makedirs(out + "/frames")
tmp = out + "/_raw"
os.makedirs(tmp)
subprocess.run(["ffmpeg", "-v", "error", "-ss", start, "-t", dur, "-i", src,
                "-vf", f"fps={fps},scale={width}:-2", f"{tmp}/%06d.png"], check=True)
raw = sorted(glob.glob(tmp + "/*.png"))
rnd = random.Random(seed)
names = set()
truth = []
for p in raw:
    while True:
        n = "%08x.png" % rnd.getrandbits(32)
        if n not in names:
            names.add(n)
            break
    os.rename(p, f"{out}/frames/{n}")
    truth.append(n)
shutil.rmtree(tmp)
json.dump(truth, open(out + "/truth.json", "w"))
print(out, len(truth), "frames")
