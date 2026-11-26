#!/usr/bin/env python3
"""Run the solver on every dataset in a directory of {frames/, truth.json} and print scores."""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import solve
from score import score

root = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/ftest")
print(f"{'set':14}{'n':>5}{'adj_dir':>9}{'adj_und':>9}{'tau':>8}{'tau_best':>9}{'secs':>7}")
tot = []
for name in sorted(os.listdir(root)):
    d = os.path.join(root, name)
    if not os.path.exists(d + "/truth.json"):
        continue
    truth = json.load(open(d + "/truth.json"))
    t = time.time()
    pred = solve.order_frames(d + "/frames")
    dt = time.time() - t
    s = score(pred, truth)
    s_rev = score(pred[::-1], truth)
    tau_best = max(s["tau"], s_rev["tau"])
    tot.append((s["adj_undirected"], tau_best))
    print(f"{name:14}{s['n']:5}{s['adj_dir']:9.3f}{s['adj_undirected']:9.3f}{s['tau']:8.3f}{tau_best:9.3f}{dt:7.1f}")
if tot:
    print(f"{'MEAN':14}{'':5}{'':9}{sum(a for a,_ in tot)/len(tot):9.3f}{'':8}{sum(b for _,b in tot)/len(tot):9.3f}")
