import json, os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solve, time
root = os.path.expanduser("~/ftest")
for name in sorted(os.listdir(root)):
    d = f"{root}/{name}"
    truth = json.load(open(d + "/truth.json"))
    names = sorted(os.listdir(d + "/frames"))
    idx = {n: i for i, n in enumerate(names)}
    D = solve.distance_matrix(solve.load_features(d + "/frames", names))
    pc = lambda p: sum(D[p[i], p[i+1]] for i in range(len(p)-1))
    true_cost = pc([idx[x] for x in truth])
    found = solve.solve_path(D, time.time() + 25)
    print(f"{name:12} true={true_cost:10.0f} found={pc(found):10.0f}  {'FOUND<TRUE (objective wrong)' if pc(found) < true_cost else 'TRUE<FOUND (optimizer weak)'}")
