import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import solve
root = os.path.expanduser("~/ftest")
for name in sys.argv[1:] or sorted(os.listdir(root)):
    d = f"{root}/{name}"
    truth = json.load(open(d + "/truth.json"))
    pos = {n: i for i, n in enumerate(truth)}
    pred = solve.order_frames(d + "/frames")
    p = [pos[x] for x in pred]
    runs, cur = [], [p[0]]
    for a, b in zip(p, p[1:]):
        if abs(b - a) == 1 and (len(cur) == 1 or (b - a) == (cur[-1] - cur[-2])):
            cur.append(b)
        else:
            runs.append(cur); cur = [b]
    runs.append(cur)
    print(name, "runs:", len(runs))
    print("  ", " ".join(f"[{r[0]}{'>' if len(r)<2 or r[1]>r[0] else '<'}{r[-1]}]" for r in runs))
