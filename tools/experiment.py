import json, os, sys, time, numpy as np
from PIL import Image, ImageFilter
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import solve
from score import score
root = os.path.expanduser("~/ftest")

def load_imgs(d, names):
    out = []
    for n in names:
        with Image.open(f"{d}/{n}") as im:
            out.append(im.convert("RGB").copy())
    return out

def feat(imgs, w, gray=False, grad=False):
    fs = []
    for im in imgs:
        W, H = im.size
        h = max(1, round(w * H / W))
        s = im.resize((w, h), Image.BOX)
        a = np.asarray(s, dtype=np.float32)
        if gray:
            a = a.mean(2)
        if grad:
            g = a.mean(2) if a.ndim == 3 else a
            gx = np.abs(np.diff(g, axis=1))[:-1]; gy = np.abs(np.diff(g, axis=0))[:, :-1]
            a = np.concatenate([gx.ravel(), gy.ravel()])
        fs.append(a.ravel())
    return np.stack(fs)

def dist(f, kind="l2"):
    if kind == "l2":
        return solve.distance_matrix(f)
    if kind == "l1":
        n = len(f); D = np.zeros((n, n), np.float32)
        for i in range(n):
            D[i] = np.abs(f - f[i]).sum(1)
        return D
    if kind == "l05":  # sqrt-compressed L1
        n = len(f); D = np.zeros((n, n), np.float32)
        for i in range(n):
            D[i] = np.sqrt(np.abs(f - f[i]).sum(1))
        return D

def norm(D):
    return D / np.median(D[np.triu_indices(len(D), 1)])

def run(name, D, names, truth, budget=3):
    path = solve.solve_path(D, time.time() + budget)
    pred = [names[i] for i in path]
    s = score(pred, truth); r = score(pred[::-1], truth)
    return s["adj_undirected"], max(s["tau"], r["tau"])

sets = sorted(os.listdir(root))
data = {}
for s in sets:
    d = f"{root}/{s}/frames"
    truth = json.load(open(f"{root}/{s}/truth.json"))
    names = sorted(os.listdir(d))
    data[s] = (names, truth, load_imgs(d, names))

configs = {
  "rgb64 l2":         lambda im: dist(feat(im, 64)),
  "rgb32 l2":         lambda im: dist(feat(im, 32)),
  "rgb16 l2":         lambda im: dist(feat(im, 16)),
  "rgb8 l2":          lambda im: dist(feat(im, 8)),
  "rgb32 l1":         lambda im: dist(feat(im, 32), "l1"),
  "rgb32 sqrtL1":     lambda im: dist(feat(im, 32), "l05"),
  "grad48 l2":        lambda im: dist(feat(im, 48, grad=True)),
  "ms 8+16+32 l2":    lambda im: norm(dist(feat(im, 8))) + norm(dist(feat(im, 16))) + norm(dist(feat(im, 32))),
  "ms 4+8+16+32+64":  lambda im: sum(norm(dist(feat(im, w))) for w in (4, 8, 16, 32, 64)),
}
print(f"{'config':20}" + "".join(f"{s:>16}" for s in sets) + f"{'MEAN adj/tau':>16}")
for cname, fn in configs.items():
    row, A, T = [], [], []
    for s in sets:
        names, truth, imgs = data[s]
        a, t = run(s, fn(imgs), names, truth)
        row.append(f"{a:.3f}/{t:.3f}"); A.append(a); T.append(t)
    print(f"{cname:20}" + "".join(f"{x:>16}" for x in row) + f"{np.mean(A):.3f}/{np.mean(T):.3f}".rjust(16))
