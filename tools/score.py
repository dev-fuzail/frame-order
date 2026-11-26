"""Scoring helpers (dev only)."""
import numpy as np

def score(pred, truth):
    n = len(truth)
    assert sorted(pred) == sorted(truth), "pred must contain every frame exactly once"
    pos = {name: i for i, name in enumerate(truth)}
    p = np.array([pos[x] for x in pred])
    d = np.diff(p)
    adj_dir = float(np.mean(d == 1)) if n > 1 else 1.0
    adj_und = float(np.mean(np.abs(d) == 1)) if n > 1 else 1.0
    # Kendall tau via pair counting (n is small enough for O(n^2) in numpy)
    sign = np.sign(p[None, :] - p[:, None])
    iu = np.triu_indices(n, 1)
    tau = float(sign[iu].mean())
    return {"n": n, "adj_dir": adj_dir, "adj_undirected": adj_und, "tau": tau}
