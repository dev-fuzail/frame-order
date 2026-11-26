# Notes

## Approach

Neighbouring video frames look alike, so I treat ordering as a shortest Hamiltonian path
over a frame-distance matrix:

1. Shrink each frame to 32 px wide (box filter, RGB) and use `sqrt(L1)` between the pixel vectors.
2. Build a path greedily (shortest edges first, keeping degree <= 2 and no cycles).
3. Improve it with 2-opt and Or-opt (segments of 1 to 3 frames), using a dummy node so
   the open path can be optimised as a cycle. Stops at a time budget (default 20 s).
4. Print the frame names in path order.

Python with numpy and Pillow only, no network or GPU at runtime.

## How I measured

`tools/make_all_testdata.sh` cuts clips from five real videos on my machine (talking head,
vertical gameplay, a 30 fps clip, a long 5 fps clip), shuffles the frames, and keeps the
true order. `tools/evaluate.py` scores the solver on them. Two scores: adjacent pairs that
are really neighbours (direction ignored), and Kendall tau (global order).

| config (mean over 5 clips) | adjacent pairs | tau, best direction |
|---|---|---|
| 64 px, L2 (first baseline) | 0.886 | 0.539 |
| 32 px, sqrt(L1) (current) | 0.930 | 0.620 |

Clips are small (190 to 300 frames), so this says little about long videos.

## Where it still fails

- **Direction.** The path and its reverse cost the same, and `orient()` is a placeholder
  that does nothing. Whether the output is forwards or backwards is a coin flip, and a
  reversed result scores a tau near -1. This is the biggest open problem.
- **Order of runs.** Local runs are mostly right (93% of adjacent pairs), but runs joined
  across fast motion or cuts are sometimes in the wrong order or flipped. On the
  vertical gameplay clip tau is about 0 even though 85% of adjacent pairs are right.
- **The distance, not the optimiser.** On every test clip the true order costs more
  than the path my solver finds, so a better optimiser would not help. A better
  frame distance would.
- **Large videos.** Above 1200 frames it falls back to L2 for speed. I have not tested
  videos that large, and the time limit per video is unknown.
- **Docker.** The Dockerfile has not been built yet.
