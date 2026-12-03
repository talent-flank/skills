#!/usr/bin/env python3
"""Timeline sanity check: no card leaves the frame (margin < 6 px), and z-order swaps are listed.

  uv run --no-project --with pillow --with numpy --with opencv-python-headless python check_bounds.py DATA.json
Exit code 1 when any card leaves the frame.
"""
import sys

import numpy as np

import faces as F
import scene as S

data, cards = F.load_data(sys.argv[1])
F.configure(len(cards))
S.configure(len(cards))


def poly(p):
    f, _ = S.to_world(p, S.OUT, 0.0)
    b, _ = S.to_world(p, S.OUT, -S.THICK)
    return S.project(np.vstack([f, b]))


prev, bad, swaps = None, [], 0
for k in range(round(S.TOTAL * S.FPS)):
    t = k / S.FPS
    ps = [S.card_pose(i, t)[0] for i in range(S.N)]
    for i, p in enumerate(ps):
        q = poly(p)
        m = min(q[:, 0].min(), q[:, 1].min(), S.W - q[:, 0].max(), S.H - q[:, 1].max())
        if m < 6:
            bad.append((round(t, 2), i + 1, round(float(m), 1)))
    order = [i for _, i in sorted((p["z"], i) for i, p in enumerate(ps))]
    if prev is not None and order != prev:
        swaps += 1
    prev = order
print(f"{S.N} cards, {S.TOTAL:.2f} s; z-order swaps: {swaps}; out-of-frame frames: {len(bad)}")
for b in bad[:20]:
    print("  t=%s card %s margin %s px" % b)
sys.exit(1 if bad else 0)
