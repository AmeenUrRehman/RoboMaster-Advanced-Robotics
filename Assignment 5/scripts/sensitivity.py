#!/usr/bin/env python3
"""What the model assumes that the arena may not honour - each effect computed by feeding the filter noiseless
readings from a disturbed arena (planned layout D = 2.40, y2 = +0.60, y3 = -0.45) and comparing the pairwise
distances with the truth.  Writes tab_sens.tex (rows of a LaTeX table) and prints the same numbers."""
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rm_map import kf  # noqa: E402

D, Y2, Y3 = 2.40, 0.60, -0.45
SR, SS, SREL = 0.010, 0.010, 0.0022          # typical calibrated noise numbers (only the weights matter here)


def readings(board_deg=0.0, drift_y=0.0, heading_deg=0.0, alpha_scale=1.0, s_true=None):
    """Noiseless relative bearings for one trial.  board_deg rotates the board about Tag 1; drift_y is the sideways
    offset of the camera at halfway; heading_deg a heading error (both stops); alpha_scale: true alpha / used alpha."""
    s = D / 2 if s_true is None else s_true
    b = math.radians(board_deg)
    tags = {n: (D - y * math.sin(b), y * math.cos(b)) for n, y in ((1, 0.0), (2, Y2), (3, Y3))}
    out = []
    for where, (cx, cy) in (('start', (0.0, 0.0)), ('half', (s, drift_y))):
        beta = {}
        for n, (tx, ty) in tags.items():
            true = math.atan2(ty - cy, tx - cx) - math.radians(heading_deg)
            beta[n] = math.atan(math.tan(true) / alpha_scale)     # what a wrong alpha turns it into
        out += [(beta[2] - beta[1], 2, where), (beta[3] - beta[1], 3, where)]
    return out


def run(rd, D_r=D, s_o=D / 2, sr=SR, ss=SS):
    x, P, h = kf.run(D_r, s_o, sr, ss, SREL, rd * 25)            # a burst of 25 identical pictures at each stop
    d, _ = kf.pairwise(x, P)
    return d, x, sum(1 for i in h if not i['accepted']), len(h)


CASES = [
    ('none (check)', {}, {}),
    ('board turned $2^\\circ$ (not square to the path)', {'board_deg': 2.0}, {}),
    ('robot 2\\,cm sideways at halfway', {'drift_y': 0.02}, {}),
    ('heading $3^\\circ$ off at both stops', {'heading_deg': 3.0}, {}),
    ('$\\alpha$ 1\\,\\% too small', {'alpha_scale': 1.01}, {}),
    ('range 5\\,\\% high, robot drives half of it; $\\sigma_r=5$\\,\\%, $\\sigma_s=2$\\,\\%', {'s_true': 1.05 * D / 2},
     {'D_r': 1.05 * D, 's_o': 1.05 * D / 2, 'sr': 0.05 * 1.05 * D, 'ss': 0.02 * 1.05 * D / 2}),
    ('the same, but $\\sigma_r$ claimed 1\\,cm (over-confident)', {'s_true': 1.05 * D / 2},
     {'D_r': 1.05 * D, 's_o': 1.05 * D / 2, 'sr': 0.010, 'ss': 0.02 * 1.05 * D / 2}),
    ('odometry 2\\,\\% short', {}, {'s_o': 0.98 * D / 2}),
    ('$\\Delta x$ 1\\,cm wrong', {}, {'D_r': D + 0.01}),
]


def main(out_dir):
    rows = ''
    for name, arena, given in CASES:
        d, x, nrej, n = run(readings(**arena), **given)
        e = {p: 1000 * (d[p] - t) for p, t in (('12', abs(Y2)), ('13', abs(Y3)), ('23', abs(Y2 - Y3)))}
        rows += f'{name} & {1000 * (x[0] - D):+.1f} & {e["12"]:+.1f} & {e["13"]:+.1f} & {e["23"]:+.1f} & {nrej}/{n} \\\\\n'
        print(f'{name:60s} D {1000 * (x[0] - D):+7.1f} mm  e12 {e["12"]:+6.1f}  e13 {e["13"]:+6.1f}  e23 {e["23"]:+6.1f} mm  rejected {nrej}/{n}')
    os.makedirs(out_dir, exist_ok=True)
    open(os.path.join(out_dir, 'tab_sens.tex'), 'w').write(rows)


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'report'))
