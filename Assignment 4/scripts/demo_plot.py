#!/usr/bin/env python3
"""Plot the latest live-demo run (logs/demo/): path of the EKF and of odometry alone, bearing, uncertainty.

    python scripts/demo_plot.py            # newest demo run, opens the PNG
    python scripts/demo_plot.py 3          # demo run trial_03
"""
import csv
import glob
import math
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rm_ekf import ROOT, load_config  # noqa: E402
from rm_ekf.tape import true_pose  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze  # noqa: E402

D = os.path.join(ROOT, 'logs', 'demo')
cfg = load_config()
runs = sorted(glob.glob(os.path.join(D, 'trial_[0-9][0-9].csv')))
if not runs:
    sys.exit('no demo run yet: python run_trials.py demo')
path = os.path.join(D, f'trial_{int(sys.argv[1]):02d}.csv') if len(sys.argv) > 1 else runs[-1]
name = os.path.basename(path)[:-4]
last = list(csv.DictReader(open(path)))[-1]
r = {'trial': 'demo ' + name, 'csv': path, 'true_x': math.nan, 'true_y': math.nan}
p = os.path.join(D, 'demo_runs.csv')
if os.path.exists(p):
    for q in csv.DictReader(open(p)):
        if q['trial'] == name and q.get('xf_cm'):
            tx, ty, _ = true_pose(float(q['xf_cm']), float(q['yf_cm']), float(q['yr_cm']), cfg)
            r.update(true_x=tx, true_y=ty)
out = os.path.join(D, f'{name}_plot.png')
analyze.fig_detail(r, cfg, out)
print(f'EKF  ({float(last["px"]):.3f}, {100 * float(last["py"]):+.1f} cm)  1-sigma x {100 * math.sqrt(float(last["Pxx"])):.1f} '
      f'y {100 * math.sqrt(float(last["Pyy"])):.1f} cm')
print(f'odom ({float(last["odo_x"]):.3f}, {100 * float(last["odo_y"]):+.1f} cm)')
if not math.isnan(r['true_x']):
    print(f'tape ({r["true_x"]:.3f}, {100 * r["true_y"]:+.1f} cm)')
print('plot:', out)
subprocess.Popen(['xdg-open', out], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
