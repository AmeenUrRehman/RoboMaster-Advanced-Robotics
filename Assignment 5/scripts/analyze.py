#!/usr/bin/env python3
"""All trials -> estimates (K1-K29), errors against the tape, figures and results.tex for the report.

  python scripts/analyze.py --base . --out report --figs figures
"""
import argparse
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Ellipse  # noqa: E402

from rm_map import kf  # noqa: E402
from rm_map.analysis import estimate, relative_bearing_stats  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'font.serif': ['cmr10', 'DejaVu Serif'], 'mathtext.fontset': 'cm',
                     'axes.formatter.use_mathtext': True, 'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.3,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})
PAIRS = ('12', '13', '23')
C = {'12': '#1f77b4', '13': '#d62728', '23': '#2ca02c'}


def load(p, d=None):
    return json.load(open(p)) if os.path.exists(p) else d


def macro(name, value):
    return f'\\newcommand{{\\{name}}}{{{value}}}\n'


def num2word(n):
    return ''.join('ABCDEFGHIJ'[int(c)] for c in str(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=ROOT)
    ap.add_argument('--out', default=os.path.join(ROOT, 'report'))
    ap.add_argument('--figs', default=os.path.join(ROOT, 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.figs, exist_ok=True)
    cfg = load(os.path.join(ROOT, 'config', 'experiment.json'))
    geom = load(os.path.join(a.base, 'config', 'geometry.json')) or load(os.path.join(ROOT, 'config', 'geometry.json'))
    noise = load(os.path.join(a.base, 'config', 'noise.json'), {})
    tape = load(os.path.join(a.base, 'logs', 'tape.json'), {})
    calib = os.path.join(a.base, 'logs', 'calib')
    alpha = load(os.path.join(calib, 'alpha.json'), {})
    trials = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(a.base, 'logs', 'trials', 'trial*.json')))]
    trials = [t for t in trials if len(t.get('half_frames', [])) >= 10 and not t.get('invalid')]
    sim = any(t.get('sim') for t in trials)
    M = ''
    M += macro('IsSim', 'SIMULATED DATA - TEST RUN ONLY' if sim else '')
    M += macro('NTrials', len(trials))
    M += macro('AlphaPx', f'{trials[0]["alpha_px"] if trials else cfg["alpha_px"]:.1f}')
    M += macro('UzeroPx', f'{trials[0]["u0_px"] if trials else cfg["u0_px"]:.1f}')
    M += macro('AlphaSource', 'measured by turning the robot in front of Tag~1 (Section~\\ref{sec:alpha})' if alpha.get('use')
               else 'the Phase~4 720p intrinsic matrix')
    M += macro('AlphaFit', f'{alpha["alpha_px"]:.1f}' if alpha else '--')
    M += macro('AlphaRms', f'{alpha["rms_px"]:.2f}' if alpha else '--')
    M += macro('GeoDx', f'{100 * geom["tof_ahead_of_camera_m"]:.1f}')
    M += macro('GeoH', f'{100 * geom["tof_height_m"]:.1f}')
    M += macro('GeoFloor', f'{5.7 * geom["tof_height_m"]:.2f}')
    M += macro('GeoCam', f'{100 * geom["camera_ahead_of_centre_m"]:.1f}')
    M += macro('BurstN', cfg['burst_frames'])
    M += macro('TofN', cfg['tof_readings'])
    M += macro('Vmax', f'{cfg["v_max_mps"]:.2f}')
    M += macro('YawGain', f'{cfg["yaw_hold_dps_per_deg"]:.1f}')

    # ---------------------------------------------------------------- noise numbers (N1-N8)
    bn = load(os.path.join(calib, 'bearing_noise.json'), {})
    rn = load(os.path.join(calib, 'range_noise.json'), {})
    tn = load(os.path.join(calib, 'travel_noise.json'), {})
    srel = noise.get('sigma_rel_rad', float('nan'))
    M += macro('SigRel', f'{srel:.6f}')
    M += macro('SigRelDeg', f'{math.degrees(srel):.4f}')
    M += macro('SigRelTwo', f'{noise.get("sigma_rel_tag2_rad", float("nan")):.6f}')
    M += macro('SigRelThree', f'{noise.get("sigma_rel_tag3_rad", float("nan")):.6f}')
    M += macro('SigRelFloor', f'{noise.get("sigma_rel_floor_rad", float("nan")):.6f}')
    M += macro('RVal', f'{srel ** 2:.3e}'.replace('e-0', '\\times10^{-').replace('e-', '\\times10^{-') + '}')
    M += macro('NBearFrames', noise.get('n_bearing_frames', 0))
    M += macro('SigR', f'{1000 * noise.get("sigma_r_m", float("nan")):.1f}')
    M += macro('RangeBias', f'{1000 * noise.get("range_bias_m", float("nan")):+.1f}')
    M += macro('RangeResid', f'{1000 * noise.get("range_resid_max_m", float("nan")):.1f}')
    M += macro('SigS', f'{1000 * noise.get("sigma_s_m", float("nan")):.1f}')
    M += macro('TravelSrc', {'sdk': 'the DJI chassis position (SDK)', 'wheel': 'our wheel-encoder integration'}.get(noise.get('travel_source'), '--'))
    rms = noise.get('travel_rms_m', {})
    M += macro('TravelRmsSdk', f'{1000 * rms.get("sdk", float("nan")):.1f}')
    M += macro('TravelRmsWheel', f'{1000 * rms.get("wheel", float("nan")):.1f}')
    rows = ''
    for r in rn.get('rows', []):
        rows += (f'{100 * r["tape_m"]:.1f} & {100 * r["mean_m"]:.2f} & {1000 * r["sd_m"]:.1f} & '
                 f'{1000 * (r["mean_m"] - r["tape_m"]):+.1f} & {100 * (r["mean_m"] - r["tape_m"]) / r["tape_m"]:+.2f} \\\\\n')
    open(os.path.join(a.out, 'tab_range.tex'), 'w').write(rows)
    rows = ''
    for k, r in enumerate(tn.get('rows', [])):
        rows += (f'{k + 1} & {100 * r["tape_m"]:.1f} & {100 * r["s_sdk"]:.1f} & {1000 * (r["s_sdk"] - r["tape_m"]):+.1f} & '
                 f'{100 * r["s_wheel"]:.1f} & {1000 * (r["s_wheel"] - r["tape_m"]):+.1f} & {r["dyaw_deg"]:+.2f} \\\\\n')
    open(os.path.join(a.out, 'tab_travel.tex'), 'w').write(rows)

    if bn.get('frames'):
        fr = bn['frames']
        z2 = np.degrees([f['b2'] - f['b1'] for f in fr])
        z3 = np.degrees([f['b3'] - f['b1'] for f in fr])
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
        for z, lab, col in ((z2, '$z_2=\\beta_2-\\beta_1$', C['12']), (z3, '$z_3=\\beta_3-\\beta_1$', C['13'])):
            ax[0].plot(z - z.mean(), '.', ms=2.5, color=col, label=lab)
            ax[1].hist(z - z.mean(), bins=25, color=col, alpha=0.55, label=lab)
        ax[0].set_xlabel('picture'); ax[0].set_ylabel('deviation from the mean (deg)'); ax[0].legend(fontsize=8)
        ax[1].set_xlabel('deviation from the mean (deg)'); ax[1].set_ylabel('pictures'); ax[1].legend(fontsize=8)
        fig.suptitle(f'N3: {len(fr)} pictures with the robot parked at halfway', fontsize=10)
        fig.savefig(os.path.join(a.figs, 'fig_noise_bearing.png')); plt.close(fig)
    if rn.get('rows'):
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        for r in rn['rows']:
            ax.plot(np.full(len(r['readings']), 100 * r['tape_m']), 1000 * (np.array(r['readings']) - r['tape_m']), '.', ms=3, color='0.6')
            ax.plot(100 * r['tape_m'], 1000 * (r['mean_m'] - r['tape_m']), 'o', color=C['13'])
        ax.axhline(1000 * noise.get('range_bias_m', 0), ls='--', color='k', lw=0.8, label='constant bias removed')
        ax.set_xlabel('taped sensor-to-board distance (cm)'); ax.set_ylabel('reading $-$ tape (mm)'); ax.legend(fontsize=8)
        fig.savefig(os.path.join(a.figs, 'fig_range.png')); plt.close(fig)

    # ---------------------------------------------------------------- trials
    res = []
    for t in trials:
        est, x, P, hist = estimate(t, geom, noise, cfg)
        est.update(trial=t['trial'], P=P, hist=hist, drive=t['drive'], tape_travel=t.get('tape_travel_m'),
                   beta1=t['beta1_start_deg'], tof_sd=float(np.std(t['tof_m'])))
        for p in PAIRS:
            if f'd{p}_m' in tape:
                est[f'e{p}'] = est[f'd{p}'] - tape[f'd{p}_m']
        res.append(est)
    rows = ''
    for e in res:
        tt = e['tape_travel']
        rows += (f'{e["trial"]} & {100 * e["r_mean"]:.1f} & {100 * e["D_r"]:.1f} & {100 * e["s_o"]:.1f} & '
                 f'{(f"{100 * tt:.1f}" if tt else "--")} & {100 * e["D"]:.1f}$\\pm${100 * e["sD"]:.1f} & {100 * e["s"]:.1f} & '
                 f'{100 * e["y2"]:+.1f} & {100 * e["y3"]:+.1f} & {e["mean_d2"]:.2f} & {e["n_rej"]}/{e["n_read"]} \\\\\n')
    open(os.path.join(a.out, 'tab_trials.tex'), 'w').write(rows)
    rows = ''
    for e in res:
        cells = []
        for p in PAIRS:
            cells.append(f'{100 * e[f"d{p}"]:.1f}$\\pm${100 * e[f"sd{p}"]:.1f}')
            cells.append(f'{100 * tape[f"d{p}_m"]:.1f}' if f'd{p}_m' in tape else '--')
            cells.append(f'{1000 * e[f"e{p}"]:+.0f}' if f'e{p}' in e else '--')
        rows += f'{e["trial"]} & ' + ' & '.join(cells) + ' \\\\\n'
    open(os.path.join(a.out, 'tab_pairs.tex'), 'w').write(rows)
    rows = ''
    for p in PAIRS:
        ee = np.array([e[f'e{p}'] for e in res if f'e{p}' in e])
        if len(ee):
            same = 'yes' if (np.all(ee > 0) or np.all(ee < 0)) else 'no'
            rows += (f'$d_{{{p[0]}{p[1]}}}$ & {1000 * np.mean(np.abs(ee)):.1f} & {1000 * ee.min():+.1f} to {1000 * ee.max():+.1f} & '
                     f'{1000 * ee.mean():+.1f} & {same} & {1000 * np.mean([e[f"sd{p}"] for e in res]):.1f} \\\\\n')
            M += macro(f'MAE{num2word(int(p))}', f'{1000 * np.mean(np.abs(ee)):.1f}')
            M += macro(f'ME{num2word(int(p))}', f'{1000 * ee.mean():+.1f}')
            M += macro(f'SameSign{num2word(int(p))}', same)
    open(os.path.join(a.out, 'tab_summary.tex'), 'w').write(rows)
    if res:
        M += macro('MeanDtwo', f'{np.mean([e["mean_d2"] for e in res]):.2f}')
        M += macro('NRej', sum(e['n_rej'] for e in res))
        M += macro('NRead', sum(e['n_read'] for e in res))
        M += macro('MeanDD', f'{1000 * np.mean([e["dD"] for e in res]):+.1f}')
        M += macro('MeanDS', f'{1000 * np.mean([e["ds"] for e in res]):+.1f}')
        M += macro('MeanSD', f'{1000 * np.mean([e["sD"] for e in res]):.1f}')
        M += macro('MeanDyaw', f'{np.mean([abs(e["drive"]["dyaw_deg"]) for e in res]):.2f}')
        M += macro('MeanYdrift', f'{1000 * np.nanmean([abs(e["drive"]["y_sdk"]) for e in res]):.1f}')
        M += macro('POK', 'held' if all(e['P_ok'] for e in res) else 'FAILED')
        if 'D_m' in tape:
            M += macro('TapeD', f'{100 * tape["D_m"]:.1f}')
            M += macro('MeanErrD', f'{1000 * np.mean([e["D"] - tape["D_m"] for e in res]):+.1f}')
            M += macro('MeanErrDr', f'{1000 * np.mean([e["D_r"] - tape["D_m"] for e in res]):+.1f}')
        tt = [e['s'] - e['tape_travel'] for e in res if e.get('tape_travel')]
        to = [e['s_o'] - e['tape_travel'] for e in res if e.get('tape_travel')]
        M += macro('MeanErrS', f'{1000 * np.mean(tt):+.1f}' if tt else '--')
        M += macro('MeanErrSo', f'{1000 * np.mean(to):+.1f}' if to else '--')
        rows = ''
        for e in res:
            tt_ = e.get('tape_travel')
            rows += (f'{e["trial"]} & {100 * e["D_r"]:.1f} & {100 * e["D"]:.1f} & {1000 * e["dD"]:+.1f} & '
                     f'{100 * e["s_o"]:.1f} & {100 * e["s"]:.1f} & {1000 * e["ds"]:+.1f} & ' +
                     (f'{1000 * (e["s"] - tt_):+.1f}' if tt_ else '--') + ' \\\\\n')
        open(os.path.join(a.out, 'tab_k27.tex'), 'w').write(rows)

        # ------ fig: map with 95 % ellipses (K29)
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        for e in res:
            for i, col in ((2, C['12']), (3, C['13'])):
                w, h, ang = kf.ellipse_95(e['P'], i)
                ax.add_patch(Ellipse((100 * e['D'], 100 * e[f'y{i}']), 200 * w, 200 * h, angle=math.degrees(ang),
                                     fill=False, color=col, lw=0.8, alpha=0.8))
                ax.plot(100 * e['D'], 100 * e[f'y{i}'], '.', color=col, ms=5)
            ax.plot(100 * e['D'], 0, '.', color='k', ms=5)
        if 'D_m' in tape:
            ax.plot([100 * tape['D_m']] * 3, [0, 100 * tape['d12_m'], -100 * tape['d13_m']], 'kx', ms=9, mew=1.6,
                    label='tape (sign from the layout)')
        ax.set_xlabel('$x$ (cm): along the path, from the camera at the start')
        ax.set_ylabel('$y$ (cm): along the tag line, left $+$')
        ax.set_title('Estimated tags of every trial, with their 95 % ellipses (K29)', fontsize=10)
        ax.text(0.02, 0.97, 'Tag 2 (blue), Tag 3 (red), Tag 1 (black, $y=0$)', transform=ax.transAxes, va='top', fontsize=8)
        ax.legend(fontsize=8, loc='center left')
        ax.set_aspect('equal', adjustable='datalim')
        fig.savefig(os.path.join(a.figs, 'fig_map.png')); plt.close(fig)

        # ------ fig: errors per trial with 1-sigma bars
        if 'd12_m' in tape:
            fig, ax = plt.subplots(figsize=(6.2, 3.0))
            for k, p in enumerate(PAIRS):
                xs = np.array([e['trial'] for e in res]) + (k - 1) * 0.18
                ax.errorbar(xs, [1000 * e[f'e{p}'] for e in res], yerr=[1000 * e[f'sd{p}'] for e in res], fmt='o', ms=4,
                            capsize=3, color=C[p], label=f'$d_{{{p}}}$')
            ax.axhline(0, color='k', lw=0.8)
            ax.set_xlabel('trial'); ax.set_ylabel('estimate $-$ tape (mm)'); ax.legend(fontsize=8, ncol=3)
            ax.set_title('Pairwise-distance errors with the filter\'s $\\pm1\\sigma$ (K26)', fontsize=10)
            fig.savefig(os.path.join(a.figs, 'fig_errors.png')); plt.close(fig)

        # ------ fig: convergence of trial 1
        e = res[0]
        H = e['hist']
        xs = np.array([h['x'] for h in H]); sd = np.array([h['sd'] for h in H])
        fig, ax = plt.subplots(2, 2, figsize=(9, 4.6), sharex=True)
        for k, (name, unit) in enumerate((('$D$', 'm'), ('$s$', 'm'), ('$y_2$', 'm'), ('$y_3$', 'm'))):
            a_ = ax.flat[k]
            a_.plot(xs[:, k], color='k', lw=1)
            a_.fill_between(range(len(xs)), xs[:, k] - sd[:, k], xs[:, k] + sd[:, k], color='0.8')
            a_.set_ylabel(f'{name} ({unit})')
            n_start = 2 * e['n_start']
            a_.axvline(n_start - 0.5, color=C['13'], lw=0.8, ls='--')
        ax[1, 0].set_xlabel('reading'); ax[1, 1].set_xlabel('reading')
        fig.suptitle(f'Trial {e["trial"]}: the state after every reading, $\\pm1\\sigma$ (grey). Dashed: start $\\to$ halfway readings',
                     fontsize=10)
        fig.savefig(os.path.join(a.figs, 'fig_converge.png')); plt.close(fig)

        # ------ fig: d2 of the accepted readings
        d2 = np.concatenate([[h['d2'] for h in e['hist'] if h['accepted']] for e in res])
        fig, ax = plt.subplots(figsize=(4.6, 3.0))
        ax.hist(d2, bins=np.linspace(0, 4, 33), density=True, color='0.6', label='accepted readings')
        xx = np.linspace(0.02, 4, 200)
        ax.plot(xx, np.exp(-xx / 2) / np.sqrt(2 * np.pi * xx), 'k', lw=1, label='$\\chi^2_1$')
        ax.set_xlabel('$d^2=e^2/S$'); ax.set_ylabel('density'); ax.legend(fontsize=8)
        ax.set_title(f'K28: mean $d^2$ = {np.mean(d2):.2f}', fontsize=10)
        fig.savefig(os.path.join(a.figs, 'fig_d2.png')); plt.close(fig)

        # ------ fig: drive profiles
        fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
        for e in res:
            tr = e['drive']['track']
            ax[0].plot([r['t'] for r in tr], [r['s_sdk'] for r in tr], lw=1, label=f'trial {e["trial"]}')
            ax[1].plot([r['t'] for r in tr], [r['yaw_deg'] - e['drive']['yaw0_deg'] for r in tr], lw=1)
        ax[0].set_xlabel('time (s)'); ax[0].set_ylabel('odometry travel (m)'); ax[0].legend(fontsize=7)
        ax[1].set_xlabel('time (s)'); ax[1].set_ylabel('IMU heading change (deg)')
        fig.savefig(os.path.join(a.figs, 'fig_drive.png')); plt.close(fig)
    if tape:
        for p in PAIRS:
            M += macro(f'Tape{num2word(int(p))}', f'{100 * tape[f"d{p}_m"]:.1f}')
    open(os.path.join(a.out, 'results.tex'), 'w').write(M)
    M2 = macro('FigDir', os.path.relpath(a.figs, a.out).replace('\\', '/'))
    open(os.path.join(a.out, 'paths.tex'), 'w').write(M2)
    for e in res:
        print(f'trial {e["trial"]}: D {e["D"]:.4f} (D_r {e["D_r"]:.4f})  s {e["s"]:.4f} (s_o {e["s_o"]:.4f})  '
              f'd12 {100 * e["d12"]:.1f}  d13 {100 * e["d13"]:.1f}  d23 {100 * e["d23"]:.1f} cm  '
              + '  '.join(f'e{p} {1000 * e[f"e{p}"]:+.1f}' for p in PAIRS if f'e{p}' in e) + f'  mean d2 {e["mean_d2"]:.2f}')


if __name__ == '__main__':
    main()
