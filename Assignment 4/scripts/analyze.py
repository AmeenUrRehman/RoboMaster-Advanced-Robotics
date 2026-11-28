#!/usr/bin/env python3
"""Phase 4 analysis: trial table, statistics, trajectories, sigma consistency and the optional
no-covariance-propagation study, all from logs/trials.csv and logs/trials/trial_NN.csv (real robot data).

    python scripts/analyze.py              # real logs -> report/*.tex + figures/*.png
    python scripts/analyze.py --sim        # pipeline test on sim_out/ -> sim_out/report_test/ (never report/)
"""
import argparse
import csv
import glob
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rm_ekf import ROOT, load_config  # noqa: E402
from rm_ekf.replay import load_events, replay  # noqa: E402

C_EKF, C_ODO, C_TRUE, C_TAG = '#2A78D6', '#EB6834', '#1A1A1A', '#1BAF7A'
plt.rcParams.update({'font.size': 9, 'axes.grid': True, 'grid.alpha': 0.3, 'figure.dpi': 150,
                     'savefig.bbox': 'tight', 'legend.fontsize': 8})


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def load_real():
    p = os.path.join(ROOT, 'logs', 'trials.csv')
    if not os.path.exists(p):
        return []
    out = []
    for r in csv.DictReader(open(p)):
        if r.get('err_ekf') in (None, ''):
            continue
        r = dict(r)
        r['csv'] = os.path.join(ROOT, 'logs', 'trials', r['trial'] + '.csv')
        out.append(r)
    return out


def load_sim():
    out = []
    for p in sorted(glob.glob(os.path.join(ROOT, 'sim_out', 'sim_[0-9][0-9].csv'))):
        rows = list(csv.DictReader(open(p)))
        z = rows[-1]
        tx, ty = float(z['true_x']), float(z['true_y'])
        r = {'trial': os.path.basename(p)[:-4], 'csv': p, 'ekf_x': z['px'], 'ekf_y': z['py'],
             'ekf_th_deg': math.degrees(float(z['th'])), 'sigma_x': math.sqrt(float(z['Pxx'])),
             'sigma_y': math.sqrt(float(z['Pyy'])), 'odo_x': z['odo_x'], 'odo_y': z['odo_y'],
             'true_x': tx, 'true_y': ty, 'true_th_deg': math.degrees(float(z['true_th'])),
             'n_bearing': sum(1 for q in rows if q['accepted'] == '1'), 'n_reject': sum(1 for q in rows if q['accepted'] == '0'),
             'mean_nis': np.nanmean([fnum(q['nis']) for q in rows if q['phase'] != 'WAIT']),
             'detect_rate_moving': np.mean([int(q['detected']) for q in rows if q['phase'] in ('DRIVE', 'BRAKE')]),
             'xf_cm': '', 'yf_cm': '', 'yr_cm': ''}
        for k in ('ekf', 'odo'):
            ex, ey = float(r[f'{k}_x']) - tx, float(r[f'{k}_y']) - ty
            r.update({f'err_{k}_x': ex, f'err_{k}_y': ey, f'err_{k}': math.hypot(ex, ey)})
        out.append(r)
    return out


def arr(rows, k):
    return np.array([fnum(r[k]) for r in rows])


def series(path):
    rows = list(csv.DictReader(open(path)))
    cols = {k: np.array([fnum(r[k]) for r in rows]) for k in rows[0] if k != 'phase'}
    cols['phase'] = np.array([r['phase'] for r in rows])
    return cols


# ------------------------------------------------------------------------------------------------- figures
def fig_trajectories(rows, cfg, out):
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, r in enumerate(rows):
        s = series(r['csv'])
        ax.plot(s['odo_x'], 100 * s['odo_y'], color=C_ODO, lw=0.9, alpha=0.8, label='odometry only' if i == 0 else None)
        ax.plot(s['px'], 100 * s['py'], color=C_EKF, lw=0.9, alpha=0.9, label='EKF' if i == 0 else None)
        ax.plot(fnum(r['true_x']), 100 * fnum(r['true_y']), 'x', color=C_TRUE, ms=6, mew=1.4,
                label='tape-measured end' if i == 0 else None)
    ax.set_xlabel('x along the path [m]')
    ax.set_ylabel('y, left of the path [cm]')
    ax.set_title(f'Estimated trajectories, {len(rows)} trials (tag at x = {cfg["tag_x_m"]:.2f} m, '
                 f'y = {100 * cfg["tag_y_m"]:+.0f} cm, beyond the right edge of the plot)')
    ax.legend(loc='best')
    fig.savefig(out)
    plt.close(fig)


def fig_ends(rows, out):
    """End region: tape point, EKF point with its 1-sigma and 2-sigma boxes, odometry point."""
    n = len(rows)
    ncol = min(5, n)
    nrow = int(math.ceil(n / ncol))
    fig, axs = plt.subplots(nrow, ncol, figsize=(1.55 * ncol + 0.4, 1.65 * nrow + 0.3), squeeze=False)
    for ax in axs.flat:
        ax.set_visible(False)
    for ax, r in zip(axs.flat, rows):
        ax.set_visible(True)
        tx, ty = fnum(r['true_x']), fnum(r['true_y'])
        ex, ey = 100 * (fnum(r['ekf_x']) - tx), 100 * (fnum(r['ekf_y']) - ty)
        ox, oy = 100 * (fnum(r['odo_x']) - tx), 100 * (fnum(r['odo_y']) - ty)
        sx, sy = 100 * fnum(r['sigma_x']), 100 * fnum(r['sigma_y'])
        for k, a in ((2, 0.12), (1, 0.25)):
            ax.add_patch(plt.Rectangle((ex - k * sx, ey - k * sy), 2 * k * sx, 2 * k * sy, color=C_EKF, alpha=a, lw=0))
        ax.plot(0, 0, 'x', color=C_TRUE, ms=7, mew=1.5)
        ax.plot(ex, ey, 'o', color=C_EKF, ms=4)
        ax.plot(ox, oy, 's', color=C_ODO, ms=4)
        lim = max(3.0, 1.15 * max(abs(ex) + 2 * sx, abs(ey) + 2 * sy, abs(ox), abs(oy)))
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect('equal')
        ax.set_title(r['trial'].replace('_', ' '), fontsize=8)
        ax.tick_params(labelsize=6)
    fig.suptitle('Final position relative to the tape measurement [cm] (x right, y up): '
                 'EKF (blue dot, 1-sigma and 2-sigma boxes), odometry only (orange square)', fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_sigma(rows, out):
    idx = np.arange(1, len(rows) + 1)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for ax, k in zip(axs, ('x', 'y')):
        e = 100 * arr(rows, f'err_ekf_{k}')
        s = 100 * arr(rows, f'sigma_{k}')
        ax.fill_between(idx, -2 * s, 2 * s, color=C_EKF, alpha=0.12, step='mid', label='$\\pm2\\sigma$')
        ax.fill_between(idx, -s, s, color=C_EKF, alpha=0.25, step='mid', label='$\\pm1\\sigma$')
        ax.plot(idx, e, 'o', color=C_EKF, ms=4, label='EKF error')
        ax.plot(idx, 100 * arr(rows, f'err_odo_{k}'), 's', color=C_ODO, ms=3.5, label='odometry error')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xlabel('trial')
        ax.set_ylabel(f'{k} error [cm]')
        ax.set_xticks(idx)
        ax.set_title(f'{k}: error against the EKF 1-sigma from $\\sqrt{{P_{{{k}{k}}}}}$')
    axs[0].legend(loc='best', ncol=2)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def fig_detail(r, cfg, out):
    s = series(r['csv'])
    t = s['t']
    mv = np.isin(s['phase'], ['DRIVE', 'BRAKE'])
    t0 = t[mv][0] if mv.any() else 0
    tt = t - t0
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex=True)
    a = axs[0, 0]
    a.plot(tt, s['px'], color=C_EKF, label='EKF $x$')
    a.plot(tt, s['odo_x'], color=C_ODO, ls='--', label='odometry $x$')
    a.axhline(fnum(r['true_x']), color=C_TRUE, lw=0.8, ls=':', label='tape (end)')
    a.set_ylabel('x [m]')
    a.legend()
    a = axs[0, 1]
    sy = np.sqrt(s['Pyy'])
    a.fill_between(tt, 100 * (s['py'] - sy), 100 * (s['py'] + sy), color=C_EKF, alpha=0.2, label='EKF $\\pm1\\sigma$')
    a.plot(tt, 100 * s['py'], color=C_EKF, label='EKF $y$')
    a.plot(tt, 100 * s['odo_y'], color=C_ODO, ls='--', label='odometry $y$')
    a.axhline(100 * fnum(r['true_y']), color=C_TRUE, lw=0.8, ls=':', label='tape (end)')
    a.set_ylabel('y [cm]')
    a.legend()
    a = axs[1, 0]
    d = s['detected'] == 1
    a.plot(tt[d], np.degrees(s['z_bearing'][d]), '.', ms=2, color=C_TAG, label='measured bearing $z$')
    a.plot(tt[d], np.degrees(s['zhat'][d]), color=C_EKF, lw=0.8, label='predicted $h(\\bar\\mu)$')
    a.set_ylabel('bearing [deg]')
    a.set_xlabel('time from start of motion [s]')
    a.legend()
    a = axs[1, 1]
    a.plot(tt, 100 * np.sqrt(s['Pxx']), color=C_EKF, label='$\\sigma_x$')
    a.plot(tt, 100 * sy, color=C_EKF, ls='--', label='$\\sigma_y$')
    a.plot(tt, np.degrees(np.sqrt(s['Ptt'])), color='#7A4FBF', ls=':', label='$\\sigma_\\theta$ [deg]')
    a.set_ylabel('1-sigma [cm] / [deg]')
    a.set_xlabel('time from start of motion [s]')
    a.legend()
    fig.suptitle(f'{r["trial"].replace("_", " ")}: estimate, bearing and uncertainty over time', fontsize=9)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def optional_study(r, cfg, out_fig, out_fig2):
    ev = load_events(r['csv'])
    full_ekf, full = replay(ev, cfg, propagate=True)
    nop_ekf, nop = replay(ev, cfg, propagate=False)
    online = series(r['csv'])
    dx = max(abs(online['px'][-1] - full_ekf.x[0]), abs(online['py'][-1] - full_ekf.x[1]))
    res = {'trial': r['trial'], 'replay_diff_m': dx}
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for comp, ax, name in ((0, axs[0], 'K_{x}'), (1, axs[1], 'K_{y}')):
        for h, col, lab in ((full, C_EKF, 'complete EKF'), (nop, C_ODO, 'no covariance propagation')):
            g = [(q['reading'], q['K'][comp]) for q in h if q['reading']]
            if g:
                n, k = zip(*g)
                ax.plot(n, np.array(k), color=col, lw=1.0, label=lab)
        ax.set_xlabel('bearing reading number')
        ax.set_ylabel(f'${name}$ [m/rad]')
        ax.set_title(f'gain from the bearing innovation into ${"x" if comp == 0 else "y"}$')
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out_fig)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7.2, 2.4))
    for h, col, lab in ((full, C_EKF, 'complete EKF'), (nop, C_ODO, 'no covariance propagation')):
        ax.plot([q['t'] for q in h], [100 * math.sqrt(q['Pdiag'][1]) for q in h], color=col, label=f'$\\sigma_y$, {lab}')
        ax.plot([q['t'] for q in h], [100 * math.sqrt(q['Pdiag'][0]) for q in h], color=col, ls='--',
                label=f'$\\sigma_x$, {lab}')
    ax.set_xlabel('time [s]')
    ax.set_ylabel('1-sigma [cm]')
    ax.set_yscale('log')
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(out_fig2)
    plt.close(fig)
    tx, ty = fnum(r['true_x']), fnum(r['true_y'])
    for tag, e, h in (('full', full_ekf, full), ('nop', nop_ekf, nop)):
        ks = [q['K'] for q in h if q['reading']]
        res[f'{tag}_ex'], res[f'{tag}_ey'] = e.x[0] - tx, e.x[1] - ty
        res[f'{tag}_sx'], res[f'{tag}_sy'] = math.sqrt(e.P[0, 0]), math.sqrt(e.P[1, 1])
        res[f'{tag}_n'] = len(ks)
        res[f'{tag}_k1'] = ks[0][0] if ks else math.nan
        res[f'{tag}_klast'] = ks[-1][0] if ks else math.nan
        res[f'{tag}_ky1'] = ks[0][1] if ks else math.nan
        res[f'{tag}_kylast'] = ks[-1][1] if ks else math.nan
    return res


# ------------------------------------------------------------------------------------------------- tables
def tex_trials(rows, path):
    L = [r'\begin{tabular}{@{}l rr rr rr rrr rrr rr@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{Odometry only} & \multicolumn{2}{c}{EKF} & \multicolumn{2}{c}{Tape (true)} & '
         r'\multicolumn{3}{c}{Error odometry} & \multicolumn{3}{c}{Error EKF} & \multicolumn{2}{c}{EKF $1\sigma$}\\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}\cmidrule(l){14-15}',
         r'Trial & $x$ & $y$ & $x$ & $y$ & $x$ & $y$ & $e_x$ & $e_y$ & $|e|$ & $e_x$ & $e_y$ & $|e|$ & $\sigma_x$ & $\sigma_y$\\',
         r' & m & cm & m & cm & m & cm & cm & cm & cm & cm & cm & cm & cm & cm\\', r'\midrule']
    for r in rows:
        v = lambda k, s=1.0, f='.3f': format(s * fnum(r[k]), f)  # noqa: E731
        L.append(' & '.join([r['trial'][-2:], v('odo_x'), v('odo_y', 100, '+.1f'), v('ekf_x'), v('ekf_y', 100, '+.1f'),
                             v('true_x'), v('true_y', 100, '+.1f'), v('err_odo_x', 100, '+.1f'),
                             v('err_odo_y', 100, '+.1f'), v('err_odo', 100, '.1f'), v('err_ekf_x', 100, '+.1f'),
                             v('err_ekf_y', 100, '+.1f'), v('err_ekf', 100, '.1f'), v('sigma_x', 100, '.2f'),
                             v('sigma_y', 100, '.2f')]) + r'\\')
    L.append(r'\midrule')
    m = lambda k: 100 * np.mean(np.abs(arr(rows, k)))  # noqa: E731
    L.append(r'Mean $|\cdot|$ & & & & & & & ' + ' & '.join(f'{m(k):.1f}' for k in
             ('err_odo_x', 'err_odo_y', 'err_odo', 'err_ekf_x', 'err_ekf_y', 'err_ekf')) +
             f' & {100 * np.mean(arr(rows, "sigma_x")):.2f} & {100 * np.mean(arr(rows, "sigma_y")):.2f}' + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(path, 'w').write('\n'.join(L) + '\n')


def tex_raw(rows, path):
    L = [r'\begin{tabular}{@{}l rrr r rrr rr rr@{}}', r'\toprule',
         r'Trial & $x_f$ & $y_f$ & $y_r$ & $\theta$ tape & $\theta$ EKF & $\sigma_\theta$ & $\theta$ odo & bearings & '
         r'gated & mean NIS & tag seen\\',
         r' & cm & cm & cm & deg & deg & deg & deg & used & & & moving\\', r'\midrule']
    for r in rows:
        L.append(' & '.join([r['trial'][-2:], str(r['xf_cm']), f'{fnum(r["yf_cm"]):+.1f}' if r['yf_cm'] != '' else '',
                             f'{fnum(r["yr_cm"]):+.1f}' if r['yr_cm'] != '' else '', f'{fnum(r["true_th_deg"]):+.2f}',
                             f'{fnum(r["ekf_th_deg"]):+.2f}', f'{fnum(r.get("sigma_th_deg")):.2f}',
                             f'{fnum(r.get("odo_th_deg")):+.2f}', str(r['n_bearing']), str(r['n_reject']),
                             f'{fnum(r["mean_nis"]):.2f}', f'{100 * fnum(r["detect_rate_moving"]):.0f}\\%']) + r'\\')
    L += [r'\bottomrule', r'\end{tabular}']
    open(path, 'w').write('\n'.join(L) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sim', action='store_true')
    ap.add_argument('--optional-trial', default=None, help='trial name for the optional study (default: median EKF error)')
    a = ap.parse_args()
    cfg = load_config()
    rows = load_sim() if a.sim else load_real()
    if a.sim:
        rep = fig = os.path.join(ROOT, 'sim_out', 'report_test')
    else:
        rep, fig = os.path.join(ROOT, 'report'), os.path.join(ROOT, 'figures')
    os.makedirs(rep, exist_ok=True)
    os.makedirs(fig, exist_ok=True)
    mac = {}

    def M(name, val):
        mac[name] = val

    # Q, R and layout: always available from the configuration
    M('CfgPath', f'{cfg["path_length_m"]:.2f}')
    M('CfgVmax', f'{cfg["v_max_mps"]:.2f}')
    M('CfgTagX', f'{cfg["tag_x_m"]:.3f}')
    M('CfgTagY', f'{cfg["tag_y_m"]:+.3f}')
    M('CfgTagAlong', f'{100 * cfg["tag_along_from_start_line_m"]:.1f}')
    M('CfgTagLeft', f'{100 * cfg["tag_left_of_path_m"]:.1f}')
    M('CfgFront', f'{100 * cfg["front_from_centre_m"]:.1f}')
    M('CfgRear', f'{100 * cfg["rear_from_centre_m"]:.1f}')
    M('CfgCam', f'{100 * cfg["cam_fwd_m"]:.1f}')
    M('CfgMeasured', 'taped on the floor' if cfg.get('_measured_flag') else r'\todo{planned layout, not taped yet}')
    M('CfgPitch', f'{abs(cfg["camera_pitch_deg"]) if abs(cfg["camera_pitch_deg"]) < 0.05 else cfg["camera_pitch_deg"]:.1f}')
    for k, n in (('q_along', 'Qalong'), ('q_cross', 'Qcross'), ('q_pose', 'Qpose'), ('q_theta_m', 'Qthm'), ('q_theta_s', 'Qths'),
                 ('sigma_a', 'SigA'), ('sigma_alpha', 'SigAl'), ('sigma_odom_v', 'SigOv'), ('sigma_odom_w', 'SigOw'),
                 ('sigma_bearing_deg', 'SigB'), ('gate_nis', 'Gate'), ('sigma0_xy_m', 'SigZxy'),
                 ('sigma0_theta_deg', 'SigZth'), ('sigma0_v', 'SigZv'), ('sigma0_w', 'SigZw')):
        v = cfg[k]
        if v < 1e-3:
            m, ex = f'{v:.1e}'.split('e')
            m = m[:-2] if m.endswith('.0') else m
            M('Cfg' + n, f'{m}\\times10^{{{int(ex)}}}')
        else:
            M('Cfg' + n, f'{v:g}')
    M('CfgRb', f'{math.radians(cfg["sigma_bearing_deg"]) ** 2:.2e}'.replace('e-0', r'\times10^{-') + '}')
    M('CfgEscSign', str(cfg['esc_sign']))
    M('CfgEscSide', str(cfg['esc_side']))
    M('CfgOmegaScale', f'{cfg.get("omega_scale", 1.0):.3f}')
    M('CfgRpmScale', f'{cfg.get("rpm_scale", 1.0):.4g}')
    M('CfgBearingStdRest', f'{cfg["bearing_std_deg_at_rest"]:.3f}' if 'bearing_std_deg_at_rest' in cfg else r'\todo{check}')
    M('CfgBearingCheck', f'{cfg["bearing_minus_expected_deg"]:+.2f}' if 'bearing_minus_expected_deg' in cfg else r'\todo{check}')

    n = len(rows)
    M('ResN', str(n))
    M('HaveData', '1' if n else '0')
    if n:
        for k in ('ekf', 'odo'):
            for c in ('', '_x', '_y'):
                e = 100 * arr(rows, f'err_{k}{c}')
                tag = {'ekf': 'Ekf', 'odo': 'Odo'}[k] + {'': '', '_x': 'X', '_y': 'Y'}[c]
                M(f'Res{tag}Mean', f'{np.mean(np.abs(e)):.1f}')
                if c:
                    M(f'Res{tag}Bias', f'{np.mean(e):+.1f}')
                    M(f'Res{tag}Rms', f'{math.sqrt(np.mean(e ** 2)):.1f}')
                else:
                    M(f'Res{tag}Max', f'{np.max(e):.1f}')
        for c in ('x', 'y'):
            e, s = np.abs(arr(rows, f'err_ekf_{c}')), arr(rows, f'sigma_{c}')
            C = c.upper()
            M(f'ResIn{C}One', str(int(np.sum(e <= s))))
            M(f'ResIn{C}Two', str(int(np.sum(e <= 2 * s))))
            M(f'ResSig{C}Mean', f'{100 * np.mean(s):.2f}')
            M(f'ResRatio{C}', f'{math.sqrt(np.mean((arr(rows, f"err_ekf_{c}") / s) ** 2)):.2f}')
        M('ResNbear', f'{np.mean(arr(rows, "n_bearing")):.0f}')
        M('ResNis', f'{np.nanmean(arr(rows, "mean_nis")):.2f}')
        M('ResDetect', f'{100 * np.mean(arr(rows, "detect_rate_moving")):.0f}')
        M('ResLoopMin', f'{np.min(arr(rows, "loop_hz")):.0f}')
        M('ResLoopMax', f'{np.max(arr(rows, "loop_hz")):.0f}')
        M('ResGated', str(int(np.sum(arr(rows, 'n_reject')))))
        M('ResTrueX', f'{np.mean(arr(rows, "true_x")):.3f}')
        M('ResTrueXsd', f'{100 * np.std(arr(rows, "true_x"), ddof=1):.1f}' if n > 1 else '--')
        M('ResTrueY', f'{100 * np.mean(arr(rows, "true_y")):+.1f}')
        M('ResTrueYsd', f'{100 * np.std(arr(rows, "true_y"), ddof=1):.1f}' if n > 1 else '--')
        # heading change from the IMU (logged, never fed to the filter) as an independent heading reference
        dh_e, dh_o = [], []
        for r in rows:
            sr = series(r['csv'])
            imu = -(sr['yaw_imu_deg'][-1] - sr['yaw_imu_deg'][0])   # SDK yaw clockwise positive
            dh_e.append(abs(fnum(r['ekf_th_deg']) - imu))
            dh_o.append(abs(fnum(r['odo_th_deg']) - imu))
        M('ResHeadEkf', f'{np.mean(dh_e):.1f}')
        M('ResHeadOdo', f'{np.mean(dh_o):.1f}')
        M('ResHeadOdoMax', f'{np.max(dh_o):.1f}')
        M('ResImprove', f'{100 * (1 - np.mean(arr(rows, "err_ekf")) / np.mean(arr(rows, "err_odo"))):.0f}')
        tex_trials(rows, os.path.join(rep, 'tab_trials.tex'))
        tex_raw(rows, os.path.join(rep, 'tab_raw.tex'))
        fig_trajectories(rows, cfg, os.path.join(fig, 'fig_traj.png'))
        fig_ends(rows, os.path.join(fig, 'fig_ends.png'))
        fig_sigma(rows, os.path.join(fig, 'fig_sigma.png'))
        e = arr(rows, 'err_ekf')
        pick = a.optional_trial or rows[int(np.argsort(e)[len(e) // 2])]['trial']
        rp = [r for r in rows if r['trial'] == pick][0]
        fig_detail(rp, cfg, os.path.join(fig, 'fig_detail.png'))
        o = optional_study(rp, cfg, os.path.join(fig, 'fig_gain.png'), os.path.join(fig, 'fig_noprop_sigma.png'))
        M('OptTrial', pick.replace('_', r'\_'))
        M('OptReplayDiff', f'{1000 * o["replay_diff_m"]:.3f}')
        for t in ('full', 'nop'):
            T = 'Full' if t == 'full' else 'Nop'
            M(f'Opt{T}Ex', f'{100 * o[t + "_ex"]:+.1f}')
            M(f'Opt{T}Ey', f'{100 * o[t + "_ey"]:+.1f}')
            M(f'Opt{T}Sx', f'{100 * o[t + "_sx"]:.2f}')
            M(f'Opt{T}Sy', f'{100 * o[t + "_sy"]:.2f}')
            M(f'Opt{T}N', str(o[t + '_n']))
            M(f'Opt{T}Kone', f'{o[t + "_k1"]:+.4f}')
            M(f'Opt{T}Klast', f'{o[t + "_klast"]:+.4f}')
            M(f'Opt{T}KYone', f'{o[t + "_ky1"]:+.4f}')
            M(f'Opt{T}KYlast', f'{o[t + "_kylast"]:+.4f}')
        print(f'{n} trials: mean |e| EKF {mac["ResEkfMean"]} cm, odometry {mac["ResOdoMean"]} cm; '
              f'within 1 sigma: x {mac["ResInXOne"]}/{n}, y {mac["ResInYOne"]}/{n}; optional study on {pick}')
    else:
        print('no tape-measured trials yet - report keeps its TODO placeholders')
    with open(os.path.join(rep, 'results.tex'), 'w') as fh:
        fh.write('% written by scripts/analyze.py - do not edit\n')
        for k, v in mac.items():
            fh.write(f'\\renewcommand{{\\{k}}}{{{v}}}\n')
    # the default (placeholder) definitions, so report.tex compiles before any data exists
    with open(os.path.join(rep, 'results_default.tex'), 'w') as fh:
        fh.write('% placeholders, overwritten by results.tex\n')
        names = set(mac) | {f'Res{a}{b}{c}' for a in ('Ekf', 'Odo') for b in ('', 'X', 'Y')
                            for c in ('Mean', 'Bias', 'Rms', 'Max')}
        names |= {f'ResIn{c}{k}' for c in 'XY' for k in ('One', 'Two')} | {f'ResSig{c}Mean' for c in 'XY'}
        names |= {f'ResRatio{c}' for c in 'XY'} | {'ResNbear', 'ResNis', 'ResDetect', 'ResGated', 'ResTrueX',
                                                   'ResTrueXsd', 'ResTrueY', 'ResTrueYsd', 'ResImprove', 'ResLoopMin', 'ResLoopMax', 'ResHeadEkf', 'ResHeadOdo', 'ResHeadOdoMax', 'OptTrial',
                                                   'OptReplayDiff'}
        names |= {f'Opt{T}{k}' for T in ('Full', 'Nop') for k in ('Ex', 'Ey', 'Sx', 'Sy', 'N', 'Kone', 'Klast',
                                                                   'KYone', 'KYlast')}
        for k in sorted(names - {'HaveData'}):
            fh.write(f'\\newcommand{{\\{k}}}{{\\todo{{{k}}}}}\n')


if __name__ == '__main__':
    main()
