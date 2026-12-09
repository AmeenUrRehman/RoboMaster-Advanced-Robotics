"""Replay the saved robot trials through the Phase 5 filter and plot every Kalman-filter variable
(x, P, S, K, e, d2) reading by reading, for the 5-minute presentation.  Real logs only, no simulation."""
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from rm_map import analysis, kf  # noqa: E402

plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'font.size': 10,
                     'figure.dpi': 200, 'savefig.bbox': 'tight', 'axes.grid': True, 'grid.alpha': 0.3})
OUT = os.path.join(ROOT, 'presentation', 'fig')
os.makedirs(OUT, exist_ok=True)
C = ['#1F5FBF', '#D97706', '#15803D', '#BE123C']
NAMES = ['$D$', '$s$', '$y_2$', '$y_3$']

L = lambda p: json.load(open(os.path.join(ROOT, p)))
cfg, geom, noise, tape = L('config/experiment.json'), L('config/geometry.json'), L('config/noise.json'), L('logs/tape.json')
trials = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(ROOT, 'logs/trials/trial*.json')))]


def replay(t):
    """Same call as analysis.estimate, but keeps P after every reading."""
    out, x, P, hist = analysis.estimate(t, geom, noise, cfg)
    # rebuild P history: kf.run only stores sqrt(diag); replay updates to keep full P
    r_mean = float(np.mean(t['tof_m']))
    r_corr, sigma_r = analysis.corrected_range(r_mean, noise)
    D_r = r_corr + geom['tof_ahead_of_camera_m']
    rd = analysis.readings(t)
    z2h = next(z for z, tg, w in rd if tg == 2 and w != 'start')
    z3h = next(z for z, tg, w in rd if tg == 3 and w != 'start')
    x0, P0 = kf.initialise(D_r, t['drive']['s_o'], sigma_r, noise['sigma_s_m'], z2h, z3h, cfg['guess_sigma_m'])
    xs, Ps, infos = [x0.copy()], [P0.copy()], []
    xk, Pk = x0, P0
    R = noise['sigma_rel_rad'] ** 2
    for z, tg, w in rd:
        xk, Pk, info = kf.update(xk, Pk, z, tg, w, R, cfg['gate_d2'])
        xs.append(xk.copy()); Ps.append(Pk.copy()); infos.append(info)
    assert np.allclose(xk, x)
    return dict(out=out, xs=np.array(xs), Ps=np.array(Ps), infos=infos, n_start=2 * len(t['start_frames']),
                D_r=D_r, s_o=t['drive']['s_o'], sigma_r=sigma_r, R=R, trial=t['trial'])


res = [replay(t) for t in trials]
T = res[0]   # trial 1 is the worked trace
n = len(T['infos'])
k = np.arange(n + 1)
ns = T['n_start']


def mark(ax):
    ax.axvline(ns + 0.5, color='k', lw=0.8, ls='--')


# 1 ---- P diagonal: sigma of each state (log), trial 1
fig, ax = plt.subplots(figsize=(7.5, 3.4))
for i in range(4):
    ax.semilogy(k, 1000 * np.sqrt(T['Ps'][:, i, i]), color=C[i], lw=1.6, label=f'$\\sigma$ of {NAMES[i]}')
mark(ax)
ax.text(ns / 2, 400, 'start burst', ha='center'); ax.text(ns + (n - ns) / 2, 400, 'halfway burst', ha='center')
ax.set_xlabel('reading number (0 = initial $P$, K10)'); ax.set_ylabel('$\\sqrt{P_{jj}}$ (mm, log)')
ax.legend(ncol=4, fontsize=8, loc='lower left'); ax.set_ylim(1, 800)
fig.savefig(os.path.join(OUT, 'p_diag.png')); plt.close(fig)

# 2 ---- P correlations, trial 1
pairs = [(0, 1, '$D$,$s$'), (0, 2, '$D$,$y_2$'), (0, 3, '$D$,$y_3$'), (1, 2, '$s$,$y_2$'), (2, 3, '$y_2$,$y_3$')]
fig, ax = plt.subplots(figsize=(7.5, 3.0))
for c, (i, j, lab) in enumerate(pairs):
    rho = T['Ps'][:, i, j] / np.sqrt(T['Ps'][:, i, i] * T['Ps'][:, j, j])
    ax.plot(k, rho, lw=1.5, label=f'$\\rho$({lab})', color=(C + ['#7E22CE'])[c])
mark(ax); ax.set_ylim(-1.05, 1.05)
ax.set_xlabel('reading number'); ax.set_ylabel('correlation $P_{ij}/\\sqrt{P_{ii}P_{jj}}$')
ax.legend(ncol=3, fontsize=8, loc='center right', bbox_to_anchor=(1, 0.3))
fig.savefig(os.path.join(OUT, 'p_corr.png')); plt.close(fig)

# 3 ---- P heatmaps: initial, after start burst, final
fig, axs = plt.subplots(1, 3, figsize=(8.4, 2.7))
for a_, idx, ttl in zip(axs, (0, ns, n), ('$P_0$ (K10)', f'after start burst (#{ns})', f'final (#{n})')):
    P = T['Ps'][idx]; d = np.sqrt(np.diag(P)); Rm = P / np.outer(d, d)
    Rd = Rm.copy(); np.fill_diagonal(Rd, np.nan)
    a_.imshow(Rd, cmap='RdBu_r', vmin=-1.4, vmax=1.4)
    for i in range(4):
        a_.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, color='#FFF3C4'))
        for j in range(4):
            txt = f'{1000*d[i]:.1f}' if i == j else f'{Rm[i, j]:+.2f}'
            col = 'white' if (i != j and abs(Rm[i, j]) > 0.6) else 'black'
            a_.text(j, i, txt, ha='center', va='center', fontsize=8, color=col, fontweight='bold' if i == j else 'normal')
    a_.set_xticks(range(4)); a_.set_yticks(range(4)); a_.set_xticklabels(NAMES); a_.set_yticklabels(NAMES)
    a_.set_title(ttl, fontsize=9); a_.grid(False)
fig.text(0.5, -0.04, 'yellow diagonal: $\\sigma=\\sqrt{P_{jj}}$ in mm;   off-diagonal: correlation $\\rho$ (red +, blue $-$)', ha='center', fontsize=8.5)
fig.savefig(os.path.join(OUT, 'p_heat.png')); plt.close(fig)

# 4 ---- state x with ±1 sigma, trial 1
fig, axs = plt.subplots(2, 2, figsize=(8, 4.2), sharex=True, gridspec_kw={'wspace': 0.3})
truth = [tape['D_m'], None, tape['d12_m'], -tape['d13_m']]
for i, a_ in enumerate(axs.flat):
    m, sd = T['xs'][:, i], np.sqrt(T['Ps'][:, i, i])
    a_.fill_between(k, m - sd, m + sd, color=C[i], alpha=0.2, lw=0)
    a_.plot(k, m, color=C[i], lw=1.4)
    if truth[i] is not None:
        a_.axhline(truth[i], color='k', lw=0.9, ls=':', label='tape')
        a_.legend(fontsize=7, loc='upper right')
    mark(a_); a_.set_ylabel(NAMES[i] + ' (m)')
    lo, hi = np.percentile(m - sd, 3), np.percentile(m + sd, 97)
    pad = 0.15 * (hi - lo)
    a_.set_ylim(min(lo, truth[i] if truth[i] is not None else lo) - pad, max(hi, truth[i] if truth[i] is not None else hi) + pad)
for a_ in axs[1]:
    a_.set_xlabel('reading number')
fig.savefig(os.path.join(OUT, 'x_trace.png')); plt.close(fig)

# 5 ---- innovation e with ±2 sqrt(S), S, d2, trial 1
I = T['infos']
kk = np.arange(1, n + 1)
e = np.array([h['e'] for h in I]); S = np.array([h['S'] for h in I]); d2 = np.array([h['d2'] for h in I])
acc = np.array([h['accepted'] for h in I]); tag = np.array([h['tag'] for h in I])
fig, axs = plt.subplots(3, 1, figsize=(7.5, 5.6), sharex=True)
for tg, col in ((2, C[0]), (3, C[1])):
    m = tag == tg
    axs[0].plot(kk[m], 1000 * e[m], '.', ms=3, color=col, label=f'Tag {tg}')
    axs[0].plot(kk[m], 2000 * np.sqrt(S[m]), color=col, lw=0.8); axs[0].plot(kk[m], -2000 * np.sqrt(S[m]), color=col, lw=0.8)
    axs[1].semilogy(kk[m], 1e6 * S[m], color=col, lw=1.3, label=f'$S$, Tag {tg}')
    axs[2].semilogy(kk[m & acc], d2[m & acc], '.', ms=3, color=col)
    axs[2].semilogy(kk[m & ~acc], d2[m & ~acc], 'x', ms=3, color=col)
axs[0].set_ylabel('$e$ (mrad)'); axs[0].legend(fontsize=7, ncol=2, loc='upper right')
axs[0].set_ylim(-25, 25); axs[0].set_title('innovation $e=z-h$ (dots) and $\\pm2\\sqrt{S}$ (lines)', fontsize=9)
axs[1].axhline(1e6 * T['R'], color='k', ls=':', lw=1); axs[1].text(150, 1e6 * T['R'] * 3, '$R=\\sigma_{rel}^2=%.1f$ mrad$^2$' % (1e6 * T['R']), fontsize=8)
axs[1].set_ylabel('$S$ (mrad$^2$)'); axs[1].legend(fontsize=7, ncol=2)
axs[2].axhline(3.84, color='r', lw=1); axs[2].text(3, 4.6, 'gate 3.84', color='r', fontsize=8)
axs[2].set_ylabel('$d^2=e^2/S$'); axs[2].set_xlabel('reading number   (x = rejected)')
for a_ in axs:
    mark(a_)
fig.savefig(os.path.join(OUT, 'innov.png')); plt.close(fig)

# 6 ---- Kalman gain: how far a 1-sigma bearing moves each state, |K| * sigma_rel (mm), trial 1
Kg = np.array([h['K'] for h in I]) * math.sqrt(T['R']) * 1000
Kg[~acc] = np.nan; Kg[Kg == 0] = np.nan
fig, axs = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
for a_, tg in zip(axs, (2, 3)):
    m = tag == tg
    for i in range(4):
        a_.semilogy(kk[m], np.abs(Kg[m, i]), color=C[i], lw=1.3, label=NAMES[i])
    mark(a_); a_.set_title(f'readings of Tag {tg}' + ('  (halfway: all rejected)' if tg == 3 else ''), fontsize=9)
    a_.set_xlabel('reading number')
axs[0].set_ylabel('$|K|\\,\\sigma_{rel}$ (mm)'); axs[0].legend(fontsize=8, ncol=4, loc='lower left')
fig.savefig(os.path.join(OUT, 'gain.png')); plt.close(fig)

# 7 ---- final sigma across all 5 trials
fig, ax = plt.subplots(figsize=(6.5, 2.8))
w = 0.2
for i in range(4):
    v0 = [1000 * math.sqrt(r['Ps'][0][i, i]) for r in res]
    vf = [1000 * math.sqrt(r['Ps'][-1][i, i]) for r in res]
    x_ = np.arange(len(res)) + (i - 1.5) * w
    ax.bar(x_, vf, w, color=C[i], label=f'{NAMES[i]}')
ax.set_yscale('log'); ax.set_xticks(range(len(res))); ax.set_xticklabels([f'trial {r["trial"]}' for r in res])
ax.set_ylabel('final $\\sigma$ (mm)'); ax.legend(ncol=4, fontsize=8)
fig.savefig(os.path.join(OUT, 'sigma_trials.png')); plt.close(fig)

# ---- numbers for the slides
P0, Ps_, Pf = T['Ps'][0], T['Ps'][ns], T['Ps'][-1]
s = lambda P, i: 1000 * math.sqrt(P[i, i])
rho = lambda P, i, j: P[i, j] / math.sqrt(P[i, i] * P[j, j])
first = I[0]; firsth = I[ns]
nums = {
    'trial': T['trial'], 'n': n, 'n_start': ns, 'D_r': T['D_r'], 's_o': T['s_o'], 'sigma_r_mm': 1000 * T['sigma_r'],
    'sigma_rel_mrad': 1000 * math.sqrt(T['R']),
    'sig0': [s(P0, i) for i in range(4)], 'sigS': [s(Ps_, i) for i in range(4)], 'sigF': [s(Pf, i) for i in range(4)],
    'rho_Ds_start': rho(Ps_, 0, 1), 'rho_Ds_final': rho(Pf, 0, 1), 'rho_Dy2_start': rho(Ps_, 0, 2),
    'rho_Dy2_final': rho(Pf, 0, 2), 'rho_y2y3_final': rho(Pf, 2, 3),
    'x0': list(T['xs'][0]), 'xS': list(T['xs'][ns]), 'xF': list(T['xs'][-1]),
    'first': {k_: (v.tolist() if hasattr(v, 'tolist') else v) for k_, v in first.items()},
    'first_half': {k_: (v.tolist() if hasattr(v, 'tolist') else v) for k_, v in firsth.items()},
    'S_start_last': I[ns - 1]['S'], 'S_half_last': I[-1]['S'],
    'n_rej': int((~acc).sum()), 'n_rej_start': int((~acc[:ns]).sum()), 'n_rej_half': int((~acc[ns:]).sum()),
    'mean_d2': float(d2[acc].mean()),
    'all_trials': [{'trial': r['trial'], 'D': r['out']['D'], 's': r['out']['s'], 'd12': r['out']['d12'], 'd13': r['out']['d13'],
                    'd23': r['out']['d23'], 'sigF': [1000 * math.sqrt(r['Ps'][-1][i, i]) for i in range(4)],
                    'n_rej': r['out']['n_rej'], 'mean_d2': r['out']['mean_d2']} for r in res],
}
json.dump(nums, open(os.path.join(OUT, 'numbers.json'), 'w'), indent=1, default=float)
print(json.dumps({k_: v for k_, v in nums.items() if k_ not in ('first', 'first_half')}, indent=1, default=float))
print('first', {k_: first[k_] for k_ in ('a', 'h', 'z', 'e', 'S', 'd2')}, first['H'], first['K'])
print('first_half', {k_: firsth[k_] for k_ in ('a', 'h', 'z', 'e', 'S', 'd2')}, firsth['H'], firsth['K'])
