"""From one saved trial log to the filter's estimate (Stage 1 K1-K5, then kf.run, then K25-K28)."""
import math

import numpy as np

from . import kf


def corrected_range(r_mean, noise):
    """N6: the range bias removed (if a correction was chosen), sigma_r to go with it."""
    if noise.get('range_correction') == 'offset':
        return r_mean - noise['range_bias_m'], noise['sigma_r_m']
    if noise.get('range_correction') == 'linear':
        return r_mean - (noise['range_bias_k0_m'] + noise['range_bias_k1'] * r_mean), noise['sigma_r_m']
    return r_mean, max(noise.get('sigma_r_frac', 0.05) * r_mean, 1e-6)


def readings(trial):
    """K4-K5: every picture that shows all three tags gives z = beta2 - beta1 and z = beta3 - beta1 (radians),
    start burst first, then the halfway burst, in the order taken."""
    out = []
    for where, key in (('start', 'start_frames'), ('half', 'half_frames')):
        for f in trial[key]:
            out.append((f['b2'] - f['b1'], 2, where))
            out.append((f['b3'] - f['b1'], 3, where))
    return out


def estimate(trial, geom, noise, cfg):
    r_mean = float(np.mean(trial['tof_m']))
    r_corr, sigma_r = corrected_range(r_mean, noise)
    D_r = r_corr + geom['tof_ahead_of_camera_m']                    # K2: the range moved to the camera
    s_o = trial['drive']['s_o']                                     # K3
    rd = readings(trial)
    x, P, hist = kf.run(D_r, s_o, sigma_r, noise['sigma_s_m'], noise['sigma_rel_rad'], rd,
                        passes=1, gate=cfg.get('gate_d2', kf.GATE_1DOF), guess_sigma=cfg.get('guess_sigma_m', 0.300))
    out = kf.summary(x, P, hist, D_r, s_o)
    out.update(r_mean=r_mean, r_sd=float(np.std(trial['tof_m'])), r_corr=r_corr, sigma_r=sigma_r, n_read=len(rd),
               n_start=len(trial['start_frames']), n_half=len(trial['half_frames']))
    return out, x, P, hist


def relative_bearing_stats(frames):
    """N3-N4: standard deviation of z2 = b2 - b1 and z3 = b3 - b1 over a burst, and the larger of the two."""
    z2 = np.array([f['b2'] - f['b1'] for f in frames])
    z3 = np.array([f['b3'] - f['b1'] for f in frames])
    return float(np.std(z2, ddof=1)), float(np.std(z3, ddof=1)), float(z2.mean()), float(z3.mean())


def sigma_rel_from(frames, alpha):
    """N5: never zero - at least sqrt(2)/alpha (one pixel of flicker in each of two markers)."""
    s2, s3, _, _ = relative_bearing_stats(frames)
    floor = math.sqrt(2.0) / alpha
    return max(s2, s3, floor), s2, s3, floor
