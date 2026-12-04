"""The Phase 5 Kalman filter, written step by step exactly as the brief lists it (K6-K29).

State x = (D, s, y2, y3):
    D   distance from the camera at the start to the tag line (m)
    s   distance actually travelled to the halfway stop (m)
    y2  where Tag 2 sits along the tag line, measured from Tag 1, + to the robot's left (m)
    y3  the same for Tag 3
Frame (K1): origin = the camera at the start, +x from the camera through Tag 1, +y to the left.
Tag 1 is at (D, 0), Tag 2 at (D, y2), Tag 3 at (D, y3).

Every measurement is one relative bearing z = beta_i - beta_1 (rad), taken at the start or at halfway.
Every division is by a single number; no matrix is ever inverted.
"""
import math

import numpy as np

ID, IS, I2, I3 = 0, 1, 2, 3
NAMES = ('D', 's', 'y2', 'y3')
GATE_1DOF = 3.84            # 95 % point of chi-square with 1 degree of freedom (Lecture 13C)
CHI2_2DOF_95 = 5.99         # 95 % point for two numbers (K29)


def wrap(a):
    """wrap(psi) = atan2(sin psi, cos psi)  (K16)."""
    return math.atan2(math.sin(a), math.cos(a))


def initialise(D_r, s_o, sigma_r, sigma_s, z2_half, z3_half, guess_sigma=0.300):
    """K7-K10.  D_r: range corrected to the camera (K2); s_o: odometry travel (K3);
    z2_half, z3_half: the first halfway relative bearings of Tags 2 and 3 (K9)."""
    D, s = float(D_r), float(s_o)
    y2 = (D - s) * math.tan(z2_half)                   # K9: a guess, not a measurement
    y3 = (D - s) * math.tan(z3_half)
    x = np.array([D, s, y2, y3], dtype=float)
    P = np.diag([sigma_r ** 2, sigma_s ** 2, guess_sigma ** 2, guess_sigma ** 2]).astype(float)   # K10
    return x, P


def predict(x, P):
    """K11: nothing moves - the tags are fixed and, once the drive is over, s is a fixed number too.
    There is no motion model and no Q."""
    return x.copy(), P.copy()


def update(x, P, z, tag, where, R, gate=GATE_1DOF):
    """K12-K24: one relative bearing z (rad) of Tag `tag` (2 or 3), taken `where` ('start' or 'half').

    Returns (x_new, P_new, info).  A reading outside the gate leaves x and P unchanged (info['accepted'] False).
    """
    xb, Pb = predict(x, P)                                          # K11
    i = I2 if tag == 2 else I3
    yi = xb[i]
    a = xb[ID] if where == 'start' else xb[ID] - xb[IS]             # K13
    q = a * a + yi * yi                                             # K14
    h = math.atan2(yi, a)                                           # K15
    e = wrap(z - h)                                                 # K16
    H = np.zeros(4)                                                 # K17
    H[ID] = -yi / q
    H[IS] = +yi / q if where != 'start' else 0.0
    H[i] = a / q
    g = Pb @ H                                                      # K18: g_j = sum_k P_jk H_k
    S = float(H @ g) + R                                            # K19
    d2 = e * e / S                                                  # K20
    info = {'tag': tag, 'where': where, 'z': z, 'a': a, 'q': q, 'h': h, 'e': e, 'H': H.copy(), 'g': g.copy(),
            'S': S, 'd2': d2, 'accepted': d2 <= gate}
    if not info['accepted']:
        info['K'] = np.zeros(4)
        return xb, Pb, info
    K = g / S                                                       # K21
    xn = xb + K * e                                                 # K22
    Pn = Pb - np.outer(g, g) / S                                    # K23
    # K24: no diagonal entry has grown, and P stays symmetric
    info['K'] = K
    info['diag_ok'] = bool(np.all(np.diag(Pn) <= np.diag(Pb) + 1e-15))
    info['sym_ok'] = bool(np.allclose(Pn, Pn.T, atol=1e-15, rtol=0))
    return xn, Pn, info


def run(D_r, s_o, sigma_r, sigma_s, sigma_rel, readings, passes=1, gate=GATE_1DOF, guess_sigma=0.300, log=None):
    """K6-K24 over a list of readings [(z, tag, where), ...] in the order they were taken.
    K9 uses the first halfway reading of each tag.  Returns (x, P, history)."""
    R = sigma_rel ** 2                                              # K6
    z2h = next(z for z, t, w in readings if t == 2 and w != 'start')
    z3h = next(z for z, t, w in readings if t == 3 and w != 'start')
    x, P = initialise(D_r, s_o, sigma_r, sigma_s, z2h, z3h, guess_sigma)
    hist = []
    for p in range(passes):
        for k, (z, tag, where) in enumerate(readings):
            x, P, info = update(x, P, z, tag, where, R, gate)
            info.update(pass_=p + 1, index=k, x=x.copy(), sd=np.sqrt(np.diag(P)))
            hist.append(info)
            if log is not None:
                log(info)
    return x, P, hist


def pairwise(x, P):
    """K25-K26: the three pairwise distances and their standard deviations (cross term kept in sigma23)."""
    y2, y3 = x[I2], x[I3]
    d = {'12': abs(y2), '13': abs(y3), '23': abs(y2 - y3)}
    sd = {'12': math.sqrt(P[I2, I2]), '13': math.sqrt(P[I3, I3]),
          '23': math.sqrt(max(P[I2, I2] + P[I3, I3] - 2 * P[I2, I3], 0.0))}
    return d, sd


def summary(x, P, hist, D_r, s_o):
    """K25-K28 in one dictionary."""
    d, sd = pairwise(x, P)
    acc = [h['d2'] for h in hist if h['accepted']]
    return {
        'D': x[ID], 's': x[IS], 'y2': x[I2], 'y3': x[I3],
        'sD': math.sqrt(P[ID, ID]), 'ss': math.sqrt(P[IS, IS]), 'sy2': math.sqrt(P[I2, I2]), 'sy3': math.sqrt(P[I3, I3]),
        'd12': d['12'], 'd13': d['13'], 'd23': d['23'], 'sd12': sd['12'], 'sd13': sd['13'], 'sd23': sd['23'],
        'D_r': D_r, 's_o': s_o, 'dD': x[ID] - D_r, 'ds': x[IS] - s_o,                      # K27
        'mean_d2': float(np.mean(acc)) if acc else float('nan'), 'n_acc': len(acc),        # K28
        'n_rej': sum(1 for h in hist if not h['accepted']),
        'P_ok': all(h.get('diag_ok', True) and h.get('sym_ok', True) for h in hist),
    }


def ellipse_95(P, i):
    """K29: semi-axes and orientation of the 95 % ellipse of tag i at (D, y_i), from the 2x2 block of P."""
    j = I2 if i == 2 else I3
    B = np.array([[P[ID, ID], P[ID, j]], [P[j, ID], P[j, j]]])
    w, V = np.linalg.eigh(B)
    k = math.sqrt(CHI2_2DOF_95)                                     # 2.448
    return k * math.sqrt(max(w[1], 0.0)), k * math.sqrt(max(w[0], 0.0)), math.atan2(V[1, 1], V[0, 1])
